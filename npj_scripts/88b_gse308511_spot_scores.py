#!/usr/bin/env python3
"""
88b_gse308511_spot_scores.py — mouse Visium cohort GSE308511 (12 sections, 10 mice; UUO 7d /
contralateral / healthy, roxadustat vs hypoxia vs normoxia; EPO-producing cell neighbourhood
study): spot-level programme scores with the frozen estimator.

Same estimator, ortholog mapping and QC as 88a / 60a / 77a:
  * 760-gene human 31c programme -> mouse orthologs (Tables/31a_orthologs.tsv);
  * UCell signed score (up − down), MAXRANK=1500, SEED tie-break, maxU = n*MAXRANK;
  * slope-only depth correction (mean preserved); MIN_COUNTS_SPOT = 200; in_tissue spots only.

Annotations (deposit series matrix, parsed — never hand-typed):
  * condition : Limb injury | Contralateral limb | Healthy
  * treatment : roxadustat | Hypoxia | Normoxia
  * donor     : the mouse id in the sample name (SK3747, SK3753, …) — SK3747 and SK3753 each
                contribute TWO sections (ligated + contralateral) -> donor != section
  * condition_full : condition + "_" + treatment

Outputs (prefix 88b_):
  npj_tables/88b_gse308511_spot_scores.csv
  npj_tables/88b_gse308511_sample_summary.csv
  npj_tables/88b_gse308511_ortholog_coverage.csv
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: joblib over the 12 sections (4 workers).
"""
from __future__ import annotations

import os
import re
import time

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, SEED  # noqa: E402
from geo_meta import read_series_matrix  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE308511"
PROG = f"{BASE}/Tables/31c_conserved_program.csv"
ORTHO = f"{BASE}/Tables/31a_orthologs.tsv"

MIN_COUNTS_SPOT = 200
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]


def ucell_pair(csr, masks, maxrank=MAXRANK, chunk=UCELL_CHUNK, seed=SEED):
    """UCell normalised U statistic for several signature masks; ranks each spot ONCE."""
    rng = np.random.default_rng(seed)
    G = csr.shape[1]
    N = min(maxrank, G)
    ns = [int(m.sum()) for m in masks]
    outs = [np.empty(csr.shape[0], np.float32) for _ in masks]
    for i in range(0, csr.shape[0], chunk):
        blk = csr[i:i + chunk].toarray().astype(np.float32)
        blk += rng.random(blk.shape, dtype=np.float32) * 1e-4
        order = np.argsort(-blk, axis=1, kind="quicksort")
        ranks = np.empty(blk.shape, np.float32)
        ranks[np.arange(blk.shape[0])[:, None], order] = np.arange(1, G + 1, dtype=np.float32)[None, :]
        np.minimum(ranks, maxrank, out=ranks)
        for j, (m, n) in enumerate(zip(masks, ns)):
            U = ranks[:, m].sum(1)
            minU, maxU = n * (n + 1) / 2.0, n * float(N)
            outs[j][i:i + chunk] = (maxU - U) / (maxU - minU)
    return outs


def process(prefix, meta, up_m, down_m, imm_m):
    p = os.path.join(GSE, prefix)
    M = scipy.io.mmread(p + "_matrix.mtx.gz").tocsc()                      # genes x spots
    bc = pd.read_csv(p + "_barcodes.tsv.gz", header=None)[0].astype(str).to_numpy()
    feat = pd.read_csv(p + "_features.tsv.gz", sep="\t", header=None)
    sym = (feat[1] if feat.shape[1] > 1 else feat[0]).astype(str).to_numpy()

    C = sp.csr_matrix(M.T.astype(np.float32))                              # spots x genes
    pos = pd.read_csv(p + "_tissue_positions.csv.gz")
    pos.columns = [c.strip() for c in pos.columns]
    pos = pos.set_index("barcode")
    common = pd.Index(bc).intersection(pos.index)
    C = C[pd.Index(bc).get_indexer(common)]
    pos = pos.loc[common]

    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = (tot >= MIN_COUNTS_SPOT) & (pos["in_tissue"].to_numpy() == 1)
    C, pos, tot = C[keep], pos.iloc[np.where(keep)[0]], tot[keep]
    if C.shape[0] < 100:
        print(f"[{prefix}] SKIP: {C.shape[0]} spots after QC", flush=True)
        return None, None

    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in up_m if g in s2i]
    d_f = [g for g in down_m if g in s2i]
    im = [g for g in imm_m if g in s2i]

    def mask(gl):
        m = np.zeros(C.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    su, sd, si = ucell_pair(C, [mask(u_f), mask(d_f), mask(im)])
    full = (su - sd).astype(np.float64)
    lc = np.log1p(tot)
    lc0 = lc - lc.mean()
    b = np.polyfit(lc, full, 1)[0]
    full_r = full - b * lc0

    ng = np.asarray((C > 0).sum(1)).ravel().astype(np.int32)
    gsm, sample = prefix.split("_", 1)
    spots = pd.DataFrame({
        "accession": prefix, "gsm": gsm, "sample": sample,
        "donor": meta["donor"], "condition": meta["condition"],
        "treatment": meta["treatment"], "condition_full": meta["condition_full"],
        "barcode": pos.index.to_numpy(),
        "array_row": pos["array_row"].to_numpy(int), "array_col": pos["array_col"].to_numpy(int),
        "pxl_row": pos["pxl_row_in_fullres"].to_numpy(float),
        "pxl_col": pos["pxl_col_in_fullres"].to_numpy(float),
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
        "n_up": len(u_f), "n_down": len(d_f),
    })
    summ = dict(accession=prefix, gsm=gsm, sample=sample, donor=meta["donor"],
                condition=meta["condition"], treatment=meta["treatment"],
                condition_full=meta["condition_full"],
                n_spots=int(len(full)), n_up=len(u_f), n_down=len(d_f), n_immune=len(im),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score_resid=round(float(full_r.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{prefix}] spots={len(full):5d} up={len(u_f)} dn={len(d_f)} imm={len(im)} "
          f"mean={full.mean():+.4f} depth_rho={summ['depth_rho']:+.2f}", flush=True)
    return spots, summ


def main():
    t0 = time.time()
    prog = pd.read_csv(PROG)
    ortho = pd.read_csv(ORTHO, sep="\t")
    h2m = dict(zip(ortho.human_symbol.astype(str), ortho.mouse_symbol.astype(str)))

    up_h = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    dn_h = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    up_m = sorted({h2m[g] for g in up_h if g in h2m})
    dn_m = sorted({h2m[g] for g in dn_h if g in h2m})
    imm_m = [h2m.get(g, g) for g in IMMUNE]
    print(f"[prog] human up={len(up_h)} dn={len(dn_h)} -> mouse up={len(up_m)} dn={len(dn_m)}",
          flush=True)

    series, ann = read_series_matrix(f"{GSE}/GSE308511_series_matrix.txt.gz")
    prefixes = sorted({f.split("_matrix.mtx")[0] for f in os.listdir(GSE)
                       if f.endswith("_matrix.mtx.gz")})
    print(f"[in] {len(prefixes)} sections; series: {series.get('title', '')[:70]}", flush=True)

    metad = {}
    for pfx in prefixes:
        gsm, sample = pfx.split("_", 1)
        row = ann.loc[gsm]
        donor = re.search(r"(S[A-Z]\d{3,4})", sample).group(1)   # SK3747 / SM1763 / SO4157
        assert donor == row["title"].split(", ")[-1].strip(), \
            f"{pfx}: donor token {donor} != title tail {row['title']}"
        metad[pfx] = dict(donor=donor, condition=row["condition"], treatment=row["treatment"],
                          condition_full=f"{row['condition']}_{row['treatment']}")
    tab = pd.DataFrame(metad).T
    print(f"[meta] donors={tab.donor.nunique()} · sections/donor="
          f"{tab.donor.value_counts().value_counts().to_dict()} · "
          f"conditions={tab.condition_full.value_counts().to_dict()}", flush=True)

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=4)(delayed(process)(p, metad[p], up_m, dn_m, imm_m) for p in prefixes)
    spots = pd.concat([o[0] for o in out if o[0] is not None], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out if o[1] is not None])

    cov = summ[["sample", "n_up", "n_down"]].rename(
        columns={"n_up": "n_up_found", "n_down": "n_down_found"})
    cov["n_prog_found"] = cov.n_up_found + cov.n_down_found
    cov["n_prog_mapped"] = len(up_m) + len(dn_m)

    cov.to_csv(f"{OUT_T}/88b_gse308511_ortholog_coverage.csv", index=False)
    spots.to_csv(f"{OUT_T}/88b_gse308511_spot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/88b_gse308511_sample_summary.csv", index=False)
    print("\n" + summ[["sample", "donor", "condition_full", "n_spots", "n_up", "n_down",
                       "mean_score_resid", "depth_rho"]].to_string(index=False))
    print(f"\n[out] {len(spots)} spots, {spots['sample'].nunique()} sections, "
          f"{spots['donor'].nunique()} mice, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
