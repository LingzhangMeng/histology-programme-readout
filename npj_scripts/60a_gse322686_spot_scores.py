#!/usr/bin/env python3
"""
60a_gse322686_spot_scores.py — CROSS-SPECIES (mouse) cohort: spot-level programme scores for
GSE322686, the NZB/W lupus-nephritis mouse kidney Visium series (4 sections, s01_A1–s04_D1).

Same estimator and QC as 56a / 57a (the human cohorts), so the two arms are comparable:
  * UCell signed programme score over the 760-gene 31c programme (up − down);
  * the programme is HUMAN, so it is mapped to its mouse orthologs first (31a_orthologs.tsv) —
    GSE322686 is a mouse dataset (gene symbols ENSMUSG…/Xkr4-style);
  * MAXRANK=1500, random tie-break from SEED, maxU = n*MAXRANK bound;
  * slope-only depth correction with a centred log-count covariate (mean preserved);
  * MIN_COUNTS_SPOT = 200, in_tissue spots only.
Immune anchor signature = the same 11 genes as 57a, mapped to mouse orthologs.

Outputs (prefix 60a_):
  Tables/60a_gse322686_spot_scores.csv        (spots)
  Tables/60a_gse322686_sample_summary.csv     (per section)
  Tables/60a_gse322686_ortholog_coverage.csv  (human programme -> mouse genes found in the panel)

Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
"""
from __future__ import annotations

import gzip
import os
import time

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
V = f"{DATA}/GSE322686/visium"
PROG = f"{BASE}/Tables/31c_conserved_program.csv"
ORTHO = f"{BASE}/Tables/31a_orthologs.tsv"

MIN_COUNTS_SPOT = 200
SAMPLES = {"s01_A1": "GSM9579055", "s02_B1": "GSM9579056",
           "s03_C1": "GSM9579057", "s04_D1": "GSM9579058"}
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


def process(well, gsm, up_m, down_m, imm_m):
    p = os.path.join(V, f"{gsm}_{well}-well")
    mtx = p + "_matrix.mtx.gz"
    if not os.path.exists(mtx):
        print(f"[{well}] SKIP: matrix missing", flush=True)
        return None, None
    M = scipy.io.mmread(mtx).tocsc()                                   # genes x spots
    bc = pd.read_csv(p + "_barcodes.tsv.gz", header=None)[0].astype(str).to_numpy()
    feat = pd.read_csv(p + "_features.tsv.gz", sep="\t", header=None)
    sym = (feat[1] if feat.shape[1] > 1 else feat[0]).astype(str).to_numpy()

    C = sp.csr_matrix(M.T.astype(np.float32))                           # spots x genes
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
        print(f"[{well}] SKIP: {C.shape[0]} spots after QC", flush=True)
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
    spots = pd.DataFrame({
        "accession": well, "gsm": gsm, "sample": well,
        "barcode": pos.index.to_numpy(),
        "array_row": pos["array_row"].to_numpy(int), "array_col": pos["array_col"].to_numpy(int),
        "pxl_row": pos["pxl_row_in_fullres"].to_numpy(float),
        "pxl_col": pos["pxl_col_in_fullres"].to_numpy(float),
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
        "n_up": len(u_f), "n_down": len(d_f),
    })
    summ = dict(accession=well, gsm=gsm, sample=well,
                n_spots=int(len(full)), n_up=len(u_f), n_down=len(d_f), n_immune=len(im),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score=round(float(full.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{well}] spots={len(full):5d} up={len(u_f)} dn={len(d_f)} imm={len(im)} "
          f"mean={full.mean():+.4f} sd={full.std():.3f} depth_rho={summ['depth_rho']:+.2f}", flush=True)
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

    rows, summs = [], []
    for well, gsm in SAMPLES.items():
        spots, summ = process(well, gsm, up_m, dn_m, imm_m)
        if spots is not None:
            rows.append(spots)
            summs.append(summ)
    if not rows:
        print("[skip] no usable Visium matrices")
        return
    spots = pd.concat(rows, ignore_index=True)
    summ = pd.DataFrame(summs)
    cov = summ[["sample", "n_up", "n_down"]].rename(
        columns={"n_up": "n_up_found", "n_down": "n_down_found"})
    cov["n_prog_found"] = cov.n_up_found + cov.n_down_found
    cov["n_prog_mapped"] = len(up_m) + len(dn_m)

    pd.DataFrame(cov).to_csv(f"{OUT_T}/60a_gse322686_ortholog_coverage.csv", index=False)
    spots.to_csv(f"{OUT_T}/60a_gse322686_spot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/60a_gse322686_sample_summary.csv", index=False)
    print(f"\n[out] {len(spots)} spots, {spots.accession.nunique()} sections, "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
