#!/usr/bin/env python3
"""
83b_gse317226_visiumhd_pseudospots.py — GSE317226 is Visium HD (8 um bins, Space Ranger 3.1.1).

A Visium HD 8-um bin is sub-cellular, so it is not comparable with the 55-um Visium spot the
rest of the study is scored in. This script aggregates the in-tissue 8-um bins onto a 7 x 7
pseudo-spot grid (7 x 8 um = 56 um, the closest integer grid to a 55-um Visium spot), scores
the 760-gene programme on the pseudo-spots with the frozen 77a estimator (UCell, MAXRANK 1500,
slope-only depth correction, MIN_COUNTS 200) and writes the tables the tile/embedding steps
need (the tile step crops around the pseudo-spot centre).

Decisions (recorded, not implicit):
  * grid: pseudo-spot = (array_row // 7, array_col // 7) of the 8-um bin grid;
  * counts summed over the member bins; pxl centre = mean of member-bin centres;
  * a pseudo-spot keeps MIN_COUNTS 200 summed counts;
  * the same 760-gene programme / 31c direction as every other cohort.

Outputs (prefix 83b_):
  npj_tables/83b_gse317226_pseudospot_scores.csv
  npj_tables/83b_gse317226_sample_summary.csv
Env : /home/meng/envs/spatial/bin/python (pyarrow). Seeds = 0.
Parallelism: joblib over the 4 sections (3 workers).
"""
from __future__ import annotations

import gzip
import os
import shutil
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
GSE = f"{DATA}/GSE317226"
PROG = f"{BASE}/Tables/31c_conserved_program.csv"

GRID = 7                 # 7 x 8 um = 56 um pseudo-spot
MIN_COUNTS_SPOT = 200
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]


def ucell(csr, masks, maxrank=MAXRANK, chunk=UCELL_CHUNK, seed=SEED):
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


def plain(path):
    if not os.path.exists(path):
        with gzip.open(path + ".gz", "rb") as f_in, open(path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return path


def process(prefix):
    mtx = scipy.io.mmread(plain(f"{GSE}/{prefix}_matrix.mtx")).tocsc()            # genes x bins
    bc = pd.read_csv(plain(f"{GSE}/{prefix}_barcodes.tsv"), header=None)[0].astype(str)
    feat = pd.read_csv(plain(f"{GSE}/{prefix}_features.tsv"), sep="\t", header=None)
    sym = feat[1].astype(str).to_numpy()
    pos = pd.read_parquet(plain(f"{GSE}/{prefix}_tissue_positions.parquet"))
    pos = pos.set_index("barcode").loc[bc.to_numpy()]
    it = pos["in_tissue"].to_numpy() == 1

    C = sp.csr_matrix(mtx.T.astype(np.float32))[it]                              # bins x genes
    pos = pos.iloc[np.where(it)[0]]

    key = list(zip(pos["array_row"].to_numpy() // GRID, pos["array_col"].to_numpy() // GRID))
    key = pd.Series([f"{a}_{b}" for a, b in key])
    codes, uniq = pd.factorize(key)
    G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))),
                      shape=(len(uniq), len(codes)))
    Cp = (G @ C).tocsr()                                                        # pseudo x genes
    tot = np.asarray(Cp.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    Cp, tot = Cp[keep], tot[keep]
    grp = pd.DataFrame({"g": uniq, "code": np.arange(len(uniq))}).set_index("g")
    centre = (pd.DataFrame({"g": key.to_numpy(), "r": pos["pxl_row_in_fullres"].to_numpy(),
                            "c": pos["pxl_col_in_fullres"].to_numpy(),
                            "ar": pos["array_row"].to_numpy(),
                            "ac": pos["array_col"].to_numpy()})
              .groupby("g").mean())
    centre = centre.loc[[u for u, k in zip(uniq, keep) if k]]

    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in UP if g in s2i]
    d_f = [g for g in DN if g in s2i]
    im = [g for g in IMMUNE if g in s2i]

    def mask(gl):
        m = np.zeros(Cp.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    su, sd, si = ucell(Cp, [mask(u_f), mask(d_f), mask(im)])
    full = (su - sd).astype(np.float64)
    lc = np.log1p(tot)
    b = np.polyfit(lc, full, 1)[0]
    full_r = full - b * (lc - lc.mean())
    ng = np.asarray((Cp > 0).sum(1)).ravel().astype(np.int32)

    gsm, sample = prefix.split("_", 1)
    out = pd.DataFrame({
        "accession": prefix, "gsm": gsm, "sample": sample, "donor": sample,
        "condition": sample, "barcode": centre.index.to_numpy(),
        "array_row": centre["ar"].to_numpy(), "array_col": centre["ac"].to_numpy(),
        "pxl_row": centre["r"].to_numpy(), "pxl_col": centre["c"].to_numpy(),
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
    })
    summ = dict(accession=prefix, gsm=gsm, sample=sample, donor=sample,
                n_bins_in_tissue=int(it.sum()), n_pseudospots=int(len(full)),
                n_up=len(u_f), n_down=len(d_f),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score_resid=round(float(full_r.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{prefix}] bins_in_tissue={int(it.sum()):6d} pseudospots={len(full):5d} "
          f"up={len(u_f)} dn={len(d_f)} mean={full.mean():+.4f} "
          f"depth_rho={summ['depth_rho']:+.2f}", flush=True)
    return out, summ


def main():
    t0 = time.time()
    prog = pd.read_csv(PROG)
    global UP, DN
    UP = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    DN = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    prefixes = sorted({f.split("_scalefactors_json")[0] for f in os.listdir(GSE)
                       if f.endswith("_scalefactors_json.json.gz")})
    print(f"[in] {len(prefixes)} sections; programme up={len(UP)} down={len(DN)}", flush=True)

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=3)(delayed(process)(p) for p in prefixes)
    spots = pd.concat([o[0] for o in out], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out])
    spots.to_csv(f"{OUT_T}/83b_gse317226_pseudospot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/83b_gse317226_sample_summary.csv", index=False)
    print("\n" + summ.to_string(index=False))
    print(f"\n[done] {len(spots)} pseudo-spots, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
