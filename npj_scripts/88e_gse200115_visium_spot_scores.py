#!/usr/bin/env python3
"""
88e_gse200115_visium_spot_scores.py — mouse Visium arm of GSE200115 (kidney resident-macrophage
microenvironments; bilateral ischaemia-reperfusion injury, BIRI: quiescent + 0.5/1/6/28 d,
3 mice per timepoint = 15 Visium sections).

Why this cohort: a new mouse kidney-injury deposit — a second cross-species generality test
alongside 88a/88b (86g left the mouse arm at 0.162 label-free).

Deposit shape (recorded): the series is MIXED — 15 Visium sections ship only
`*_filtered_feature_bc_matrix.h5` + a `tissue_hires_image.png`; there is NO tissue-positions
file, so:
  * spot scores are computed (the 10x h5 barcodes are the tissue-covered spots of the filtered
    matrix), but no array_row/array_col / pixel coordinates are written — a tissue-position
    dependent step (per-spot Moran, spot tiling for the H&E arm) is NOT available for this
    cohort and must not be faked;
  * the other 15 samples of the series are single-cell GEX h5 (not spatial) and are skipped.

Estimator: identical to 88a / 88b / 60a — human 760-gene 31c programme mapped to mouse
orthologs (Tables/31a_orthologs.tsv), UCell signed score, MAXRANK=1500, SEED tie-break,
slope-only depth correction (mean preserved), MIN_COUNTS_SPOT = 200 UMIs.

Annotations (deposit series matrix, parsed): disease_state (quiescent/uninjured | BIRI),
day (0, 0.5, 1, 6, 28) and mouse id from the sample title.

Outputs (prefix 88e_):
  npj_tables/88e_gse200115_visium_spot_scores.csv
  npj_tables/88e_gse200115_visium_sample_summary.csv
  npj_tables/88e_gse200115_ortholog_coverage.csv
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: joblib over the 15 sections (4 workers).
"""
from __future__ import annotations

import os
import re
import time

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, SEED  # noqa: E402
from geo_meta import read_series_matrix  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE200115"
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


def read_10x_h5(path):
    with h5py.File(path, "r") as f:
        g = f["matrix"]
        shape = tuple(g["shape"][:])
        data = g["data"][:].astype(np.float32)
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        barcodes = np.array([b.decode() for b in g["barcodes"][:]])
        sym = np.array([s.decode() for s in g["features"]["name"][:]])
    M = sp.csc_matrix((data, indices, indptr), shape=shape)      # genes x spots
    return sp.csr_matrix(M.T), barcodes, sym


def process(gsm, sample, meta, up_m, down_m, imm_m):
    C, bc, sym = read_10x_h5(os.path.join(GSE, f"{gsm}_{sample}_filtered_feature_bc_matrix.h5"))
    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    C, bc, tot = C[keep], bc[keep], tot[keep]
    if C.shape[0] < 100:
        print(f"[{sample}] SKIP: {C.shape[0]} spots after QC", flush=True)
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
        "accession": f"{gsm}_{sample}", "gsm": gsm, "sample": sample,
        "donor": meta["mouse"], "condition": meta["disease_state"], "day": meta["day"],
        "barcode": bc,
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
        "n_up": len(u_f), "n_down": len(d_f),
    })
    summ = dict(accession=f"{gsm}_{sample}", gsm=gsm, sample=sample,
                donor=meta["mouse"], condition=meta["disease_state"], day=meta["day"],
                has_coordinates=False,
                n_spots=int(len(full)), n_up=len(u_f), n_down=len(d_f), n_immune=len(im),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score_resid=round(float(full_r.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{sample:14s}] spots={len(full):5d} up={len(u_f)} dn={len(d_f)} "
          f"mean={full.mean():+.4f} depth_rho={summ['depth_rho']:+.2f}", flush=True)
    return spots, summ


def parse_title(title):
    """'day0p5mouse2_visium' -> day 0.5, mouse 'mouse2';  'quiscentmouse3_visium' -> day 0.0."""
    t = title.split("_")[0]
    mouse = re.search(r"mouse(\d+)", t).group(0)
    if t.startswith("qui"):
        day = 0.0
    else:
        m = re.search(r"day(\d+)(?:p(\d+))?", t)
        day = float(m.group(1)) + (float("0." + m.group(2)) if m.group(2) else 0.0)
    return day, mouse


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

    series, ann = read_series_matrix(f"{GSE}/GSE200115_series_matrix.txt.gz")
    print(f"[in] series: {series.get('title', '')[:70]}", flush=True)

    files = [f for f in sorted(os.listdir(GSE))
             if f.endswith("_filtered_feature_bc_matrix.h5") and "_visium" in f]
    pairs = []
    for fn in files:
        stem = fn[:-len("_filtered_feature_bc_matrix.h5")]
        gsm, sample = stem.split("_", 1)
        pairs.append((gsm, sample))
    print(f"[in] {len(pairs)} Visium sections (of {len(ann)} samples in the series; "
          f"the rest are single-cell GEX)", flush=True)

    metad = {}
    for gsm, sample in pairs:
        row = ann.loc[gsm]
        day, mouse = parse_title(row["title"])
        metad[(gsm, sample)] = dict(mouse=f"{mouse}", day=day,
                                    disease_state=row["disease_state"])
    tab = pd.DataFrame(list(metad.values()))
    print(f"[meta] days={sorted(tab['day'].unique())} · "
          f"states={tab.disease_state.value_counts().to_dict()}", flush=True)

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=4)(delayed(process)(g, s, metad[(g, s)], up_m, dn_m, imm_m)
                             for g, s in pairs)
    spots = pd.concat([o[0] for o in out if o[0] is not None], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out if o[1] is not None])

    cov = summ[["sample", "n_up", "n_down"]].rename(
        columns={"n_up": "n_up_found", "n_down": "n_down_found"})
    cov["n_prog_found"] = cov.n_up_found + cov.n_down_found
    cov["n_prog_mapped"] = len(up_m) + len(dn_m)

    cov.to_csv(f"{OUT_T}/88e_gse200115_ortholog_coverage.csv", index=False)
    spots.to_csv(f"{OUT_T}/88e_gse200115_visium_spot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/88e_gse200115_visium_sample_summary.csv", index=False)
    print("\n" + summ[["sample", "donor", "condition", "day", "n_spots", "n_up", "n_down",
                       "mean_score_resid", "depth_rho"]].to_string(index=False))
    print(f"\n[out] {len(spots)} spots, {spots['sample'].nunique()} sections, "
          f"{spots['donor'].nunique()} mice, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
