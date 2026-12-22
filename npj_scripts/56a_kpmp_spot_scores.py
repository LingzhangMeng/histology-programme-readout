#!/usr/bin/env python3
"""
56a_kpmp_spot_scores.py — SPOT-LEVEL programme scores for the KPMP Visium atlas
(GSE183456), the training table for the histology -> programme predictor
(npj Digital Medicine AI paper; Docs/PLAN_NPJDM_HISTOLOGY_AI.md, Phase 0).

WHY: 49e scores the KPMP Visium slides for the whole-transcriptome conserved
programme but saves only PER-SAMPLE summaries. The histology model needs the
per-spot target: barcode, spot coordinates (array + full-resolution pixels),
total counts, and the signed UCell programme score with the mean-preserving
depth residual used in 49e.

Estimator and QC are IDENTICAL to 49e: MIN_COUNTS_SPOT=200, UCell with
MAXRANK=1500 and the random tie-break seeded from SEED, slope-only depth
correction with a centred log-count covariate. The script re-derives the
per-sample mean / spot count / Moran's I and ASSERTS that they reproduce
49e_kpmp_spatial_samples.csv (so the spot table and the published summary
cannot drift apart).

Outputs (prefix 56a_):
  Tables/56a_kpmp_spot_scores.csv    one row per spot (25,851 spots, 23 slides)
  Tables/56a_kpmp_spot_summary.csv   per-slide summary + check vs 49e

Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
"""
from __future__ import annotations

import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore", message="Variable names are not unique")

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, KNN_K_VISIUM, N_PERM_MORAN, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
PROG = f"{BASE}/Tables/31c_conserved_program.csv"
KPMP = f"{DATA}/GSE183456"
META = f"{KPMP}/GSE183456_samples_metadata.csv"
REF49E = f"{BASE}/Tables/49e_kpmp_spatial_samples.csv"

K = KNN_K_VISIUM
N_PERM = N_PERM_MORAN
MIN_COUNTS_SPOT = 200

# same immune mini-signature as 49e (used only for the Moran check on the same graph)
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]

# Parallelism: joblib over the 23 slides (same as 49e; per-slide work is BLAS-bound and
# independent). 23 jobs on 16 cores — measured below.


def log(*a):
    print(*a, flush=True)


def ucell_pair(csr, masks, maxrank=MAXRANK, chunk=UCELL_CHUNK, seed=SEED):
    """UCell normalised U statistic for several signature masks; ranks each spot ONCE.

    maxU = n * N with N = min(maxrank, G) — the correct bound under rank-capping
    (identical to 36b / 39a / 49d / 49e).
    """
    rng = np.random.default_rng(seed)
    G = csr.shape[1]
    N = min(maxrank, G)
    ns = [int(m.sum()) for m in masks]
    outs = [np.empty(csr.shape[0], np.float32) for _ in masks]
    for i in range(0, csr.shape[0], chunk):
        blk = csr[i:i + chunk].toarray().astype(np.float32)
        blk += rng.random(blk.shape, dtype=np.float32) * 1e-4      # random tie-break
        order = np.argsort(-blk, axis=1, kind="quicksort")
        ranks = np.empty(blk.shape, np.float32)
        ranks[np.arange(blk.shape[0])[:, None], order] = np.arange(1, G + 1, dtype=np.float32)[None, :]
        np.minimum(ranks, maxrank, out=ranks)
        for j, (m, n) in enumerate(zip(masks, ns)):
            U = ranks[:, m].sum(1)
            minU, maxU = n * (n + 1) / 2.0, n * float(N)
            outs[j][i:i + chunk] = (maxU - U) / (maxU - minU)
    return outs


def morans_i(z, W, S0):
    return float((len(z) / S0) * (z @ (W @ z)) / (z @ z))


def row_normalize(W):
    rs = np.asarray(W.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    return sp.diags(1.0 / rs) @ W


def moran_check(coords, prog, k, rng):
    """Moran's I + value-permutation p on the kNN spot graph (same as 49e)."""
    n = len(prog)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, nbr = nn.kneighbors(coords)
    nbr = nbr[:, 1:]
    W = sp.csr_matrix((np.ones(n * k, np.float32),
                       (np.repeat(np.arange(n), k), nbr.ravel())), shape=(n, n))
    S0 = float(W.sum())
    z = prog - prog.mean()
    obs_I = morans_i(z, W, S0)
    perm_I = np.array([morans_i(z[rng.permutation(n)], W, S0) for _ in range(N_PERM)])
    p = float((perm_I >= obs_I).sum() + 1) / (N_PERM + 1)
    return obs_I, p


def find_sample_files(gsm):
    h5 = glob.glob(f"{KPMP}/{gsm}*/**/filtered_feature_bc_matrix.h5", recursive=True) \
        or glob.glob(f"{KPMP}/{gsm}*/filtered_feature_bc_matrix.h5")
    pos = glob.glob(f"{KPMP}/{gsm}*/**/tissue_positions_list.csv", recursive=True) \
        or glob.glob(f"{KPMP}/{gsm}*/**/tissue_positions.csv", recursive=True)
    return (h5[0] if h5 else None), (pos[0] if pos else None)


def read_positions(path):
    """Space Ranger tissue positions -> DataFrame indexed by barcode (pxl_row / pxl_col)."""
    df = pd.read_csv(path, header=None)
    if str(df.iloc[0, 0]).lower().startswith("barcode"):
        df = df.iloc[1:].reset_index(drop=True)
    df = df.iloc[:, :6]
    df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    df["barcode"] = df["barcode"].astype(str)
    return df.set_index("barcode")


def process(gsm, title, disease, up_full, dn_full):
    h5, posf = find_sample_files(gsm)
    if h5 is None or posf is None:
        log(f"[{gsm}] SKIP: missing h5/positions")
        return None
    A = sc.read_10x_h5(h5)
    A.var_names_make_unique()
    A.var_names = A.var_names.astype(str)
    C = A.X.tocsr().astype(np.float32) if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X, np.float32))
    bcs = np.asarray(A.obs_names.astype(str))

    pos = read_positions(posf)
    common = pd.Index(bcs).intersection(pos.index)
    bi = pd.Index(bcs).get_indexer(common)
    C = C[bi]
    pos = pos.loc[common]

    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    C = C[keep]
    pos = pos.iloc[np.where(keep)[0]]
    tot = tot[keep]
    if C.shape[0] < 200:
        log(f"[{gsm}] SKIP: only {C.shape[0]} spots after QC")
        return None

    s2i = {s: i for i, s in enumerate(A.var_names)}
    u_f = [g for g in up_full if g in s2i]
    d_f = [g for g in dn_full if g in s2i]
    im = [g for g in IMMUNE if g in s2i]
    if len(u_f) < 10 or len(d_f) < 10:
        log(f"[{gsm}] SKIP: programme coverage too low (up={len(u_f)} down={len(d_f)})")
        return None

    def mask(gl):
        m = np.zeros(C.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    su_f, sd_f, si = ucell_pair(C, [mask(u_f), mask(d_f), mask(im)])
    full = (su_f - sd_f).astype(np.float64)
    immv = si.astype(np.float64)

    # depth control identical to 49e: slope-only, centred covariate -> mean preserved
    lc = np.log1p(tot)
    lc0 = lc - lc.mean()
    b_full = np.polyfit(lc, full, 1)[0]
    full_r = full - b_full * lc0

    coords = pos[["pxl_row", "pxl_col"]].to_numpy(float)
    rng = np.random.default_rng(SEED)
    I_f, pI_f = moran_check(coords, full_r, K, rng)

    ng = np.asarray((C > 0).sum(1)).ravel().astype(np.int32)
    spots = pd.DataFrame({
        "gsm": gsm,
        "title": title,
        "disease": disease,
        "barcode": pos.index.to_numpy(),
        "array_row": pos["array_row"].to_numpy(int),
        "array_col": pos["array_col"].to_numpy(int),
        "pxl_row": pos["pxl_row"].to_numpy(float),
        "pxl_col": pos["pxl_col"].to_numpy(float),
        "total_counts": tot.astype(np.float64),
        "n_genes": ng,
        "score_full": full,
        "score_full_resid": full_r,
        "score_immune": immv,
    })
    summ = dict(gsm=gsm, title=title, disease=disease, n_spots=int(len(full)),
                n_up=len(u_f), n_down=len(d_f),
                mean_full=round(float(full.mean()), 4),
                mean_full_resid=round(float(full_r.mean()), 4),
                morans_I_full=round(I_f, 6), moran_p_full=pI_f,
                depth_rho_raw=round(float(stats.spearmanr(full, lc).statistic), 3))
    log(f"[{gsm}] {title[:20]:20s} spots={len(full):5d} mean={full.mean():+.4f} "
        f"Moran={I_f:+.4f} (p={pI_f:.4g})")
    return spots, summ


def main():
    t0 = time.time()
    os.makedirs(OUT_T, exist_ok=True)

    prog = pd.read_csv(PROG)
    up_all = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    dn_all = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    log(f"[prog] up={len(up_all)} down={len(dn_all)}")

    meta = pd.read_csv(META)
    jobs = [(r.gsm, r.title, r.disease) for r in meta.itertuples()]

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=min(16, len(jobs)))(delayed(process)(g, t, d, up_all, dn_all) for g, t, d in jobs)
    out = [o for o in out if o]

    spots = pd.concat([o[0] for o in out], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out]).sort_values(["disease", "gsm"]).reset_index(drop=True)

    # ---- check reproduction of 49e's per-sample summary -------------------------
    ref = pd.read_csv(REF49E)
    m = summ.merge(ref[["gsm", "n_spots", "mean_full", "mean_full_resid", "morans_I_full",
                        "moran_p_full"]], on="gsm", suffixes=("", "_49e"))
    m["d_spots"] = m.n_spots - m.n_spots_49e
    m["d_mean"] = (m.mean_full - m.mean_full_49e).abs()
    m["d_I"] = (m.morans_I_full - m.morans_I_full_49e).abs()
    log("\n[check vs 49e]\n" + m[["gsm", "n_spots", "n_spots_49e", "d_spots", "mean_full",
                                   "mean_full_49e", "d_mean", "morans_I_full", "d_I"]].to_string(index=False))
    log(f"\n[check] max |d_spots|={m.d_spots.abs().max()}  max |d_mean|={m.d_mean.max():.5f}  "
        f"max |d_moran|={m.d_I.max():.2e}")

    summ.to_csv(f"{OUT_T}/56a_kpmp_spot_summary.csv", index=False)
    spots.to_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv", index=False)
    log(f"\n[out] spot rows={len(spots)}  slides={spots.gsm.nunique()}  "
        f"mean range {spots.score_full_resid.mean():+.4f}  ({time.time() - t0:.1f} s)")

    # hard gate: the spot table MUST reproduce 49e, otherwise stop before any model is trained
    assert (m.d_spots.abs() <= 0).all(), "spot counts differ from 49e"
    assert (m.d_mean.max() < 1e-3), "per-slide mean score differs from 49e"
    assert (m.d_I.max() < 1e-4), "Moran's I differs from 49e"
    log("[gate] spot table reproduces 49e per-sample summary ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
