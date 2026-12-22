#!/usr/bin/env python3
"""
70a_label_reliability.py — is the within-cohort ceiling limited by the RELIABILITY of the label?

The within-cohort Phikon rho is 0.499 / 0.591 / 0.398 (KPMP / GSE250138 / GSE304669). Those numbers
are correlations with an OBSERVED index — a UCell signed score computed from ~1k counts per spot,
so it is a noisy measurement of the true programme activity. If the label's reliability is low, no
predictor can exceed sqrt(reliability).

This script estimates the label's reliability by SPLIT-HALF binomial thinning: every spot's UMI
counts are split into two independent halves (X ~ Binom(n, 0.5)), the identical UCell estimator
(MAXRANK 1500, slope-only depth residual) is applied to each half, and the two half-scores are
correlated across spots. Spearman-Brown gives the full-length reliability and sqrt() the implied
ceiling for a perfect predictor.

Also reports the observed / ceiling ratio.

Outputs (prefix 70a_):
  Tables/70a_label_reliability_summary.csv
  Tables/70a_label_reliability_per_slide.csv
  Plots/70a_label_reliability.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (scanpy for the KPMP h5). Seeds = 0.
Parallelism: samples under joblib (N_JOBS = 12).
"""
from __future__ import annotations

import glob
import os
import time

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy.stats import spearmanr

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
MIN_COUNTS_SPOT = 200
CHUNK = 2000
N_JOBS = min(12, os.cpu_count() or 1)

PHIKON_LODO = {"KPMP": 0.4994, "GSE250138": 0.5909, "GSE304669": 0.3983}


def ucell_pair(csr, masks, maxrank=MAXRANK, chunk=CHUNK, seed=SEED):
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


def half_scores(C, sym, up, dn, seed):
    """Split each spot's counts into two binomial halves and score both halves."""
    rng = np.random.default_rng(seed)
    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in up if g in s2i]
    d_f = [g for g in dn if g in s2i]

    def mask(gl):
        m = np.zeros(C.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    d1 = rng.binomial(C.data.astype(np.int64), 0.5).astype(np.float32)
    d2 = (C.data - d1).astype(np.float32)
    C1 = sp.csr_matrix((d1, C.indices, C.indptr), shape=C.shape)
    C2 = sp.csr_matrix((d2, C.indices, C.indptr), shape=C.shape)

    masks = [mask(u_f), mask(d_f)]
    su1, sd1 = ucell_pair(C1, masks, seed=seed + 1)
    su2, sd2 = ucell_pair(C2, masks, seed=seed + 1)

    tot1 = np.asarray(C1.sum(1)).ravel().astype(np.float64)
    tot2 = np.asarray(C2.sum(1)).ravel().astype(np.float64)

    def resid(full, tot):
        lc = np.log1p(tot)
        b = np.polyfit(lc, full, 1)[0]
        return full - b * (lc - lc.mean())

    return (resid((su1 - sd1).astype(np.float64), tot1),
            resid((su2 - sd2).astype(np.float64), tot2))


def score_sample(args):
    """One sample: load counts, QC, split, score. Returns a DataFrame(gsm, barcode, y1, y2)."""
    cohort, gsm, payload, up, dn, seed = args
    if cohort == "KPMP":
        import scanpy as sc
        A = sc.read_10x_h5(payload)
        A.var_names_make_unique()
        sym = np.asarray(A.var_names.astype(str))
        C = A.X.tocsr().astype(np.float32) if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X, np.float32))
        bc = np.asarray(A.obs_names.astype(str))
    else:
        mtx, bc_path, feat_path = payload
        mtx = scipy.io.mmread(mtx).tocsc()
        bc = pd.read_csv(bc_path, header=None)[0].astype(str).to_numpy()
        feat = pd.read_csv(feat_path, sep="\t", header=None)
        sym = feat[1].astype(str).to_numpy()
        C = sp.csr_matrix(mtx.T.astype(np.float32))

    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    C, bc = C[keep], bc[keep]

    y1, y2 = half_scores(C, sym, up, dn, seed)
    return pd.DataFrame(dict(cohort=cohort, gsm=gsm, barcode=bc, y1=y1, y2=y2))


def collect(cohort, up, dn):
    tasks = []
    if cohort == "KPMP":
        files = sorted(glob.glob(f"{DATA}/GSE183456/**/filtered_feature_bc_matrix.h5", recursive=True))
        for f in files:
            gsm = os.path.relpath(f, f"{DATA}/GSE183456").split(os.sep)[0].split("_")[0]
            tasks.append(("KPMP", gsm, f, up, dn, SEED))
    elif cohort == "GSE250138":
        gse = f"{DATA}/GSE250138"
        pres = sorted(os.path.basename(p).split("_scalefactors_json")[0]
                      for p in glob.glob(f"{gse}/*_scalefactors_json.json.gz"))
        for pre in pres:
            tasks.append(("GSE250138", pre.split("_")[0],
                          (os.path.join(gse, pre + "_matrix.mtx.gz"),
                           os.path.join(gse, pre + "_barcodes.tsv.gz"),
                           os.path.join(gse, pre + "_features.tsv.gz")), up, dn, SEED))
    elif cohort == "GSE304669":
        gse = f"{DATA}/GSE304669"
        pres = sorted(os.path.basename(p).replace("_matrix.mtx", "")
                      for p in glob.glob(f"{gse}/*_matrix.mtx"))
        for pre in pres:
            tasks.append(("GSE304669", pre.split("_")[0],
                          (os.path.join(gse, pre + "_matrix.mtx"),
                           os.path.join(gse, pre + "_barcodes.tsv"),
                           os.path.join(gse, pre + "_features.tsv")), up, dn, SEED))
    return tasks


def main():
    from joblib import Parallel, delayed
    t0 = time.time()
    prog = pd.read_csv(f"{BASE}/Tables/31c_conserved_program.csv")
    up = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    dn = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    print(f"[in] programme up={len(up)} down={len(dn)}", flush=True)

    rows, ps_rows = [], []
    for cohort in ["KPMP", "GSE250138", "GSE304669"]:
        tasks = collect(cohort, up, dn)
        res = Parallel(n_jobs=N_JOBS)(delayed(score_sample)(t) for t in tasks)
        d = pd.concat(res, ignore_index=True)

        # per-slide reliability, then pooled
        per_slide = []
        for gsm, g in d.groupby("gsm"):
            if len(g) > 10:
                per_slide.append(spearmanr(g.y1, g.y2).statistic)
        r_split = float(np.median(per_slide))
        # Spearman-Brown: reliability of the full-length score
        rel_full = 2 * r_split / (1 + r_split)
        ceil = float(np.sqrt(max(rel_full, 0)))
        obs = PHIKON_LODO[cohort]
        rows.append(dict(cohort=cohort, n_spots=len(d), n_slides=d.gsm.nunique(),
                         split_half_r=round(r_split, 4),
                         spearman_brown_reliability=round(rel_full, 4),
                         rho_ceiling=round(ceil, 4),
                         phikon_within_cohort_rho=obs,
                         observed_over_ceiling=round(obs / ceil, 4)))
        for gsm, g in d.groupby("gsm"):
            if len(g) > 10:
                ps_rows.append(dict(cohort=cohort, gsm=gsm, n=len(g),
                                    split_half_r=round(float(spearmanr(g.y1, g.y2).statistic), 4)))
        print(f"[70a] {cohort:10s} n={len(d):6d} split-half r={r_split:.3f} "
              f"-> SB reliability {rel_full:.3f} -> ceiling {ceil:.3f} "
              f"(Phikon {obs:.3f}, {100 * obs / ceil:.0f}% of ceiling)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/70a_label_reliability_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/70a_label_reliability_per_slide.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df.rho_ceiling, width=0.4, color=CP["jama"][2], label="reliability ceiling √rel")
    ax.bar(x + 0.2, df.phikon_within_cohort_rho, width=0.4, color=CP["jama"][1],
           label="Phikon within-cohort ρ")
    ax.set_xticks(x); ax.set_xticklabels(df.cohort.tolist(), fontsize=8)
    ax.set_ylabel("Spearman")
    ax.set_title("70a — how much of the ceiling is label reliability?")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/70a_label_reliability.pdf")
    fig.savefig(f"{OUT_P}/70a_label_reliability.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
