#!/usr/bin/env python3
"""
68a_nuclei_density_control.py — the reviewer's "it's just nuclei density" objection.

A trivial morphological proxy could in principle predict the programme score. This script computes
simple hand-crafted morphology descriptors per tile — nuclei fraction, nuclei count, edge density,
haematoxylin density — and asks: how much of the within-cohort programme score do they explain
(leave-one-donor-out, the same protocol as the Phikon model)?

The nuclei descriptors come from the colour-blind haematoxylin tiles (`tiles_h`, 62a recipe, one
FROZEN global map for all cohorts → comparable across cohorts):
  nuc_frac    fraction of pixels whose H-rendered value is <= 100 (nuclei dark)
  nuc_count   connected components of that mask with >= 20 px
  edge_density  mean |gradient| of the H-rendered image
  h_mean, h_sd  mean / sd of the H-rendered image
  gray_mean, gray_sd  luminance
Reference rows (quoted): the 27-number colour descriptor and the Phikon model, same protocol
(56c colour 0.3869 KPMP; 56f Phikon 0.4994 KPMP; 57c/61c for the other cohorts).

Outputs (prefix 68a_):
  Tables/68a_nuclei_baseline_summary.csv
  Plots/68a_nuclei_baseline.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: slides in parallel (joblib, N_JOBS = 12).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
ALPHAS = np.logspace(-1, 4, 11)
N_JOBS = min(12, os.cpu_count() or 1)

COHORTS = {
    "KPMP": dict(idx=f"{OUT_T}/56b_kpmp_tile_index.csv", hdir=f"{OBJ}/GSE183456/tiles_h",
                 tdir=f"{OBJ}/GSE183456/tiles", sample="gsm", donor="donor"),
    "GSE250138": dict(idx=f"{OUT_T}/57b_gse250138_tile_index.csv",
                      hdir=f"{OBJ}/GSE250138/tiles_h", tdir=f"{OBJ}/GSE250138/tiles",
                      sample="accession", donor="donor"),
    "GSE304669": dict(idx=f"{OUT_T}/61b_gse304669_tile_index.csv",
                      hdir=f"{OBJ}/GSE304669/tiles_h", tdir=f"{OBJ}/GSE304669/tiles",
                      sample="accession", donor="donor"),
}
PHIKON_LODO = {"KPMP": 0.4994, "GSE250138": 0.5909, "GSE304669": 0.3983}
COLOUR_LODO = {"KPMP": 0.3869, "GSE250138": 0.202, "GSE304669": 0.220}


def features_h(h):
    """(m,224,224) uint8 haematoxylin tiles -> 5 descriptors per tile."""
    hf = h.astype(np.float32)
    m = hf <= 100.0                      # nuclei mask (rendered: nuclei dark)
    nuc_frac = m.mean(axis=(1, 2))
    h_mean = hf.mean(axis=(1, 2))
    h_sd = hf.std(axis=(1, 2))
    gx = np.abs(np.diff(hf, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(hf, axis=1)).mean(axis=(1, 2))
    edge = gx + gy
    cnt = np.empty(len(h), np.int32)
    for i in range(len(h)):
        lab, n = ndimage.label(m[i])
        if n:
            sizes = np.bincount(lab.ravel())
            cnt[i] = int((sizes[1:] >= 20).sum())
        else:
            cnt[i] = 0
    return np.stack([nuc_frac, cnt.astype(np.float32), edge, h_mean, h_sd], 1)


def slide_feats(fp_h, fp_rgb):
    h = np.load(fp_h, mmap_mode="r")
    rgb = np.load(fp_rgb, mmap_mode="r")
    n = len(h)
    out = np.zeros((n, 7), np.float32)
    for i in range(0, n, 512):
        hh = np.array(h[i:i + 512])
        out[i:i + 512, :5] = features_h(hh)
        rr = np.array(rgb[i:i + 512]).astype(np.float32).mean(3)
        out[i:i + 512, 5] = rr.mean(axis=(1, 2))
        out[i:i + 512, 6] = rr.std(axis=(1, 2))
    return out


def _lodo_fold(X, y, donor, d):
    tr, te = donor != d, donor == d
    s = StandardScaler().fit(X[tr])
    m = RidgeCV(alphas=ALPHAS).fit(s.transform(X[tr]), y[tr])
    return te, m.predict(s.transform(X[te]))


def metrics(y, pred, sample):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
             if len(np.unique(y[sample == s])) > 1]
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    aucs = []
    for s in np.unique(sample):
        ms = sample == s
        thr = np.quantile(y[ms], 0.75)
        if (y[ms] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[ms] > thr, pred[ms]))
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4))


def main():
    t0 = time.time()
    names = ["nuc_frac", "nuc_count", "edge_density", "h_mean", "h_sd", "gray_mean", "gray_sd"]
    rows = []
    for c, cfg in COHORTS.items():
        idx = pd.read_csv(cfg["idx"])
        if c == "KPMP":
            ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
            idx = idx.merge(ks, on=["gsm", "barcode"], how="left")
            idx["donor"] = idx["title"].astype(str).str.split("/").str[0].str.strip()
        elif c == "GSE250138":
            idx["donor"] = idx["sample"].str.split("_").str[0]
        idx = idx.reset_index(drop=True)
        # per-slide feature computation in parallel
        res = Parallel(n_jobs=N_JOBS)(
            delayed(slide_feats)(os.path.join(cfg["hdir"], tf.replace("tiles224_", "tiles224h_")),
                                 os.path.join(cfg["tdir"], tf))
            for tf in idx.tile_file.unique())
        # reassemble in idx order
        feat = {}
        pos = 0
        for tf in idx.tile_file.unique():
            g = idx[idx.tile_file == tf]
            feat[tf] = (g.index.to_numpy(), res[pos]); pos += 1
        X = np.zeros((len(idx), 7), np.float32)
        for tf, (ii, F) in feat.items():
            X[ii] = F
        d = pd.DataFrame(X, columns=names)
        d["cohort"] = c
        d.to_csv(f"{OUT_T}/68a_nuclei_features_{c}.csv", index=False)

        y = idx.score_full_resid.to_numpy(float)
        donor = idx.donor.astype(str).to_numpy()
        sample = idx[cfg["sample"]].astype(str).to_numpy()
        folds = Parallel(n_jobs=min(8, N_JOBS))(delayed(_lodo_fold)(X, y, donor, dd)
                                                for dd in np.unique(donor))
        p = np.empty(len(y))
        for te, pr in folds:
            p[te] = pr
        met = metrics(y, p, sample)
        rows.append(dict(cohort=c, model="nuclei_morphology_7feats", **met,
                         phikon_lodo=PHIKON_LODO[c], colour_lodo=COLOUR_LODO[c]))
        print(f"[68a] {c:10s} nuclei-7 per-sample {met['spearman_per_sample_median']:+.3f} "
              f"| Phikon {PHIKON_LODO[c]:.3f} | colour {COLOUR_LODO[c]:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/68a_nuclei_baseline_summary.csv", index=False)

    # ---- univariate correlations (what does nuclei density alone do?)
    uni = []
    for c in COHORTS:
        d = pd.read_csv(f"{OUT_T}/68a_nuclei_features_{c}.csv")
        idx = pd.read_csv(COHORTS[c]["idx"])
        y = idx.score_full_resid.to_numpy(float)
        for nm in names:
            uni.append(dict(cohort=c, feature=nm,
                            spearman_pooled=round(float(spearmanr(y, d[nm].to_numpy()).statistic), 4)))
    pd.DataFrame(uni).to_csv(f"{OUT_T}/68a_nuclei_univariate.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(COHORTS))
    w = 0.26
    ax.bar(x - w, df.phikon_lodo, width=w, color=CP["jama"][1], label="Phikon (768-d)")
    ax.bar(x, df.colour_lodo, width=w, color=CP["jama"][2], label="27-number colour descriptor")
    ax.bar(x + w, df.spearman_per_sample_median, width=w, color=CP["jama"][4],
           label="nuclei/morphology (7 features)")
    ax.set_xticks(x); ax.set_xticklabels(list(COHORTS), fontsize=8)
    ax.set_ylabel("within-cohort LODO per-sample Spearman")
    ax.set_title("68a — is it just nuclei density?")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/68a_nuclei_baseline.pdf")
    fig.savefig(f"{OUT_P}/68a_nuclei_baseline.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
