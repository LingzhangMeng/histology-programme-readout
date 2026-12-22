#!/usr/bin/env python3
"""
56d_colour_diagnosis.py — WHY does a colour descriptor predict the programme score?

Phase-1 gate (56c) was NO-GO: frozen ImageNet ResNet-18 did not beat a 27-number
colour descriptor (per-donor Spearman 0.362 vs 0.387, Wilcoxon p=0.87).
This script diagnoses what the colour signal actually is:

  A colour_raw        the 56c descriptor on the raw tiles (reference = 0.387)
  B colour_slidenorm  Reinhard (Lab) stain normalisation per slide -> same descriptor
  C hed_nuclei        Haematoxylin/Eosin deconvolution: H/E stats, nuclear fraction
                      (Otsu on H), nuclei count proxy (connected components)
  D colour_tilenorm   per-tile z-scored RGB -> same descriptor (local contrast only)
  E hed_slidenorm     the same H/E features on the Reinhard-normalised tiles

Same protocol as 56c: ridge (RidgeCV), LEAVE-ONE-DONOR-OUT (22 donors),
z-scored features inside the fold, per-donor Spearman + pooled + between-slide + AUC.

Reading:
  * if B collapses to ~0  -> the signal is slide-level staining, not morphology
  * if C >= A             -> nuclear density/morphology (not just tint) carries it
  * if D survives         -> local contrast texture, not absolute colour

Outputs (prefix 56d_):
  Tables/56d_colour_diagnosis_summary.csv
  Tables/56d_colour_diagnosis_perfold.csv
  Plots/56d_colour_diagnosis.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (skimage + scipy). Seeds = 0.
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from skimage.color import rgb2hed, rgb2lab, lab2rgb
from skimage.filters import threshold_otsu
from scipy import ndimage as ndi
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

warnings.filterwarnings("ignore", message="Variable names are not unique")

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
TILE_DIR = f"{OBJ}/GSE183456/tiles"
INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"

ALPHAS = np.logspace(-1, 4, 11)
CHUNK = 256


# ---------------------------------------------------------------- colour descriptor (same as 56c)
def colour_desc(a):
    """a: float32 (n,224,224,3) 0..255 -> 27-d colour/texture descriptor."""
    rgb_mean = a.mean(axis=(1, 2))
    rgb_std = a.std(axis=(1, 2))
    gray = a.mean(axis=3)
    q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
    hist = hist / hist.sum(1, keepdims=True)
    return np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1).astype(np.float32)


def nuclei_desc(a):
    """H&E deconvolution + nuclear morphology, a (n,224,224,3) 0..1 -> features."""
    hed = rgb2hed(a)
    H, E = hed[..., 0], hed[..., 1]
    out = [H.mean((1, 2)), H.std((1, 2)), E.mean((1, 2)), E.std((1, 2))]
    out.append(np.percentile(H, 90, axis=(1, 2)))
    out.append(np.percentile(H, 50, axis=(1, 2)))
    frac, ncomp, area = [], [], []
    for i in range(H.shape[0]):
        thr = threshold_otsu(H[i])
        m = H[i] > thr
        frac.append(m.mean())
        lab, n = ndi.label(m)
        ncomp.append(n)
        area.append(float(m.mean() / max(n, 1)))
    out += [np.array(frac), np.array(ncomp, float), np.array(area)]
    return np.stack(out, 1).astype(np.float32)


def slide_lab_stats(arr):
    """Pixel-level Lab mean/std for a slide (chunked)."""
    n = arr.shape[0]
    s = np.zeros(3)
    ss = np.zeros(3)
    cnt = 0
    for i in range(0, n, CHUNK):
        a = arr[i:i + CHUNK].astype(np.float32) / 255.0
        lab = rgb2lab(a).reshape(-1, 3)
        s += lab.sum(0)
        ss += (lab ** 2).sum(0)
        cnt += lab.shape[0]
    mu = s / cnt
    sd = np.sqrt(np.maximum(ss / cnt - mu ** 2, 1e-8))
    return mu, sd


# ---------------------------------------------------------------- per-slide feature building
def slide_features(gsm, rows, ref_mu, ref_sd):
    arr = np.load(os.path.join(TILE_DIR, f"tiles224_{gsm}.npy"), mmap_mode="r")
    arr = arr[rows]
    n = arr.shape[0]

    # slide-level pixel statistics (Reinhard reference for this slide)
    mu_s, sd_s = slide_lab_stats(arr)

    d_raw = np.zeros((n, 27), np.float32)
    d_sn = np.zeros((n, 27), np.float32)
    d_hed = np.zeros((n, 9), np.float32)
    d_hsn = np.zeros((n, 9), np.float32)
    d_tn = np.zeros((n, 27), np.float32)

    for i in range(0, n, CHUNK):
        u8 = arr[i:i + CHUNK]
        a01 = u8.astype(np.float32) / 255.0
        a255 = a01 * 255.0
        d_raw[i:i + CHUNK] = colour_desc(a255)

        # Reinhard stain normalisation: this slide's Lab -> the pooled reference statistics
        lab = rgb2lab(a01)
        lab_sn = (lab - mu_s) / sd_s * ref_sd + ref_mu
        rgb_sn = np.clip(lab2rgb(lab_sn), 0, 1)
        d_sn[i:i + CHUNK] = colour_desc(rgb_sn.astype(np.float32) * 255.0)

        d_hed[i:i + CHUNK] = nuclei_desc(a01)
        d_hsn[i:i + CHUNK] = nuclei_desc(rgb_sn.astype(np.float32))

        # per-tile z-score (local contrast only)
        tn = (a255 - a255.mean((1, 2), keepdims=True)) / (a255.std((1, 2), keepdims=True) + 1e-6)
        d_tn[i:i + CHUNK] = colour_desc(tn * 50.0 + 128.0)

    return d_raw, d_sn, d_hed, d_hsn, d_tn


# ---------------------------------------------------------------- evaluation (same as 56c)
def oof_ridge(X, y, groups):
    preds = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), y[tr])
        preds[te] = m.predict(sc.transform(X[te]))
    return preds


def summarise(tag, y, pred, groups, slides):
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if len(np.unique(y[m])) > 1:
            vals.append(spearmanr(y[m], pred[m]).statistic)
    vals = np.array(vals)
    sm_y = pd.Series(y).groupby(slides).mean()
    sm_p = pd.Series(pred).groupby(slides).mean()
    aucs = []
    for s in np.unique(slides):
        m = slides == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(feature=tag, spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_donor_median=round(float(np.median(vals)), 4),
                spearman_per_donor_q25=round(float(np.percentile(vals, 25)), 4),
                spearman_per_donor_q75=round(float(np.percentile(vals, 75)), 4),
                spearman_between_slide=round(float(spearmanr(sm_y, sm_p).statistic), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4))


def main():
    t0 = time.time()
    idx = pd.read_csv(INDEX)
    sc = pd.read_csv(SCORES)[["gsm", "barcode", "title"]]
    idx = idx.merge(sc, on=["gsm", "barcode"], how="left")
    idx["donor"] = idx["title"].astype(str).str.split("/").str[0].str.strip()

    y = idx["score_full_resid"].to_numpy(float)
    groups = idx["donor"].to_numpy()
    slides = idx["gsm"].to_numpy()
    print(f"[in] {len(idx)} spots, {idx.gsm.nunique()} slides, {idx.donor.nunique()} donors", flush=True)

    # global Lab reference (subsample 40 tiles per slide)
    rng = np.random.default_rng(SEED)
    mus, sds = [], []
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(TILE_DIR, f"tiles224_{gsm}.npy"), mmap_mode="r")
        sub = arr[np.sort(rng.choice(len(g), size=min(40, len(g)), replace=False))]
        mu, sd = slide_lab_stats(sub)
        mus.append(mu)
        sds.append(sd)
    ref_mu = np.mean(mus, 0)
    ref_sd = np.mean(sds, 0)
    print("[ref] Lab mean", ref_mu.round(2), "sd", ref_sd.round(2), flush=True)

    F = {k: np.zeros((len(idx), d), np.float32) for k, d in
         [("colour_raw", 27), ("colour_slidenorm", 27), ("hed_nuclei", 9),
          ("hed_slidenorm", 9), ("colour_tilenorm", 27)]}

    from joblib import Parallel, delayed
    outs = Parallel(n_jobs=12)(delayed(slide_features)(gsm, g.tile_row.to_numpy(), ref_mu, ref_sd)
                               for gsm, g in idx.groupby("gsm"))
    # rows were grouped in the same gsm order as idx.groupby('gsm') -> re-scatter
    for (gsm, g), (dr, ds, dh, dhs, dt) in zip(idx.groupby("gsm"), outs):
        n = len(g)
        sel = g.index.to_numpy()
        F["colour_raw"][sel] = dr
        F["colour_slidenorm"][sel] = ds
        F["hed_nuclei"][sel] = dh
        F["hed_slidenorm"][sel] = dhs
        F["colour_tilenorm"][sel] = dt
    print(f"[feat] built in {time.time() - t0:.0f}s", flush=True)

    rows, per = [], []
    for tag, X in F.items():
        pred = oof_ridge(X, y, groups)
        s = summarise(tag, y, pred, groups, slides)
        s["n_features"] = X.shape[1]
        rows.append(s)
        for g in np.unique(groups):
            m = groups == g
            if len(np.unique(y[m])) > 1:
                per.append(dict(feature=tag, donor=g, spearman=round(float(spearmanr(y[m], pred[m]).statistic), 4)))
        print(f"[{tag:17s}] pooled={s['spearman_pooled']:+.3f} perchdon={s['spearman_per_donor_median']:+.3f} "
              f"between={s['spearman_between_slide']:+.3f} AUC={s['auc_topquartile_median']:.3f}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT_T}/56d_colour_diagnosis_summary.csv", index=False)
    pd.DataFrame(per).to_csv(f"{OUT_T}/56d_colour_diagnosis_perfold.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    pv = pd.DataFrame(per)
    names = list(summary.feature)
    ax[0].boxplot([pv.query("feature == @n").spearman.to_numpy() for n in names], tick_labels=names)
    ax[0].tick_params(axis="x", rotation=40, labelsize=7)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("per-donor Spearman (out-of-donor)")
    ax[0].set_title("a  colour descriptors vs morphology")
    ax[1].bar(range(len(summary)), summary.spearman_per_donor_median, color="#4c72b0")
    ax[1].set_xticks(range(len(summary)))
    ax[1].set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    ax[1].set_ylabel("median per-donor Spearman")
    ax[1].set_title("b  what carries the signal")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/56d_colour_diagnosis.pdf")
    fig.savefig(f"{OUT_P}/56d_colour_diagnosis.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
