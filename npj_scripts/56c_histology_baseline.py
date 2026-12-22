#!/usr/bin/env python3
"""
56c_histology_baseline.py — Phase 1 GO / NO-GO: can an H&E tile predict the conserved
programme score?

Design (pre-set in Docs/PLAN_NPJDM_HISTOLOGY_AI.md):
  * target  : score_full_resid (56a) — the 49e depth-residual programme score per spot
  * features: frozen ImageNet ResNet-18 embeddings (avgpool 512-d) of the 224px tiles (56b)
              + colour/texture descriptor baseline
              + 16x16 grey pixel baseline
  * CV      : LEAVE-ONE-DONOR-OUT — 23 slides but 22 donors
              ("28-12265/Cortex" and "28-12265/Medulla" are the same kidney)
  * model   : ridge (alpha by internal RidgeCV), features z-scored inside the fold
  * controls: global label shuffle; slide-mean-only has no within-slide ranking by construction
  * metrics : pooled OOF Spearman, per-donor Spearman (median, IQR), between-slide Spearman
              (slide means), within-slide AUC for the top-quartile spots
  * GATE    : median out-of-donor Spearman >= 0.35 AND clearly above the colour baseline

Outputs (prefix 56c_):
  Tables/56c_baseline_summary.csv
  Tables/56c_baseline_perfold.csv
  Plots/56c_baseline.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch + torchvision + ROCm GPU). Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from torchvision import models
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
TILE_DIR = f"{OBJ}/GSE183456/tiles"
FEAT_DIR = f"{OBJ}/GSE183456/feats"
INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"

N_JOBS = 1          # GPU loop (sequential); ridge fits are closed-form
ALPHAS = np.logspace(-1, 4, 11)
BATCH = 128


# ------------------------------------------------------------------ features
def resnet18_features(idx):
    """Frozen ImageNet ResNet-18 avgpool embedding for every tile (cached)."""
    cache = f"{FEAT_DIR}/resnet18_avgpool.npy"
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    out = np.empty((len(idx), 512), np.float32)
    t0 = time.time()
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(TILE_DIR, g.tile_file.iloc[0]))      # (n,224,224,3)
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(x).float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[feat] {gsm} n={len(rows)} cumulative {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def colour_features(idx):
    """Cheap colour/texture descriptor per tile (no CNN)."""
    feats = []
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(TILE_DIR, g.tile_file.iloc[0]))
        a = arr.astype(np.float32)
        rows = g.tile_row.to_numpy()
        a = a[rows]
        rgb_mean = a.mean(axis=(1, 2))                      # 3
        rgb_std = a.std(axis=(1, 2))                        # 3
        gray = a.mean(axis=3)                               # n,224,224
        q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T  # 3
        gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
        gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
        hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
        hist = hist / hist.sum(1, keepdims=True)
        f = np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1)
        feats.append(pd.DataFrame(f, index=g.index))
    return pd.concat(feats).sort_index().to_numpy(np.float32)


def pixel_features(idx, size=16):
    """16x16 grey downsampled pixel baseline."""
    feats = []
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(TILE_DIR, g.tile_file.iloc[0]))
        rows = g.tile_row.to_numpy()
        a = arr[rows].astype(np.float32).mean(axis=3)       # n,224,224
        b = a[:, :size * (224 // size), :size * (224 // size)].reshape(len(rows), size, 224 // size,
                                                                       size, 224 // size).mean((2, 4))
        feats.append(pd.DataFrame(b.reshape(len(rows), -1), index=g.index))
    return pd.concat(feats).sort_index().to_numpy(np.float32)


# ------------------------------------------------------------------ evaluation
def oof_ridge(X, y, groups):
    preds = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), y[tr])
        preds[te] = m.predict(sc.transform(X[te]))
    return preds


def per_group_spearman(y, pred, groups):
    out = {}
    for g in np.unique(groups):
        m = groups == g
        if len(np.unique(y[m])) > 1:
            out[g] = spearmanr(y[m], pred[m]).statistic
    return out


def within_slide_auc(y, pred, slides):
    aucs = []
    for s in np.unique(slides):
        m = slides == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return float(np.median(aucs)) if aucs else np.nan


def summarise(tag, y, pred, groups, slides, note=""):
    pg = per_group_spearman(y, pred, groups)
    vals = np.array(list(pg.values()))
    sm_y = pd.Series(y).groupby(slides).mean()
    sm_p = pd.Series(pred).groupby(slides).mean()
    r_bs = spearmanr(sm_y, sm_p).statistic
    return dict(feature=tag, spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_donor_median=round(float(np.median(vals)), 4),
                spearman_per_donor_q25=round(float(np.percentile(vals, 25)), 4),
                spearman_per_donor_q75=round(float(np.percentile(vals, 75)), 4),
                spearman_between_slide=round(float(r_bs), 4),
                auc_topquartile_median=round(within_slide_auc(y, pred, slides), 4),
                note=note), pg


def main():
    t0 = time.time()
    os.makedirs(FEAT_DIR, exist_ok=True)

    idx = pd.read_csv(INDEX)
    sc = pd.read_csv(SCORES)[["gsm", "barcode", "title"]]
    idx = idx.merge(sc, on=["gsm", "barcode"], how="left")

    # donor: "28-12265/Cortex" and "28-12265/Medulla" are the SAME kidney -> one donor
    idx["donor"] = idx["title"].astype(str).str.split("/").str[0].str.strip()
    n_don = idx.donor.nunique()
    print(f"[in] {len(idx)} spots, {idx.gsm.nunique()} slides, {n_don} donors", flush=True)
    assert n_don == 22, f"expected 22 donors, got {n_don}"

    y = idx["score_full_resid"].to_numpy(float)
    groups = idx["donor"].to_numpy()
    slides = idx["gsm"].to_numpy()

    feats = {}
    feats["resnet18"] = resnet18_features(idx)
    feats["colour"] = colour_features(idx)
    feats["pixels16"] = pixel_features(idx)
    print(f"[feat shapes] " + ", ".join(f"{k}={v.shape}" for k, v in feats.items()), flush=True)

    rows, per = [], []
    for tag, X in feats.items():
        pred = oof_ridge(X, y, groups)
        s, pg = summarise(tag, y, pred, groups, slides)
        s["n_features"] = X.shape[1]
        rows.append(s)
        for g, v in pg.items():
            per.append(dict(feature=tag, donor=g, spearman=round(float(v), 4)))
        print(f"[{tag:10s}] pooled rho={s['spearman_pooled']:+.3f}  per-donor median={s['spearman_per_donor_median']:+.3f} "
              f"between-slide={s['spearman_between_slide']:+.3f}  AUC(q75)={s['auc_topquartile_median']:.3f}", flush=True)
        if tag == "resnet18":
            pred_res = pred

    # shuffled-target control on resnet18 (global shuffle, 3 repeats)
    rng = np.random.default_rng(SEED)
    for k in range(3):
        ys = rng.permutation(y)
        pred = oof_ridge(feats["resnet18"], ys, groups)
        s, _ = summarise(f"resnet18_shuffled{k}", ys, pred, groups, slides, note="label-shuffle control")
        s["n_features"] = feats["resnet18"].shape[1]
        rows.append(s)
        print(f"[shuffle{k}] pooled rho={s['spearman_pooled']:+.3f}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT_T}/56c_baseline_summary.csv", index=False)
    pd.DataFrame(per).to_csv(f"{OUT_T}/56c_baseline_perfold.csv", index=False)

    # ---------------- figure (prefix 56c_)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    names = ["resnet18", "colour", "pixels16"]
    pv = [pd.DataFrame(per).query("feature == @n").spearman.to_numpy() for n in names]
    ax[0].boxplot(pv, tick_labels=names)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].axhline(0.35, color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("per-donor Spearman (out-of-donor)")
    ax[0].set_title("a  held-out ranking per donor")

    ax[1].scatter(pred_res, y, s=1, alpha=0.15, rasterized=True)
    ax[1].set_xlabel("predicted (ResNet-18 ridge, OOF)")
    ax[1].set_ylabel("observed programme score")
    ax[1].set_title("b  out-of-fold predictions")

    ax[2].bar(range(len(summary)), summary.spearman_per_donor_median, color="#4c72b0")
    ax[2].set_xticks(range(len(summary)))
    ax[2].set_xticklabels(summary.feature, rotation=60, ha="right", fontsize=6)
    ax[2].axhline(0.35, color="r", ls="--", lw=0.8)
    ax[2].set_ylabel("median per-donor Spearman")
    ax[2].set_title("c  feature sets and controls")

    fig.tight_layout()
    fig.savefig(f"{OUT_P}/56c_baseline.pdf")
    fig.savefig(f"{OUT_P}/56c_baseline.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    # ---------------- gate
    best = summary.loc[summary.feature == "resnet18", "spearman_per_donor_median"].iloc[0]
    ctrl = summary.loc[summary.feature == "colour", "spearman_per_donor_median"].iloc[0]
    print(f"\n[gate] resnet18 median={best:+.3f} vs colour={ctrl:+.3f}  (threshold 0.35)")
    print("[gate] " + ("GO" if best >= 0.35 and best > ctrl + 0.05 else "NO-GO"))
    print(f"[done] {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
