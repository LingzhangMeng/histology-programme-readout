#!/usr/bin/env python3
"""
56g_colour_redundancy.py — WHY did ImageNet ResNet-18 fail where Phikon succeeded?

Hypothesis: a generic ImageNet encoder produces an embedding that is largely a colour/texture
statistic (redundant with the 27-number colour descriptor), whereas a histology self-supervised
encoder (Phikon, iBOT on 40M H&E tiles) carries morphological information beyond colour.

Test (descriptive, then predictive):
  * for each embedding E (resnet18, phikon; raw and Reinhard) and its matching colour descriptor C:
      - R2 = fraction of E variance linearly explained by C (multi-output OLS)
      - residual R = E - C*B : the part of the embedding that is NOT colour
      - LOSO ridge (22 donors): per-donor Spearman with E and with R
    reading: a generic encoder -> C explains most of E and R predicts nothing
             a pathology encoder -> R still predicts the score

Outputs (prefix 56g_):
  Tables/56g_colour_redundancy.csv
  Plots/56g_colour_redundancy.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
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
NORM_DIR = f"{OBJ}/GSE183456/tiles_reinhard"
FEAT_DIR = f"{OBJ}/GSE183456/feats"
INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"

ALPHAS = np.logspace(-1, 4, 11)
CHUNK = 256


def colour_desc(a):
    """27-d colour/texture descriptor of a (n,224,224,3) float32 array (0..255)."""
    rgb_mean = a.mean(axis=(1, 2))
    rgb_std = a.std(axis=(1, 2))
    gray = a.mean(axis=3)
    q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
    hist = hist / hist.sum(1, keepdims=True)
    return np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1).astype(np.float32)


def colour_for(idx, norm=False):
    cache = f"{FEAT_DIR}/colour_{'reinhard' if norm else 'raw'}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    base = NORM_DIR if norm else TILE_DIR
    pref = "tiles224r" if norm else "tiles224"
    out = np.zeros((len(idx), 27), np.float32)
    t0 = time.time()
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(base, f"{pref}_{gsm}.npy"), mmap_mode="r")
        rows = g.tile_row.to_numpy()
        buf = np.zeros((len(rows), 27), np.float32)
        for i in range(0, len(rows), CHUNK):
            buf[i:i + CHUNK] = colour_desc(arr[rows[i:i + CHUNK]].astype(np.float32))
        out[g.index.to_numpy()] = buf
        print(f"[colour{'_norm' if norm else ''}] {gsm} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def oof_ridge(X, y, groups):
    preds = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), y[tr])
        preds[te] = m.predict(sc.transform(X[te]))
    return preds


def per_donor_median(y, pred, groups):
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if len(np.unique(y[m])) > 1:
            vals.append(spearmanr(y[m], pred[m]).statistic)
    return float(np.median(vals))


def main():
    t0 = time.time()
    idx = pd.read_csv(INDEX)
    sc = pd.read_csv(SCORES)[["gsm", "barcode", "title"]]
    idx = idx.merge(sc, on=["gsm", "barcode"], how="left")
    idx["donor"] = idx["title"].astype(str).str.split("/").str[0].str.strip()
    y = idx["score_full_resid"].to_numpy(float)
    groups = idx["donor"].to_numpy()

    C_raw = colour_for(idx, norm=False)
    C_norm = colour_for(idx, norm=True)

    EMB = {
        "resnet18_raw": ("feats/resnet18_avgpool.npy", "raw"),
        "resnet18_reinhard": ("feats/resnet18_avgpool_reinhard.npy", "norm"),
        "phikon_raw": ("feats/phikon_raw.npy", "raw"),
        "phikon_reinhard": ("feats/phikon_reinhard.npy", "norm"),
    }

    rows = []
    for tag, (path, space) in EMB.items():
        E = np.load(os.path.join(OBJ, "GSE183456", path)).astype(np.float32)
        C = C_raw if space == "raw" else C_norm

        # descriptive: how much of E is linearly explained by the colour descriptor
        Cs = StandardScaler().fit_transform(C)
        Es = E - E.mean(0)
        B, *_ = np.linalg.lstsq(Cs, Es, rcond=None)
        R = Es - Cs @ B
        r2 = 1.0 - R.var(0).sum() / Es.var(0).sum()

        rho_E = per_donor_median(y, oof_ridge(E, y, groups), groups)
        rho_R = per_donor_median(y, oof_ridge(R, y, groups), groups)
        rho_C = per_donor_median(y, oof_ridge(C, y, groups), groups)
        rho_CplusE = per_donor_median(y, oof_ridge(np.concatenate([C, E], 1), y, groups), groups)

        rows.append(dict(embedding=tag, n_dim=E.shape[1], colour_R2=round(float(r2), 4),
                         rho_colour=round(rho_C, 4), rho_embedding=round(rho_E, 4),
                         rho_embedding_minus_colour=round(rho_R, 4),
                         rho_colour_plus_embedding=round(rho_CplusE, 4)))
        print(f"[{tag:18s}] colour R2 of embedding = {r2:.3f} | rho colour {rho_C:+.3f}  "
              f"emb {rho_E:+.3f}  emb|colour {rho_R:+.3f}  col+emb {rho_CplusE:+.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/56g_colour_redundancy.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(df))
    ax[0].bar(x - 0.2, df.colour_R2, width=0.4, label="colour R² of embedding")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(df.embedding, rotation=30, ha="right", fontsize=7)
    ax[0].set_ylabel("R²")
    ax[0].set_title("a  how much of the embedding is colour")
    ax[1].bar(x - 0.27, df.rho_embedding, width=0.27, label="embedding")
    ax[1].bar(x, df.rho_embedding_minus_colour, width=0.27, label="embedding − colour")
    ax[1].bar(x + 0.27, df.rho_colour, width=0.27, label="colour only")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(df.embedding, rotation=30, ha="right", fontsize=7)
    ax[1].set_ylabel("median per-donor Spearman")
    ax[1].legend(fontsize=6)
    ax[1].set_title("b  what survives after removing colour")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/56g_colour_redundancy.pdf")
    fig.savefig(f"{OUT_P}/56g_colour_redundancy.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
