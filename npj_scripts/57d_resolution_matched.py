#!/usr/bin/env python3
"""
57d_resolution_matched.py — is the zero-shot drop (per-sample rho 0.59 -> 0.20) caused by
the RESOLUTION MISMATCH?

KPMP training tiles : 224 px at 0.641 um/px (full-res)   = 143.6 um field.
GSE250138 test tiles: 224 px upsampled from a 40 px crop of the hires image (3.57 um/px),
                      i.e. an effective resolution of 3.57 um/px (5.6x coarser).

Match KPMP to the GSE250138 resolution: downsample each KPMP tile 224 -> 40 px and
upsample back to 224 (bicubic) — the same optical pipeline as the GSE250138 tiles.
Then recompute Phikon embeddings and re-run three comparisons:

  1. LOSO inside blurred KPMP                 -> what does the resolution cost alone do?
  2. sharp-KPMP ridge -> blurred KPMP         -> resolution-only transfer (no cohort change)
  3. blurred-KPMP ridge -> GSE250138          -> zero-shot with the resolution matched
     (reference: sharp-KPMP -> GSE250138 = 0.200 per-sample, 57c)

Outputs (prefix 57d_):
  Tables/57d_resolution_matched_summary.csv
  Plots/57d_resolution_matched.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python. Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from PIL import Image

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModel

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
K_TILE = f"{OBJ}/GSE183456/tiles"
K_FEAT = f"{OBJ}/GSE183456/feats"
G_FEAT = f"{OBJ}/GSE250138/feats"
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
K_SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"
G_INDEX = f"{OUT_T}/57b_gse250138_tile_index.csv"

ALPHAS = np.logspace(-1, 4, 11)
BATCH = 64
MODEL_ID = "owkin/phikon"
SMALL = 40                      # 224 * 0.641/3.57 = 40.2 -> the GSE250138 crop size


def blur_slide(arr):
    """224 px tiles -> down 40 -> up 224 (the GSE250138 optical pipeline)."""
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        im = Image.fromarray(arr[i])
        out[i] = np.asarray(im.resize((SMALL, SMALL), Image.BICUBIC).resize((224, 224), Image.BICUBIC))
    return out


def phikon_blur(idx, cache):
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 768), np.float32)
    t0 = time.time()
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(K_TILE, f"tiles224_{gsm}.npy"))
        arr = blur_slide(arr)
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[blur-phikon] {gsm} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


def per_group_median(y, pred, grp):
    v = []
    for g in np.unique(grp):
        m = grp == g
        if len(np.unique(y[m])) > 1:
            v.append(spearmanr(y[m], pred[m]).statistic)
    return round(float(np.median(v)), 4), np.round(v, 3)


def main():
    t0 = time.time()
    k = pd.read_csv(K_INDEX)
    sc = pd.read_csv(K_SCORES)[["gsm", "barcode", "title"]]
    k = k.merge(sc, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    yk = k.score_full_resid.to_numpy(float)
    dk = k.donor.to_numpy()

    g = pd.read_csv(G_INDEX)
    g["donor"] = g["sample"].str.split("_").str[0]
    yg = g.score_full_resid.to_numpy(float)
    dg = g.donor.to_numpy()
    sample = g.accession.to_numpy()

    E_sharp = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    E_blur = phikon_blur(k, os.path.join(K_FEAT, "phikon_blur40.npy")).astype(np.float32)
    E_g = np.load(os.path.join(G_FEAT, "phikon_raw.npy")).astype(np.float32)
    print(f"[feat] sharp {E_sharp.shape} blur {E_blur.shape} gse250138 {E_g.shape} "
          f"({time.time() - t0:.0f}s)", flush=True)

    rows = []

    # 1. LOSO inside blurred KPMP
    p = np.empty(len(yk))
    for d in np.unique(dk):
        tr, te = dk != d, dk == d
        p[te] = fit_predict(E_blur[tr], yk[tr], E_blur[te])
    med, _ = per_group_median(yk, p, dk)
    rows.append(dict(setting="blur KPMP, LOSO (within)", per_donor_rho=med,
                     note="resolution cost alone (ref sharp LOSO 0.499)"))
    print(f"[1] blur KPMP LOSO per-donor {med:+.3f}", flush=True)

    # 2. sharp KPMP ridge -> blurred KPMP (resolution-only transfer)
    pred = fit_predict(E_sharp, yk, E_blur)
    med2, _ = per_group_median(yk, pred, dk)
    rows.append(dict(setting="sharp KPMP -> blur KPMP", per_donor_rho=med2,
                     note="resolution-only transfer, no cohort change"))
    print(f"[2] sharp->blur per-donor {med2:+.3f}", flush=True)

    # 3. blurred KPMP ridge -> GSE250138 (resolution-matched zero-shot)
    predg = fit_predict(E_blur, yk, E_g)
    med3, _ = per_group_median(yg, predg, dg)
    per_s = [spearmanr(yg[sample == s], predg[sample == s]).statistic
             for s in np.unique(sample)]
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(yg[m], 0.75)
        if (yg[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(yg[m] > thr, predg[m]))
    rows.append(dict(setting="blur KPMP -> GSE250138 (zero-shot)",
                     per_donor_rho=med3,
                     note=f"per-sample median {np.median(per_s):+.3f}; AUC {np.median(aucs):.3f}; "
                          f"pooled {spearmanr(yg, predg).statistic:+.3f} "
                          f"(ref sharp->GSE250138 0.199 / 0.200)"))
    print(f"[3] blur->GSE250138 per-donor {med3:+.3f}, per-sample {np.median(per_s):+.3f}, "
          f"AUC {np.median(aucs):.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_T}/57d_resolution_matched_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(out)), out.per_donor_rho, color="#4c72b0")
    ax.set_xticks(range(len(out)))
    ax.set_xticklabels(["blur KPMP\nLOSO", "sharp->blur\nKPMP", "blur KPMP\n->GSE250138"], fontsize=7)
    ax.axhline(0.499, color="0.4", ls=":", lw=0.8)
    ax.axhline(0.199, color="r", ls="--", lw=0.8)
    ax.set_ylabel("median per-donor Spearman")
    ax.set_title("resolution-matched transfer (dotted: sharp LOSO 0.499; dashed: sharp zero-shot 0.199)")
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/57d_resolution_matched.pdf")
    fig.savefig(f"{OUT_P}/57d_resolution_matched.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + out.to_string(index=False), flush=True)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
