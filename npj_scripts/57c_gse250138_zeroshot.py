#!/usr/bin/env python3
"""
57c_gse250138_zeroshot.py — EXTERNAL VALIDATION: does the KPMP-trained
histology -> programme model transfer to an independent human ANCA-GN cohort (GSE250138)?

Design (identical to 56c-f):
  * features : Phikon ViT-B/16 CLS embeddings of the FOV-matched GSE250138 tiles (57b)
               + the 27-d colour descriptor as the baseline reference
  * training : the SAME KPMP model — ridge (RidgeCV) + StandardScaler fitted on all 25,851 KPMP
               spots (phikon_raw -> score_full_resid). NO refit on GSE250138 (zero-shot).
  * metrics  : per-sample Spearman, per-DONOR median (6 ANCA + 1 control donor),
               pooled Spearman, AUC for top-quartile spots, between-sample correlation
  * within-cohort reference: leave-one-donor-out ridge inside GSE250138 (the cohort's own ceiling)
  * control  : within-sample label shuffle

Outputs (prefix 57c_):
  Tables/57c_gse250138_zeroshot_summary.csv
  Tables/57c_gse250138_zeroshot_persample.csv
  Plots/57c_gse250138_zeroshot.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python. Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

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
G_DIR = f"{OBJ}/GSE250138"   # tiles/feats live here (moved out of 0_Dataset)
G_TILE = f"{G_DIR}/tiles"
G_FEAT = f"{G_DIR}/feats"
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
G_INDEX = f"{OUT_T}/57b_gse250138_tile_index.csv"

ALPHAS = np.logspace(-1, 4, 11)
BATCH = 64
MODEL_ID = "owkin/phikon"


def phikon_embed(idx, tile_dir, cache):
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 768), np.float32)
    t0 = time.time()
    for acc, g in idx.groupby("accession"):
        arr = np.load(os.path.join(tile_dir, f"tiles224_{acc}.npy"))
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon] {acc} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def colour_desc(a):
    rgb_mean = a.mean(axis=(1, 2))
    rgb_std = a.std(axis=(1, 2))
    gray = a.mean(axis=3)
    q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
    hist = hist / hist.sum(1, keepdims=True)
    return np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1).astype(np.float32)


def colour_for(idx, tile_dir, cache):
    if os.path.exists(cache):
        return np.load(cache)
    out = np.zeros((len(idx), 27), np.float32)
    for acc, g in idx.groupby("accession"):
        arr = np.load(os.path.join(tile_dir, f"tiles224_{acc}.npy"), mmap_mode="r")
        out[g.index.to_numpy()] = colour_desc(arr[g.tile_row.to_numpy()].astype(np.float32))
    np.save(cache, out)
    return out


def metrics(pred, y, sample, donor):
    per_s = []
    for s in np.unique(sample):
        m = sample == s
        if len(np.unique(y[m])) > 1:
            per_s.append(spearmanr(y[m], pred[m]).statistic)
    per_d = []
    for d in np.unique(donor):
        m = donor == d
        per_d.append(spearmanr(y[m], pred[m]).statistic)
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                spearman_per_donor_median=round(float(np.median(per_d)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4)), per_s, per_d


def main():
    t0 = time.time()
    os.makedirs(G_FEAT, exist_ok=True)

    g = pd.read_csv(G_INDEX)
    g["donor"] = g["sample"].str.split("_").str[0]
    g["condition"] = np.where(g.donor == "CTRL1", "Control", "ANCA-GN")
    print(f"[GSE250138] {len(g)} spots, {g.accession.nunique()} samples, {g.donor.nunique()} donors", flush=True)

    k = pd.read_csv(K_INDEX)
    yk = k.score_full_resid.to_numpy(float)
    Ek = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    Ck = np.load(os.path.join(K_FEAT, "colour_raw.npy")).astype(np.float32)

    Eg = phikon_embed(g, G_TILE, os.path.join(G_FEAT, "phikon_raw.npy")).astype(np.float32)
    Cg = colour_for(g, G_TILE, os.path.join(G_FEAT, "colour_raw.npy"))

    yg = g.score_full_resid.to_numpy(float)
    sample = g.accession.to_numpy()
    donor = g.donor.to_numpy()

    rows, ps_rows = [], []

    # ---- zero-shot (KPMP-trained model -> GSE250138)
    for tag, Ek_, Eg_ in [("phikon_zeroshot", Ek, Eg), ("colour_zeroshot", Ck, Cg)]:
        sc = StandardScaler().fit(Ek_)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek_), yk)
        pred = m.predict(sc.transform(Eg_))
        met, per_s, per_d = metrics(pred, yg, sample, donor)
        met["model"] = tag
        rows.append(met)
        for i, s in enumerate(np.unique(sample)):
            ps_rows.append(dict(model=tag, sample=s, spearman=round(float(per_s[i]), 4)))
        print(f"[{tag:18s}] pooled={met['spearman_pooled']:+.3f} per-sample={met['spearman_per_sample_median']:+.3f} "
              f"per-donor={met['spearman_per_donor_median']:+.3f} AUC={met['auc_topquartile_median']:.3f} "
              f"between={met['between_sample']:+.3f}", flush=True)

    # ---- within-cohort ceiling: leave-one-donor-out on GSE250138 itself
    p = np.empty(len(yg))
    for d in np.unique(donor):
        tr, te = donor != d, donor == d
        s = StandardScaler().fit(Eg[tr])
        mm = RidgeCV(alphas=ALPHAS).fit(s.transform(Eg[tr]), yg[tr])
        p[te] = mm.predict(s.transform(Eg[te]))
    met, per_s, per_d = metrics(p, yg, sample, donor)
    met["model"] = "phikon_within_cohort_LODO"
    rows.append(met)
    for i, s in enumerate(np.unique(sample)):
        ps_rows.append(dict(model="phikon_within_cohort_LODO", sample=s, spearman=round(float(per_s[i]), 4)))
    print(f"[{'within LODO':18s}] pooled={met['spearman_pooled']:+.3f} per-sample={met['spearman_per_sample_median']:+.3f} "
          f"per-donor={met['spearman_per_donor_median']:+.3f} AUC={met['auc_topquartile_median']:.3f}", flush=True)

    # ---- control: within-sample label shuffle (zero-shot model on shuffled labels)
    rng = np.random.default_rng(SEED)
    ysh = yg.copy()
    for s in np.unique(sample):
        m = sample == s
        ysh[m] = rng.permutation(ysh[m])
    sc = StandardScaler().fit(Ek)
    mm = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek), yk)
    pred = mm.predict(sc.transform(Eg))
    met, _, _ = metrics(pred, ysh, sample, donor)
    met["model"] = "phikon_zeroshot_shuffled"
    rows.append(met)
    print(f"[{'shuffled ctrl':18s}] pooled={met['spearman_pooled']:+.3f}", flush=True)

    summ = pd.DataFrame(rows)[["model", "spearman_pooled", "spearman_per_sample_median",
                               "spearman_per_donor_median", "auc_topquartile_median", "between_sample"]]
    summ.to_csv(f"{OUT_T}/57c_gse250138_zeroshot_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/57c_gse250138_zeroshot_persample.csv", index=False)

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ps = pd.DataFrame(ps_rows)
    names = list(summ.model)
    ax[0].boxplot([ps.query("model == @n").spearman.to_numpy() for n in names], tick_labels=names)
    ax[0].tick_params(axis="x", rotation=30, labelsize=7)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("per-sample Spearman")
    ax[0].set_title("a  zero-shot transfer to GSE250138")
    sc = StandardScaler().fit(Ek)
    mm = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek), yk)
    pred = mm.predict(sc.transform(Eg))
    ax[1].scatter(pred, yg, s=1, alpha=0.15, rasterized=True)
    ax[1].set_xlabel("predicted (KPMP-trained Phikon ridge)")
    ax[1].set_ylabel("observed programme score (GSE250138)")
    ax[1].set_title("b  zero-shot predictions")
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/57c_gse250138_zeroshot.pdf")
    fig.savefig(f"{OUT_P}/57c_gse250138_zeroshot.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
