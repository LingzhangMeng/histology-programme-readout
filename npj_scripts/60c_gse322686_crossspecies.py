#!/usr/bin/env python3
"""
60c_gse322686_crossspecies.py — CROSS-SPECIES test: does the KPMP-trained
histology -> programme model read the programme from MOUSE lupus-nephritis kidney?

Design (identical to 57c, the human external-validation script):
  * features : Phikon ViT-B/16 CLS embeddings of the FOV-matched GSE322686 tiles (60b)
               + the 27-d colour descriptor as the baseline reference
  * training : the SAME KPMP model — ridge (RidgeCV) + StandardScaler fitted on all 25,851 KPMP
               spots (phikon_raw -> score_full_resid), NO refit on the mouse data (zero-shot,
               and cross-species and cross-platform)
  * metrics  : per-SECTION Spearman (4 sections = the unit; the deposit does not document whether
               they are the same animal, so section is treated as the donor), pooled Spearman,
               AUC for top-quartile spots, between-section correlation
  * within-cohort ceiling: leave-one-SECTION-out ridge inside GSE322686
  * control  : within-section label shuffle (zero-shot model scored against shuffled labels)

Outputs (prefix 60c_):
  Tables/60c_gse322686_crossspecies_summary.csv
  Tables/60c_gse322686_crossspecies_persample.csv
  Plots/60c_gse322686_crossspecies.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch ROCm + transformers). Seeds = 0.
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
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
K_FEAT = f"{OBJ}/GSE183456/feats"
M_TILE = f"{OBJ}/GSE322686/tiles"
M_FEAT = f"{OBJ}/GSE322686/feats"
M_INDEX = f"{OUT_T}/60b_gse322686_tile_index.csv"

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
    for (gsm, sample), g in idx.groupby(["gsm", "sample"]):
        arr = np.load(os.path.join(tile_dir, f"tiles224_{gsm}_{sample}-well.npy"))
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon:{sample}] {time.time() - t0:.0f}s", flush=True)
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
    for (gsm, sample), g in idx.groupby(["gsm", "sample"]):
        arr = np.load(os.path.join(tile_dir, f"tiles224_{gsm}_{sample}-well.npy"), mmap_mode="r")
        out[g.index.to_numpy()] = colour_desc(arr[g.tile_row.to_numpy()].astype(np.float32))
    np.save(cache, out)
    return out


def metrics(pred, y, sample):
    per_s = []
    for s in np.unique(sample):
        m = sample == s
        if len(np.unique(y[m])) > 1:
            per_s.append(spearmanr(y[m], pred[m]).statistic)
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_section_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_section=round(float(spearmanr(sm_y, sm_p).statistic), 4)), per_s


def main():
    t0 = time.time()
    os.makedirs(M_FEAT, exist_ok=True)

    m = pd.read_csv(M_INDEX)
    print(f"[GSE322686] {len(m)} spots, {m['sample'].nunique()} sections", flush=True)

    k = pd.read_csv(K_INDEX)
    yk = k.score_full_resid.to_numpy(float)
    Ek = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    Ck = np.load(os.path.join(K_FEAT, "colour_raw.npy")).astype(np.float32)

    Em = phikon_embed(m, M_TILE, os.path.join(M_FEAT, "phikon_raw.npy")).astype(np.float32)
    Cm = colour_for(m, M_TILE, os.path.join(M_FEAT, "colour_raw.npy"))

    ym = m.score_full_resid.to_numpy(float)
    sample = m["sample"].to_numpy()

    rows, ps_rows = [], []

    # ---- zero-shot / cross-species: the KPMP-trained model applied to mouse tissue
    for tag, Ek_, Em_ in [("phikon_mouse_zeroshot", Ek, Em),
                          ("colour_mouse_zeroshot", Ck, Cm)]:
        sc = StandardScaler().fit(Ek_)
        mod = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek_), yk)
        pred = mod.predict(sc.transform(Em_))
        met, per_s = metrics(pred, ym, sample)
        met["model"] = tag
        met["setting"] = "cross-species zero-shot (KPMP-trained, no mouse labels)"
        rows.append(met)
        for i, s in enumerate(np.unique(sample)):
            ps_rows.append(dict(model=tag, sample=s, spearman=round(float(per_s[i]), 4)))
        print(f"[{tag:24s}] pooled={met['spearman_pooled']:+.3f} per-section={met['spearman_per_section_median']:+.3f} "
              f"AUC={met['auc_topquartile_median']:.3f} between={met['between_section']:+.3f}", flush=True)

    # ---- within-mouse ceiling: leave-one-SECTION-out on GSE322686 itself
    for tag, X in [("phikon_mouse_LOSO", Em), ("colour_mouse_LOSO", Cm)]:
        p = np.empty(len(ym))
        for s in np.unique(sample):
            tr, te = sample != s, sample == s
            sc = StandardScaler().fit(X[tr])
            mm = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), ym[tr])
            p[te] = mm.predict(sc.transform(X[te]))
        met, per_s = metrics(p, ym, sample)
        met["model"] = tag
        met["setting"] = "within-mouse leave-one-section-out (ceiling)"
        rows.append(met)
        for i, s in enumerate(np.unique(sample)):
            ps_rows.append(dict(model=tag, sample=s, spearman=round(float(per_s[i]), 4)))
        print(f"[{tag:24s}] pooled={met['spearman_pooled']:+.3f} per-section={met['spearman_per_section_median']:+.3f} "
              f"AUC={met['auc_topquartile_median']:.3f}", flush=True)

    # ---- control: within-section label shuffle, scored with the same zero-shot predictions
    rng = np.random.default_rng(SEED)
    ysh = ym.copy()
    for s in np.unique(sample):
        msk = sample == s
        ysh[msk] = rng.permutation(ysh[msk])
    sc = StandardScaler().fit(Ek)
    mod = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek), yk)
    pred = mod.predict(sc.transform(Em))
    met, _ = metrics(pred, ysh, sample)
    met["model"] = "phikon_mouse_zeroshot_shuffled"
    met["setting"] = "control: within-section label shuffle"
    rows.append(met)
    print(f"[{'shuffled ctrl':24s}] pooled={met['spearman_pooled']:+.3f}", flush=True)

    cols = ["model", "setting", "spearman_pooled", "spearman_per_section_median",
            "auc_topquartile_median", "between_section"]
    summ = pd.DataFrame(rows)[cols]
    summ.to_csv(f"{OUT_T}/60c_gse322686_crossspecies_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/60c_gse322686_crossspecies_persample.csv", index=False)

    # ---- figure (colours from the personal palette library)
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    ps = pd.DataFrame(ps_rows)
    names = list(summ.model)
    cols_c = {"phikon_mouse_zeroshot": CP["jama"][1], "colour_mouse_zeroshot": CP["mixed_01"][1],
              "phikon_mouse_LOSO": CP["jama"][3], "colour_mouse_LOSO": CP["mixed_03"][0],
              "phikon_mouse_zeroshot_shuffled": CP["mixed_02"][0]}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    bp = ax[0].boxplot([ps.query("model == @n").spearman.to_numpy() for n in names],
                       tick_labels=[n.replace("_mouse_", "\n") for n in names],
                       patch_artist=True, widths=0.6,
                       medianprops=dict(color="0.15", lw=1.1))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(cols_c[n])
        patch.set_alpha(0.55)
        patch.set_edgecolor(cols_c[n])
    ax[0].axhline(0, color="0.5", lw=0.7)
    ax[0].tick_params(axis="x", labelsize=7)
    ax[0].set_ylabel("per-section Spearman")
    ax[0].set_title("a  mouse LN: zero-shot (KPMP-trained) vs within-mouse ceiling")
    ax[1].scatter(pred, ym, s=1, alpha=0.15, rasterized=True, c=CP["jama"][1])
    ax[1].set_xlabel("predicted (KPMP-trained Phikon ridge)")
    ax[1].set_ylabel("observed programme score (GSE322686 mouse)")
    ax[1].set_title("b  cross-species zero-shot predictions")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/60c_gse322686_crossspecies.pdf")
    fig.savefig(f"{OUT_P}/60c_gse322686_crossspecies.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
