#!/usr/bin/env python3
"""
56f_phikon_probe.py — pathology foundation-model probe (the last Phase-1 question).

Question: does a histology-specific encoder (Phikon, ViT-B/16 iBOT, 40M H&E tiles,
owkin/phikon on HF) see morphology that a 27-number colour descriptor cannot?

Design (identical protocol to 56c/56d/56e):
  * tiles  : the 25,851 224px spot tiles (56b), RAW and REINHARD-normalised (56e)
  * encoder: Phikon ViT-B/16 (frozen), CLS embedding (768-d)
  * model  : ridge (RidgeCV), LEAVE-ONE-DONOR-OUT (22 donors), features z-scored in fold
  * baselines for comparison: colour_raw 0.387 (56c), colour_reinhard 0.301 (56d)
  * GATE   : phikon_reinhard per-donor median clearly > colour_reinhard 0.301
             AND paired Wilcoxon p < 0.05

Outputs (prefix 56f_):
  Tables/56f_phikon_summary.csv
  Tables/56f_phikon_perfold.csv
  Plots/56f_phikon_probe.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch + transformers, ROCm). Seeds = 0.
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
from scipy.stats import spearmanr, wilcoxon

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
BATCH = 64
MODEL_ID = "owkin/phikon"


def phikon_embed(idx, tile_suffix, cache):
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
        arr = np.load(os.path.join(TILE_DIR if tile_suffix == "" else NORM_DIR,
                                   f"tiles224{tile_suffix}_{gsm}.npy"))
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon{tile_suffix}] {gsm} {time.time() - t0:.0f}s", flush=True)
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
                auc_topquartile_median=round(float(np.median(aucs)), 4)), vals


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

    F = {"phikon_raw": phikon_embed(idx, "", f"{FEAT_DIR}/phikon_raw.npy"),
         "phikon_reinhard": phikon_embed(idx, "r", f"{FEAT_DIR}/phikon_reinhard.npy")}
    print(f"[feat] {', '.join(f'{k}={v.shape}' for k, v in F.items())}  {time.time() - t0:.0f}s", flush=True)

    rows, per = [], []
    for tag, X in F.items():
        p = oof_ridge(X, y, groups)
        s, vals = summarise(tag, y, p, groups, slides)
        s["n_features"] = X.shape[1]
        rows.append(s)
        for g in np.unique(groups):
            m = groups == g
            per.append(dict(feature=tag, donor=g,
                            spearman=round(float(spearmanr(y[m], p[m]).statistic), 4)))
        print(f"[{tag:16s}] pooled={s['spearman_pooled']:+.3f} perchdon={s['spearman_per_donor_median']:+.3f} "
              f"between={s['spearman_between_slide']:+.3f} AUC={s['auc_topquartile_median']:.3f}", flush=True)

    summary = pd.DataFrame(rows)
    perfold = pd.DataFrame(per)
    summary.to_csv(f"{OUT_T}/56f_phikon_summary.csv", index=False)
    perfold.to_csv(f"{OUT_T}/56f_phikon_perfold.csv", index=False)

    piv = perfold.pivot(index="donor", columns="feature", values="spearman")
    col_sn = pd.read_csv(f"{OUT_T}/56d_colour_diagnosis_perfold.csv")
    col_sn = col_sn[col_sn.feature == "colour_slidenorm"].set_index("donor").spearman
    d = (piv["phikon_reinhard"] - col_sn.reindex(piv.index)).to_numpy()
    print(f"\n[paired vs colour_reinhard] median delta {np.median(d):+.3f}, "
          f"better in {int((d > 0).sum())}/{len(d)} donors, Wilcoxon p={wilcoxon(d).pvalue:.3g}", flush=True)

    col_raw = pd.read_csv(f"{OUT_T}/56c_baseline_perfold.csv")
    col_raw = col_raw[col_raw.feature == "colour"].set_index("donor").spearman
    d2 = (piv["phikon_raw"] - col_raw.reindex(piv.index)).to_numpy()
    print(f"[paired vs colour_raw]      median delta {np.median(d2):+.3f}, "
          f"better in {int((d2 > 0).sum())}/{len(d2)} donors, Wilcoxon p={wilcoxon(d2).pvalue:.3g}", flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(summary.feature)
    ax[0].boxplot([perfold.query("feature == @n").spearman.to_numpy() for n in names], tick_labels=names)
    ax[0].axhline(0.3013, color="r", ls="--", lw=0.8)
    ax[0].axhline(0.3869, color="0.4", ls=":", lw=0.8)
    ax[0].set_ylabel("per-donor Spearman (out-of-donor)")
    ax[0].set_title("a  Phikon vs colour baselines (dashed: 0.301; dotted: 0.387)")
    ax[1].scatter(col_sn.reindex(piv.index), piv["phikon_reinhard"], s=28)
    ax[1].plot([0, 0.8], [0, 0.8], color="0.6", lw=0.7, ls="--")
    ax[1].set_xlabel("colour_reinhard (per donor)")
    ax[1].set_ylabel("phikon_reinhard (per donor)")
    ax[1].set_title("b  per-donor paired comparison")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/56f_phikon_probe.pdf")
    fig.savefig(f"{OUT_P}/56f_phikon_probe.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
