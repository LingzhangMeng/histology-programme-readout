#!/usr/bin/env python3
"""
65a_phikon2_transfer.py — SECOND foundation model: does Phikon-v2 transfer across cohorts any
better than Phikon?

Rationale (literature): PRISM (arXiv 2610.36517) and the prostate-grading distribution-shift
benchmark (arXiv 2410.06723) show that *model choice is a first-order axis* for cross-site
robustness. Phikon (ViT-B/16, iBOT) is the only encoder used so far. Here the same 52,640 tiles
(KPMP 25,851 · GSE250138 22,715 · GSE304669 4,074) are embedded with **Phikon-v2**
(owkin/phikon-v2, DINOv2 ViT-L, hidden 1024, patch 16, ImageNet normalisation) and the identical
protocol is re-run: within-cohort LODO ceilings + the 3x3 zero-shot transfer matrix.

The model is open (gated=False) and reachable through HF_ENDPOINT=https://hf-mirror.com.

Outputs (prefix 65a_):
  Tables/65a_phikon2_transfer_summary.csv      ceilings + transfer, Phikon-v2 vs Phikon (quoted)
  Plots/65a_phikon2_transfer.{pdf,jpeg}
  feats:  <COHORT>/feats/phikon2_raw.npy        (n, 1024) float32
Env : /home/meng/envs/spatial/bin/python (torch ROCm + transformers). Seeds = 0.
Parallelism: GPU-batched embedding (BATCH = 48); the LODO folds run under joblib (N_JOBS = 8).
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

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModel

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
BATCH = 48
MODEL_ID = "owkin/phikon-v2"
N_JOBS = min(8, os.cpu_count() or 1)
COHORTS = ["KPMP", "GSE250138", "GSE304669"]

# Phikon (ViT-B/16) reference numbers, as published in the tables of this project
PHIKON_LODO = {"KPMP": 0.4994, "GSE250138": 0.5909, "GSE304669": 0.3983}
PHIKON_MATRIX = {("KPMP", "GSE250138"): 0.1998, ("KPMP", "GSE304669"): -0.0016,
                 ("GSE250138", "KPMP"): -0.0300, ("GSE250138", "GSE304669"): 0.0454,
                 ("GSE304669", "KPMP"): 0.0096, ("GSE304669", "GSE250138"): 0.1531}


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    out["KPMP"] = dict(meta=k, fdir=f"{OBJ}/GSE183456/feats", tiles=f"{OBJ}/GSE183456/tiles",
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy(), donor=k.donor.to_numpy(str))
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(meta=g, fdir=f"{OBJ}/GSE250138/feats", tiles=f"{OBJ}/GSE250138/tiles",
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy(),
                            donor=g["sample"].str.split("_").str[0].to_numpy(str))
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(meta=t, fdir=f"{OBJ}/GSE304669/feats", tiles=f"{OBJ}/GSE304669/tiles",
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy(),
                            donor=t.donor.astype(str).to_numpy())
    return out


def embed(idx, tiles_dir, cache):
    """Phikon-v2 CLS embedding of the RGB tiles (cached)."""
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 1024), np.float32)
    t0 = time.time()
    for tf, g in idx.groupby("tile_file"):
        arr = np.load(os.path.join(tiles_dir, tf), mmap_mode="r")
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = np.ascontiguousarray(arr[rows[s:s + BATCH]])
            x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon2] {tf} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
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
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4))


def main():
    from joblib import Parallel, delayed
    t0 = time.time()
    co = load()

    # ---- embeddings (all three human cohorts, raw RGB tiles)
    for c in COHORTS:
        co[c]["E"] = embed(co[c]["meta"].reset_index(drop=True), co[c]["tiles"],
                           f"{co[c]['fdir']}/phikon2_raw.npy")
        print(f"[feat] {c:10s} {co[c]['E'].shape}", flush=True)

    rows = []
    # ---- within-cohort LODO ceilings
    for c in COHORTS:
        folds = Parallel(n_jobs=N_JOBS)(delayed(_lodo_fold)(co[c]["E"], co[c]["y"],
                                                            co[c]["donor"], d)
                                        for d in np.unique(co[c]["donor"]))
        p = np.empty(len(co[c]["y"]))
        for te, pr in folds:
            p[te] = pr
        met = metrics(co[c]["y"], p, co[c]["sample"])
        rows.append(dict(train=c, test=c, kind="within_cohort_LODO", **met,
                         phikon_reference=PHIKON_LODO[c]))
        print(f"[LODO] {c:10s} per-sample {met['spearman_per_sample_median']:+.3f} "
              f"(Phikon {PHIKON_LODO[c]:+.3f})", flush=True)

    # ---- zero-shot transfer matrix
    for a in COHORTS:
        sc = StandardScaler().fit(co[a]["E"])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co[a]["E"]), co[a]["y"])
        for b in COHORTS:
            if a == b:
                continue
            pred = m.predict(sc.transform(co[b]["E"]))
            met = metrics(co[b]["y"], pred, co[b]["sample"])
            rows.append(dict(train=a, test=b, kind="zero_shot", **met,
                             phikon_reference=PHIKON_MATRIX[(a, b)]))
            print(f"[xfer] {a:10s} -> {b:10s} per-sample {met['spearman_per_sample_median']:+.3f} "
                  f"(Phikon {PHIKON_MATRIX[(a, b)]:+.3f})", flush=True)

    df = pd.DataFrame(rows)[["train", "test", "kind", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median",
                             "between_sample", "phikon_reference"]]
    df["delta_vs_phikon"] = (df.spearman_per_sample_median - df.phikon_reference).round(4)
    df.to_csv(f"{OUT_T}/65a_phikon2_transfer_summary.csv", index=False)

    # ---- figure: Phikon vs Phikon-v2, ceilings and transfer
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(3)
    lod = df[df.kind == "within_cohort_LODO"].set_index("train")
    ax[0].bar(x - 0.2, [lod.loc[c, "phikon_reference"] for c in COHORTS], width=0.4,
              color=CP["jama"][1], label="Phikon (ViT-B)")
    ax[0].bar(x + 0.2, [lod.loc[c, "spearman_per_sample_median"] for c in COHORTS], width=0.4,
              color=CP["jama"][2], label="Phikon-v2 (ViT-L)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(COHORTS)
    ax[0].set_ylabel("per-sample Spearman"); ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("a  within-cohort LODO ceiling")
    ax[0].axhline(0, color="k", lw=0.5)

    pairs = [(a, b) for a in COHORTS for b in COHORTS if a != b]
    zs = df[df.kind == "zero_shot"].set_index(["train", "test"])
    ax[1].bar(np.arange(len(pairs)) - 0.2, [zs.loc[p, "phikon_reference"] for p in pairs],
              width=0.4, color=CP["jama"][1], label="Phikon")
    ax[1].bar(np.arange(len(pairs)) + 0.2, [zs.loc[p, "spearman_per_sample_median"] for p in pairs],
              width=0.4, color=CP["jama"][2], label="Phikon-v2")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].axhline(0.35, color="0.55", ls=":", lw=0.8)
    ax[1].set_xticks(np.arange(len(pairs)))
    ax[1].set_xticklabels([f"{a[:4]}→{b[:4]}" for a, b in pairs], rotation=45, ha="right",
                          rotation_mode="anchor", fontsize=7)
    ax[1].set_ylabel("zero-shot per-sample Spearman")
    ax[1].set_title("b  cross-cohort zero-shot")
    ax[1].legend(fontsize=7, frameon=False)
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/65a_phikon2_transfer.pdf")
    fig.savefig(f"{OUT_P}/65a_phikon2_transfer.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
