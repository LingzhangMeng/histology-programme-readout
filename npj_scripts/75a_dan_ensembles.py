#!/usr/bin/env python3
"""
75a_dan_ensembles.py — one label-free recipe for all three targets?

74a/74b left exactly one gap: KPMP needs the stain-augmented source features (0.384) while
GSE250138 / GSE304669 need the raw ones (0.400 / 0.391) — and there is no label-free rule to
decide which. This script tests LABEL-FREE combinations that need no such decision:

  ens_raw_aug   mean prediction of the raw-trained and the aug-trained DAN (λ = 1.0, 4 seeds each)
  grand_mean    mean over ALL 24 adapters (2 feature sets × 3 λ × 4 seeds)
  grand_median  median over the same 24 adapters
  raw_only / aug_only  the two single-feature references (recomputed here)

Also for target = KPMP, the single-source variants (source = GSE250138 alone, GSE304669 alone) to
check whether pooling is what costs KPMP its 0.03.

Outputs (prefix 75a_):
  Tables/75a_dan_ensemble_summary.csv
  Plots/75a_dan_ensemble.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch). Seeds = 0..3.
Parallelism: not needed — the adapters train on the GPU.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
COHORTS = ["KPMP", "GSE250138", "GSE304669"]
LAMS = [0.1, 0.3, 1.0]
SEEDS = [0, 1, 2, 3]


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    out["KPMP"] = dict(fdir=f"{OBJ}/GSE183456/feats", y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(fdir=f"{OBJ}/GSE250138/feats",
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(fdir=f"{OBJ}/GSE304669/feats",
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy())
    for c in COHORTS:
        out[c]["raw"] = np.load(f"{out[c]['fdir']}/phikon_raw.npy").astype(np.float32)
        out[c]["aug"] = np.load(f"{out[c]['fdir']}/phikon_aug.npy").astype(np.float32)
    return out


def metrics(y, pred, sample):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
             if len(np.unique(y[sample == s])) > 1]
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4))


def mmd_rbf(xs, xt, sigmas=(1.0, 2.0, 4.0, 8.0)):
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    return k(xs, xs).mean() + k(xt, xt).mean() - 2 * k(xs, xt).mean()


class Enc(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f).squeeze(-1), f


def train_dan(Xs, ys, Xt, Xte, lam, epochs=30, d=128, bs=1024, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Enc(Xs.shape[1], d).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xs_t = torch.tensor(Xs, device=dev); ys_t = torch.tensor(ys, device=dev)
    Xt_t = torch.tensor(Xt, device=dev)
    ns, nt = len(Xs), len(Xt)
    for ep in range(epochs):
        net.train()
        ps = torch.randperm(ns, device=dev)
        for i in range(0, ns, bs):
            ib = ps[i:i + bs]
            jb = torch.randint(0, nt, (min(bs, nt),), device=dev)
            py, fs = net(Xs_t[ib])
            _, ft = net(Xt_t[jb])
            loss = nn.functional.mse_loss(py, ys_t[ib]) + lam * mmd_rbf(fs, ft)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


def main():
    t0 = time.time()
    co = load()
    rows = []
    for tgt in COHORTS:
        src = [c for c in COHORTS if c != tgt]
        yt, st = co[tgt]["y"], co[tgt]["sample"]
        preds = {}
        for feat in ["raw", "raw_aug"]:
            if feat == "raw":
                Xs_all = np.concatenate([co[c]["raw"] for c in src])
                ys_all = np.concatenate([co[c]["y"] for c in src])
            else:
                Xs_all = np.concatenate([np.concatenate([co[c]["raw"], co[c]["aug"]]) for c in src])
                ys_all = np.concatenate([np.concatenate([co[c]["y"], co[c]["y"]]) for c in src])
            s = StandardScaler().fit(Xs_all)
            Xs = s.transform(Xs_all).astype(np.float32)
            Xt = s.transform(co[tgt]["raw"]).astype(np.float32)
            yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
            for lam in LAMS:
                for sd in SEEDS:
                    preds[(feat, lam, sd)] = train_dan(Xs, yz, Xt, Xt, lam=lam, seed=sd)
            print(f"[75a] {tgt:10s} {feat:8s} done ({time.time() - t0:.0f}s)", flush=True)

        def add(name, P):
            met = metrics(yt, P, st)
            rows.append(dict(target=tgt, variant=name, **met))
            print(f"[75a] {tgt:10s} {name:16s} per-sample {met['spearman_per_sample_median']:+.3f}",
                  flush=True)

        add("raw_only", np.mean([preds[("raw", l, sd)] for l in LAMS for sd in SEEDS], 0))
        add("aug_only", np.mean([preds[("raw_aug", l, sd)] for l in LAMS for sd in SEEDS], 0))
        add("ens_raw_aug",
            np.mean([preds[(f, 1.0, sd)] for f in ("raw", "raw_aug") for sd in SEEDS], 0))
        allP = np.stack([preds[(f, l, sd)] for f in ("raw", "raw_aug")
                         for l in LAMS for sd in SEEDS])
        add("grand_mean", allP.mean(0))
        add("grand_median", np.median(allP, 0))

    df = pd.DataFrame(rows)[["target", "variant", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median"]]
    df.to_csv(f"{OUT_T}/75a_dan_ensemble_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    vs = ["raw_only", "aug_only", "ens_raw_aug", "grand_mean", "grand_median"]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    w = 0.16
    for i, v in enumerate(vs):
        vals = [float(df[(df.target == t) & (df.variant == v)].spearman_per_sample_median.iloc[0])
                for t in COHORTS]
        ax.bar(np.arange(3) + (i - 2) * w, vals, width=w, color=CP["jama"][i], label=v)
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(COHORTS)
    ax.set_ylabel("per-sample Spearman")
    ax.set_title("75a — label-free ensembles of raw / augmented DAN")
    ax.legend(fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/75a_dan_ensemble.pdf")
    fig.savefig(f"{OUT_P}/75a_dan_ensemble.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
