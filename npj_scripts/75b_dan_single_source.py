#!/usr/bin/env python3
"""
75b_dan_single_source.py — single-source DAN and source-averaging (the KPMP 0.03 gap).

In 75a the pooled-source raw DAN gave 0.392 / 0.380 / 0.332 (GSE250138 / GSE304669 / KPMP):
only KPMP is short of 0.35. Is concatenating the two source cohorts what costs KPMP?

This script trains DAN against EACH source cohort separately (single-source UDA, raw features):
  * per (target, source) pair: λ ∈ {0.1, 0.3, 1.0} × 3 seeds -> 9 adapters -> seed-ensemble
  * and the label-free average of the two single-source ensembles ("src_avg")
Reports which source is better for each target, and whether averaging the two sources' predictions
beats the pooled-source result.

Outputs (prefix 75b_):
  Tables/75b_dan_single_source_summary.csv
  Plots/75b_dan_single_source.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch). Seeds = 0..2.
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
SEEDS = [0, 1, 2]


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy())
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
        yt, st = co[tgt]["y"], co[tgt]["sample"]
        preds_by_src = {}
        for src in [c for c in COHORTS if c != tgt]:
            s = StandardScaler().fit(co[src]["E"])
            Xs = s.transform(co[src]["E"]).astype(np.float32)
            Xt = s.transform(co[tgt]["E"]).astype(np.float32)
            yz = ((co[src]["y"] - co[src]["y"].mean()) / co[src]["y"].std()).astype(np.float32)
            P = np.stack([train_dan(Xs, yz, Xt, Xt, lam=l, seed=sd) for l in LAMS for sd in SEEDS])
            preds_by_src[src] = P.mean(0)
            met = metrics(yt, preds_by_src[src], st)
            rows.append(dict(target=tgt, source=src, variant="single_source_ens", **met))
            print(f"[75b] {src:10s} -> {tgt:10s} single-source-ens "
                  f"{met['spearman_per_sample_median']:+.3f}", flush=True)

        avg = np.mean(list(preds_by_src.values()), 0)
        met = metrics(yt, avg, st)
        rows.append(dict(target=tgt, source="+".join(preds_by_src.keys()),
                         variant="src_avg", **met))
        print(f"[75b] src_avg -> {tgt:10s} {met['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["target", "source", "variant", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median"]]
    df.to_csv(f"{OUT_T}/75b_dan_single_source_summary.csv", index=False)

    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    pairs = df[df.variant == "single_source_ens"]
    labels, vals, cols = [], [], []
    for i, r in pairs.iterrows():
        labels.append(f"{r.source[:4]}→{r.target[:4]}")
        vals.append(r.spearman_per_sample_median)
        cols.append(CP["jama"][1])
    av = df[df.variant == "src_avg"]
    for i, r in av.iterrows():
        labels.append(f"avg→{r.target[:4]}")
        vals.append(r.spearman_per_sample_median)
        cols.append(CP["jama"][2])
    ax.bar(range(len(vals)), vals, color=cols)
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("per-sample Spearman")
    ax.set_title("75b — single-source DAN and source averaging")
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/75b_dan_single_source.pdf")
    fig.savefig(f"{OUT_P}/75b_dan_single_source.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
