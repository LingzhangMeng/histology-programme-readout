#!/usr/bin/env python3
"""
75c_dan_aug_fraction.py — a PARTIAL stain-augmentation mix (f = fraction of aug copies).

75a/75b showed the last gap: with the raw source features pooled DAN gives 0.392 / 0.380 / 0.332
(GSE250138 / GSE304669 / KPMP) — all but KPMP over 0.35 — while the full stain-augmented source
(66a recipe) lifts KPMP to 0.388 but drags GSE304669 to 0.229.

Here the augmentation is mixed in at a fraction f ∈ {0, 0.25, 0.5, 1.0} of the augmented copies
(sub-sampled rows appended to the raw source rows) and the DAN is trained with λ = 1.0 and 0.3.
Question: is there a single f at which ALL THREE targets clear 0.35?

Outputs (prefix 75c_):
  Tables/75c_dan_aug_fraction_summary.csv
  Plots/75c_dan_aug_fraction.{pdf,jpeg}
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
FRACS = [0.0, 0.25, 0.5, 1.0]
LAMS = [0.3, 1.0]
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
        for f in FRACS:
            Xs_all = np.concatenate([co[c]["raw"] for c in src])
            ys_all = np.concatenate([co[c]["y"] for c in src])
            if f > 0:
                A = np.concatenate([co[c]["aug"] for c in src])
                ya = np.concatenate([co[c]["y"] for c in src])
                rng = np.random.default_rng(SEED)
                n = int(round(f * len(A)))
                idx = rng.choice(len(A), size=n, replace=False)
                Xs_all = np.concatenate([Xs_all, A[idx]])
                ys_all = np.concatenate([ys_all, ya[idx]])
            s = StandardScaler().fit(Xs_all)
            Xs = s.transform(Xs_all).astype(np.float32)
            Xt = s.transform(co[tgt]["raw"]).astype(np.float32)
            yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
            for lam in LAMS:
                P = np.stack([train_dan(Xs, yz, Xt, Xt, lam=lam, seed=sd) for sd in SEEDS])
                met = metrics(yt, P.mean(0), st)
                rows.append(dict(target=tgt, aug_fraction=f, lam=lam, **met))
                print(f"[75c] {tgt:10s} f={f:<4} lam={lam:<4} "
                      f"{met['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["target", "aug_fraction", "lam", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median"]]
    df.to_csv(f"{OUT_T}/75c_dan_aug_fraction_summary.csv", index=False)

    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    for i, lam in enumerate(LAMS):
        for j, tgt in enumerate(COHORTS):
            g = df[(df.lam == lam) & (df.target == tgt)].sort_values("aug_fraction")
            ax[i].plot(g.aug_fraction, g.spearman_per_sample_median, "o-",
                       color=CP["jama"][j], label=tgt)
        ax[i].axhline(0.35, color="0.5", ls=":", lw=0.8)
        ax[i].set_xlabel("augmented-source fraction f")
        ax[i].set_title(f"75c — partial aug mix, λ = {lam}")
        ax[i].set_xticks(FRACS)
        ax[i].legend(fontsize=7, frameon=False)
    ax[0].set_ylabel("per-sample Spearman (4-seed ensemble)")
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/75c_dan_aug_fraction.pdf")
    fig.savefig(f"{OUT_P}/75c_dan_aug_fraction.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
