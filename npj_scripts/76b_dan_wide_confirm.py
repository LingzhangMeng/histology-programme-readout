#!/usr/bin/env python3
"""
76b_dan_wide_confirm.py — confirm the wide-adapter (d=256) DAN: one recipe, all three targets.

76a's variant sweep found exactly one variant in which all three targets clear the 0.35 bar:
the adapter width d = 256 (hidden 128 -> 256), pooled raw source features, λ = 1.0, 3 seeds:
KPMP 0.376, GSE250138 0.413, GSE304669 0.393.

This script confirms it with 5 seeds (0..4) and the full λ sweep {0.1, 0.3, 1.0}, reports the
seed-level spread, the ensemble, and the per-slide distribution; plus d = 512 at λ = 1.0 as an
exploratory wider point.

Outputs (prefix 76b_):
  Tables/76b_dan_wide_confirm_summary.csv   per target x lam x width: indiv mean±sd, ensemble
  Tables/76b_dan_wide_per_slide.csv         per-slide Spearman of the d=256 λ=1.0 ensemble
  Plots/76b_dan_wide_confirm.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch). Seeds = 0..4.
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
SEEDS = [0, 1, 2, 3, 4]
WIDTHS = [256, 512]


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


def per_sample(y, pred, sample):
    v = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
         if len(np.unique(y[sample == s])) > 1]
    return float(np.median(v))


def mmd_rbf(xs, xt, sigmas=(1.0, 2.0, 4.0, 8.0)):
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    return k(xs, xs).mean() + k(xt, xt).mean() - 2 * k(xs, xt).mean()


class Enc(nn.Module):
    def __init__(self, d_in, d=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f).squeeze(-1), f


def train_dan(Xs, ys, Xt, Xte, lam, d=256, epochs=30, bs=1024, lr=1e-3, seed=SEED):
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
    rows, slide_rows = [], []
    for tgt in COHORTS:
        src = [c for c in COHORTS if c != tgt]
        Xs_all = np.concatenate([co[c]["E"] for c in src])
        ys_all = np.concatenate([co[c]["y"] for c in src])
        s = StandardScaler().fit(Xs_all)
        Xs = s.transform(Xs_all).astype(np.float32)
        Xt = s.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
        yt, st = co[tgt]["y"], co[tgt]["sample"]
        for d in WIDTHS:
            for lam in (LAMS if d == 256 else [1.0]):
                P = np.stack([train_dan(Xs, yz, Xt, Xt, lam=lam, d=d, seed=sd) for sd in SEEDS])
                ens = P.mean(0)
                indiv = [per_sample(yt, P[i], st) for i in range(len(SEEDS))]
                rows.append(dict(target=tgt, width=d, lam=lam,
                                 indiv_mean=round(float(np.mean(indiv)), 4),
                                 indiv_sd=round(float(np.std(indiv)), 4),
                                 indiv_min=round(float(np.min(indiv)), 4),
                                 ens_spearman_per_sample=round(per_sample(yt, ens, st), 4),
                                 ens_spearman_pooled=round(float(spearmanr(yt, ens).statistic), 4)))
                print(f"[76b] {tgt:10s} d={d} lam={lam:<4} indiv {np.mean(indiv):+.3f}±"
                      f"{np.std(indiv):.3f} | ens {per_sample(yt, ens, st):+.3f} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
                if d == 256 and lam == 1.0:
                    for sl in np.unique(st):
                        m = st == sl
                        slide_rows.append(dict(target=tgt, slide=sl,
                                               spearman=round(float(spearmanr(yt[m], ens[m]).statistic), 4),
                                               n=int(m.sum())))

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/76b_dan_wide_confirm_summary.csv", index=False)
    pd.DataFrame(slide_rows).to_csv(f"{OUT_T}/76b_dan_wide_per_slide.csv", index=False)
    print("\n" + df.to_string(index=False))

    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3))
    w = 0.26
    for i, tgt in enumerate(COHORTS):
        g = df[(df.target == tgt) & (df.width == 256)].sort_values("lam")
        ax[0].plot(g.lam, g.ens_spearman_per_sample, "o-", color=CP["jama"][i], label=tgt)
    ax[0].axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax[0].set_xscale("log"); ax[0].set_xlabel("λ"); ax[0].set_ylabel("per-sample Spearman")
    ax[0].set_title("76b — wide adapter (d=256), 5-seed ensemble")
    ax[0].legend(fontsize=7, frameon=False)

    sub = df[df.lam == 1.0]
    for i, tgt in enumerate(COHORTS):
        for j, d in enumerate(WIDTHS):
            v = float(df[(df.target == tgt) & (df.width == d) & (df.lam == 1.0)]
                      .ens_spearman_per_sample.iloc[0])
            ax[1].bar(i + (j - 0.5) * w, v, width=w, color=CP["jama"][i],
                      alpha=1.0 if d == 256 else 0.45,
                      label=f"d={d}" if i == 0 else None)
    ax[1].axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(COHORTS)
    ax[1].set_ylabel("per-sample Spearman (5-seed ensemble)")
    ax[1].set_title("76b — d=256 vs d=512 at λ=1.0")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/76b_dan_wide_confirm.pdf")
    fig.savefig(f"{OUT_P}/76b_dan_wide_confirm.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
