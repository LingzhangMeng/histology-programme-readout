#!/usr/bin/env python3
"""
76a_dan_variant_sweep.py — improving the adapter itself (the KPMP 0.02 gap).

The last open gap: with the pooled raw source features and a fixed λ = 1.0 the 4-seed DAN
ensemble gives 0.400 / 0.391 / 0.309 (GSE250138 / GSE304669 / KPMP) — KPMP sits 0.04 short of
the 0.35 bar. Augmentation fixes KPMP but breaks GSE304669 (74b/75c). So: can the ADAPTER be
improved, on the raw features, so that ONE recipe clears all three?

Variants (all: pooled raw source, λ = 1.0, 3 seeds, 30 epochs unless noted):
  base            the 74a adapter as-is
  l2norm          L2-normalise the encoder features before the RBF-MMD kernel
  tgt_aug         the MMD target set = target raw + target stain-augmented rows (unlabeled)
  var_gain        add -0.1 * Var(target predictions) (variance maximisation, regression
                  analogue of entropy minimisation)
  no_dropout      dropout 0.0
  ep60            60 epochs
  d256            hidden width 256
  wd1e-3          weight decay 1e-3
  bs512_lr5e-4    batch 512, lr 5e-4

Outputs (prefix 76a_):
  Tables/76a_dan_variant_sweep.csv
  Plots/76a_dan_variant_sweep.{pdf,jpeg}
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
SEEDS = [0, 1, 2]
LAM = 1.0

VARIANTS = {
    "base": {},
    "l2norm": dict(l2norm=True),
    "tgt_aug": dict(tgt_aug=True),
    "var_gain": dict(var_beta=0.1),
    "no_dropout": dict(drop=0.0),
    "ep60": dict(epochs=60),
    "d256": dict(d=256),
    "wd1e-3": dict(wd=1e-3),
    "bs512_lr5e-4": dict(bs=512, lr=5e-4),
}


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
    def __init__(self, d_in, d=128, drop=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f).squeeze(-1), f


def train_dan(Xs, ys, Xt, Xte, lam=LAM, epochs=30, d=128, bs=1024, lr=1e-3, seed=SEED,
              drop=0.1, wd=1e-4, l2norm=False, var_beta=0.0):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Enc(Xs.shape[1], d, drop).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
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
            pyt, ft = net(Xt_t[jb])
            if l2norm:
                fs = nn.functional.normalize(fs, dim=1)
                ft = nn.functional.normalize(ft, dim=1)
            loss = nn.functional.mse_loss(py, ys_t[ib]) + lam * mmd_rbf(fs, ft)
            if var_beta > 0:
                loss = loss - var_beta * pyt.var()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


def main():
    t0 = time.time()
    co = load()
    rows = []
    cache = {}
    for tgt in COHORTS:
        src = [c for c in COHORTS if c != tgt]
        Xs_all = np.concatenate([co[c]["raw"] for c in src])
        ys_all = np.concatenate([co[c]["y"] for c in src])
        s = StandardScaler().fit(Xs_all)
        cache[tgt] = dict(
            Xs=s.transform(Xs_all).astype(np.float32),
            yz=((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32),
            Xt=s.transform(co[tgt]["raw"]).astype(np.float32),
            Xt_aug=s.transform(co[tgt]["aug"]).astype(np.float32),
            y=co[tgt]["y"], sample=co[tgt]["sample"])

    for name, kw in VARIANTS.items():
        for tgt in COHORTS:
            c = cache[tgt]
            Xt_mmd = np.concatenate([c["Xt"], c["Xt_aug"]]) if kw.get("tgt_aug") else c["Xt"]
            k = {kk: vv for kk, vv in kw.items() if kk != "tgt_aug"}
            P = np.stack([train_dan(c["Xs"], c["yz"], Xt_mmd, c["Xt"], lam=LAM, seed=sd, **k)
                          for sd in SEEDS])
            ens = per_sample(c["y"], P.mean(0), c["sample"])
            indiv = [per_sample(c["y"], P[i], c["sample"]) for i in range(len(SEEDS))]
            rows.append(dict(variant=name, target=tgt, ens=round(ens, 4),
                             indiv_mean=round(float(np.mean(indiv)), 4),
                             indiv_sd=round(float(np.std(indiv)), 4)))
            print(f"[76a] {name:14s} {tgt:10s} ens {ens:+.3f} "
                  f"(indiv {np.mean(indiv):+.3f}±{np.std(indiv):.3f}) "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/76a_dan_variant_sweep.csv", index=False)
    piv = df.pivot(index="variant", columns="target", values="ens")[COHORTS]
    piv["n_pass"] = (piv >= 0.35).sum(1)
    print("\n" + piv.round(3).to_string())

    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    order = piv.sort_values("KPMP", ascending=False).index.tolist()
    w = 0.26
    for i, tgt in enumerate(COHORTS):
        vals = [float(df[(df.variant == v) & (df.target == tgt)].ens.iloc[0]) for v in order]
        ax.bar(np.arange(len(order)) + (i - 1) * w, vals, width=w, color=CP["jama"][i],
               label=tgt)
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("per-sample Spearman (3-seed ensemble, λ=1.0)")
    ax.set_title("76a — DAN adapter variants (sorted by KPMP)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/76a_dan_variant_sweep.pdf")
    fig.savefig(f"{OUT_P}/76a_dan_variant_sweep.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
