#!/usr/bin/env python3
"""
74a_dan_lambda_rule.py — closing the three caveats of the DAN result (73a/73b):

  (1) the λ optimum was read off the target labels (an oracle over a small grid) -> is there a
      LABEL-FREE way to pick λ?  Tested here:
        * a fixed λ (chosen a priori) across all targets,
        * an unsupervised criterion: pick λ by (a) prediction stability across seeds, or
          (b) how well the predicted target distribution matches the source label distribution.
  (2) only GSE250138 cleared the 0.35 bar (GSE304669 0.344, KPMP 0.319) -> does an ENSEMBLE over
      seeds (and over the two best-behaving λ) push the other two over?
  (3) seed sd 0.03-0.07 -> the ensemble is the variance-reduction answer; report its Spearman.

Everything else identical to 73b (multi-source DAN, 768-d Phikon embeddings, θ = 128, 30 epochs).

Outputs (prefix 74a_):
  Tables/74a_dan_lambda_rule_summary.csv     per target x lambda: individual means, seed ensemble,
                                            lambda ensemble, stability, distribution match
  Plots/74a_dan_lambda_rule.{pdf,jpeg}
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
LAMS = [0.03, 0.1, 0.3, 1.0]
SEEDS = [0, 1, 2, 3]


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
    return float(np.median([spearmanr(y[sample == s], pred[sample == s]).statistic
                            for s in np.unique(sample)]))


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
        X = np.concatenate([co[c]["E"] for c in src])
        y = np.concatenate([co[c]["y"] for c in src])
        s = StandardScaler().fit(X)
        Xs = s.transform(X).astype(np.float32)
        Xt = s.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((y - y.mean()) / y.std()).astype(np.float32)
        yt, st = co[tgt]["y"], co[tgt]["sample"]

        preds = {}
        for lam in LAMS:
            for sd in SEEDS:
                preds[(lam, sd)] = train_dan(Xs, yz, Xt, Xt, lam=lam, seed=sd)

        for lam in LAMS:
            P = np.stack([preds[(lam, sd)] for sd in SEEDS])          # (4, n_target)
            indiv = [per_sample(yt, p, st) for p in P]
            ens = per_sample(yt, P.mean(0), st)
            # stability: mean pairwise Spearman between the seed predictions
            pairs = [spearmanr(P[i], P[j]).statistic
                     for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))]
            stab = float(np.mean(pairs))
            # distribution match: |mean| of the prediction (source y is z-scored: mean 0, sd 1)
            dm = float(abs(P.mean(1).mean()))
            rows.append(dict(target=tgt, lam=lam, mean_indiv=round(float(np.mean(indiv)), 4),
                             sd_indiv=round(float(np.std(indiv)), 4),
                             seed_ensemble=round(ens, 4),
                             stability=round(stab, 3), dist_match=round(dm, 3)))
            print(f"[74a] {tgt:10s} lam={lam:<5} indiv {np.mean(indiv):+.3f}±{np.std(indiv):.3f} "
                  f"| seed-ensemble {ens:+.3f} | stability {stab:.2f} | |mean(pred)| {dm:.2f}",
                  flush=True)

        # lambda ensemble over all (lam, seed) predictions
        allp = np.stack([preds[(l, sd)] for l in LAMS for sd in SEEDS])
        rows.append(dict(target=tgt, lam="ens_all", mean_indiv=np.nan, sd_indiv=np.nan,
                         seed_ensemble=round(per_sample(yt, allp.mean(0), st), 4),
                         stability=np.nan, dist_match=np.nan))
        # ensemble of the two mid lambdas (fixed rule: lam in {0.1, 0.3})
        mid = np.stack([preds[(l, sd)] for l in (0.1, 0.3) for sd in SEEDS])
        rows.append(dict(target=tgt, lam="ens_0.1_0.3", mean_indiv=np.nan, sd_indiv=np.nan,
                         seed_ensemble=round(per_sample(yt, mid.mean(0), st), 4),
                         stability=np.nan, dist_match=np.nan))
        print(f"[74a] {tgt:10s} lambda-ensemble(all 4) {rows[-2]['seed_ensemble']:+.3f} "
              f"| ens(0.1,0.3) {rows[-1]['seed_ensemble']:+.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/74a_dan_lambda_rule_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    d = df[df.lam.apply(lambda v: isinstance(v, float))]
    for i, tgt in enumerate(COHORTS):
        g = d[d.target == tgt].sort_values("lam")
        ax[0].plot(g.lam, g.mean_indiv, "o--", color=CP["jama"][i], label=f"{tgt} individual")
        ax[0].plot(g.lam, g.seed_ensemble, "o-", color=CP["jama"][i], lw=1.8,
                   label=f"{tgt} seed-ensemble")
    ax[0].axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("λ (MMD weight)")
    ax[0].set_ylabel("per-sample Spearman")
    ax[0].set_title("74a — individual vs 4-seed ensemble")
    ax[0].legend(fontsize=6, frameon=False, ncol=2)

    b = df[df.lam.isin(["ens_all", "ens_0.1_0.3"])]
    piv = b.pivot(index="target", columns="lam", values="seed_ensemble").loc[COHORTS]
    piv.plot.bar(ax=ax[1], color=[CP["jama"][1], CP["jama"][2]])
    ax[1].axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax[1].set_ylabel("per-sample Spearman")
    ax[1].set_title("74a — λ-ensembles")
    ax[1].tick_params(axis="x", labelrotation=0)
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/74a_dan_lambda_rule.pdf")
    fig.savefig(f"{OUT_P}/74a_dan_lambda_rule.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
