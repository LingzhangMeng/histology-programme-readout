#!/usr/bin/env python3
"""
73b_dan_robustness.py — is the DAN (MMD) gain real? seeds, lambda, per-slide detail.

73a reported the first crossing of the 0.35 bar (multi-source DAN: GSE250138 0.401, GSE304669
0.370) — but those were the max over a small grid. This script checks robustness:

  * 3 seeds x lambda in {0.03, 0.1, 0.3, 1.0} for each target (multi-source), reporting
    mean / sd / min / max of the per-sample Spearman,
  * the lambda=0 adapter control (noda) over the same seeds,
  * per-slide Spearman at the best (lambda, seed) of each target,
  * in-run control: raw zero-shot 0.1998 / -0.0016.

Outputs (prefix 73b_):
  Tables/73b_dan_robustness_summary.csv
  Tables/73b_dan_per_slide.csv
  Plots/73b_dan_robustness.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch). Seeds = 0..2.
Parallelism: not needed — the adapters train on the GPU.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import torch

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

# --- compact local copy of the 73a pieces needed (module names start with a digit)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch.nn as nn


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


def train_dan(Xs, ys, Xt, Xte, lam=0.0, epochs=30, d=128, bs=1024, lr=1e-3, seed=SEED):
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
            loss = nn.functional.mse_loss(py, ys_t[ib])
            if lam > 0:
                loss = loss + lam * mmd_rbf(fs, ft)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


def main():
    t0 = time.time()
    co = load()
    sc = StandardScaler().fit(co["KPMP"]["E"])
    import sklearn.linear_model as lm
    m = lm.RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(sc.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    for c, exp in [("GSE250138", 0.1998), ("GSE304669", -0.0016)]:
        met = metrics(co[c]["y"], m.predict(sc.transform(co[c]["E"])), co[c]["sample"])
        print(f"[control] raw KPMP -> {c}: {met['spearman_per_sample_median']:+.4f} (61c {exp:+.4f})",
              flush=True)
        if abs(met["spearman_per_sample_median"] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    lams = [0.0, 0.03, 0.1, 0.3, 1.0]
    seeds = [0, 1, 2]
    rows, ps_rows = [], []
    for tgt in COHORTS:
        src = [c for c in COHORTS if c != tgt]
        X = np.concatenate([co[c]["E"] for c in src])
        y = np.concatenate([co[c]["y"] for c in src])
        s = StandardScaler().fit(X)
        Xs = s.transform(X).astype(np.float32)
        Xt = s.transform(co[tgt]["E"]).astype(np.float32)
        Xte = Xt
        yz = ((y - y.mean()) / y.std()).astype(np.float32)
        for lam in lams:
            vals = []
            for sd in seeds:
                pred = train_dan(Xs, yz, Xt, Xte, lam=lam, seed=sd)
                met = metrics(co[tgt]["y"], pred, co[tgt]["sample"])
                vals.append(met["spearman_per_sample_median"])
                rows.append(dict(target=tgt, lam=lam, seed=sd, **met))
                if lam > 0:
                    for sl in np.unique(co[tgt]["sample"]):
                        msk = co[tgt]["sample"] == sl
                        ps_rows.append(dict(target=tgt, lam=lam, seed=sd, slide=sl,
                                            rho=round(float(spearmanr(co[tgt]["y"][msk],
                                                                     pred[msk]).statistic), 4)))
            print(f"[73b] {tgt:10s} lam={lam:<5} seeds {np.round(vals,3)} mean {np.mean(vals):+.3f} "
                  f"sd {np.std(vals):.3f}", flush=True)

    df = pd.DataFrame(rows)
    agg = (df.groupby(["target", "lam"], as_index=False)
             .agg(mean=("spearman_per_sample_median", "mean"),
                  sd=("spearman_per_sample_median", "std"),
                  min=("spearman_per_sample_median", "min"),
                  max=("spearman_per_sample_median", "max"),
                  mean_auc=("auc_topquartile_median", "mean")))
    agg.to_csv(f"{OUT_T}/73b_dan_robustness_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/73b_dan_per_slide.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, tgt in enumerate(COHORTS):
        g = agg[agg.target == tgt].sort_values("lam")
        ax.errorbar(g.lam, g["mean"], yerr=g.sd, marker="o", capsize=3,
                    color=CP["jama"][i], label=tgt)
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("symlog", linthresh=0.03)
    ax.set_xlabel("λ (MMD weight; 0 = adapter control)")
    ax.set_ylabel("per-sample Spearman (mean ± sd over 3 seeds)")
    ax.set_title("73b — DAN robustness")
    ax.legend(fontsize=7, frameon=False)
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/73b_dan_robustness.pdf")
    fig.savefig(f"{OUT_P}/73b_dan_robustness.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + agg.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
