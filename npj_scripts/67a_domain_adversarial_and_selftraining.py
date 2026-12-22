#!/usr/bin/env python3
"""
67a_domain_adversarial_and_selftraining.py — A3: two label-free adaptation ideas on cached features.

1) DOMAIN-ADVERSARIAL ADAPTER (DANN).  Learn a projection f(E) of the Phikon embedding that keeps
   the programme prediction but is *not* informative about the cohort (gradient reversal). Trained
   on two cohorts (both labelled), evaluated zero-shot on the third. Control: the same network with
   lambda = 0 (no domain loss).

2) SELF-TRAINING (test-time adaptation, no target labels).  Fit on the source cohort, predict the
   target, rescale the predictions to the source label distribution (pseudo-labels), refit on
   source + pseudo-labelled target, repeat 3 times. Evaluated against the true target label.
   Variants: all spots / only the most extreme 25 % of predictions (confident pseudo-labels).

Everything on the cached Phikon embeddings (61d / 64a conventions: per-sample Spearman).
In-run control: the raw zero-shot numbers must reproduce 61c (0.1998 / -0.0016).

Outputs (prefix 67a_):
  Tables/67a_adapter_summary.csv
  Tables/67a_selftraining_summary.csv
  Plots/67a_adaptation.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch ROCm/CPU). Seeds = 0.
Parallelism: not needed - the DANN trains on the GPU (torch), the rest is a handful of ridge fits.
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
ALPHAS = np.logspace(-1, 4, 11)
COHORTS = ["KPMP", "GSE250138", "GSE304669"]


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float), sample=k.gsm.astype(str).to_numpy())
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


# ---------------------------------------------------------------- DANN
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DANN(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head_y = nn.Linear(d, 1)
        self.head_d = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head_y(f).squeeze(-1), self.head_d(f).squeeze(-1), f


def train_dann(X, y, dom, Xte, lam=0.1, epochs=40, d=128, bs=1024, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = DANN(X.shape[1], d).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, device=dev)
    dt = torch.tensor(dom, device=dev)
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            py, pd_, _ = net(Xt[idx])
            loss_y = nn.functional.mse_loss(py, yt[idx])
            grl_feat = GRL.apply(net.enc(Xt[idx]), lam)
            dlog = net.head_d(grl_feat).squeeze(-1)
            loss_d = nn.functional.binary_cross_entropy_with_logits(dlog, dt[idx])
            loss = loss_y + loss_d
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


# ---------------------------------------------------------------- self-training
def self_training(E_src, y_src, E_tgt, y_tgt, sample_tgt, frac=1.0, iters=3):
    ytr, Xtr = y_src.copy(), E_src.copy()
    out = []
    for it in range(iters):
        sc = StandardScaler().fit(Xtr)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), ytr)
        pred = m.predict(sc.transform(E_tgt))
        out.append(metrics(y_tgt, pred, sample_tgt))
        # pseudo-labels: rescale the target predictions to the source label distribution
        ps = (pred - pred.mean()) / (pred.std() + 1e-9) * y_src.std() + y_src.mean()
        if frac < 1.0:
            lo, hi = np.quantile(ps, 1 - frac), np.quantile(ps, frac)
            keep = (ps <= lo) | (ps >= hi)
            Xtr = np.concatenate([E_src, E_tgt[keep]])
            ytr = np.concatenate([y_src, ps[keep]])
        else:
            Xtr = np.concatenate([E_src, E_tgt])
            ytr = np.concatenate([y_src, ps])
    return out


def main():
    t0 = time.time()
    co = load()
    for c in COHORTS:
        print(f"[in] {c:10s} {co[c]['E'].shape}", flush=True)

    # ---- in-run control: raw zero-shot reproduces 61c
    sc = StandardScaler().fit(co["KPMP"]["E"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    for c, exp in [("GSE250138", 0.1998), ("GSE304669", -0.0016)]:
        met = metrics(co[c]["y"], m.predict(sc.transform(co[c]["E"])), co[c]["sample"])
        print(f"[control] raw KPMP -> {c}: {met['spearman_per_sample_median']:+.4f} (61c {exp:+.4f})",
              flush=True)
        if abs(met["spearman_per_sample_median"] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    # ---- 1. DANN, leave-one-cohort-out
    rows = []
    for target in COHORTS:
        tr = [c for c in COHORTS if c != target]
        X = np.concatenate([co[c]["E"] for c in tr])
        yy = np.concatenate([co[c]["y"] for c in tr])
        dom = np.concatenate([np.zeros(len(co[tr[0]]["E"])), np.ones(len(co[tr[1]]["E"]))])
        s = StandardScaler().fit(X)
        Xs = s.transform(X).astype(np.float32)
        yz = (yy - yy.mean()) / yy.std()
        Xte = s.transform(co[target]["E"]).astype(np.float32)
        for lam in [0.0, 0.1, 0.5]:
            pred = train_dann(Xs, yz.astype(np.float32), dom.astype(np.float32), Xte, lam=lam)
            met = metrics(co[target]["y"], pred, co[target]["sample"])
            rows.append(dict(target=target, lam=lam, **met))
            print(f"[dann] lam={lam} {'+'.join(tr):20s} -> {target:10s} "
                  f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT_T}/67a_adapter_summary.csv", index=False)

    # ---- 2. self-training
    srows = []
    for src, tgt in [("KPMP", "GSE250138"), ("KPMP", "GSE304669"),
                     ("GSE250138", "GSE304669"), ("GSE304669", "GSE250138")]:
        for frac in [1.0, 0.25]:
            res = self_training(co[src]["E"], co[src]["y"], co[tgt]["E"], co[tgt]["y"],
                                co[tgt]["sample"], frac=frac, iters=3)
            for it, met in enumerate(res):
                srows.append(dict(source=src, target=tgt, frac=frac, iteration=it, **met))
                print(f"[self] {src:10s}->{tgt:10s} frac={frac} it={it} "
                      f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)
    pd.DataFrame(srows).to_csv(f"{OUT_T}/67a_selftraining_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    d = pd.DataFrame(rows)
    x = np.arange(3)
    for i, lam in enumerate([0.0, 0.1, 0.5]):
        ax[0].bar(x + (i - 1) * 0.25, d[d.lam == lam].spearman_per_sample_median,
                  width=0.25, color=CP["jama"][i], label=f"λ={lam}")
    ax[0].set_xticks(x); ax[0].set_xticklabels(COHORTS, fontsize=8)
    ax[0].axhline(0, color="k", lw=0.5); ax[0].axhline(0.35, color="0.6", ls=":", lw=0.7)
    ax[0].set_ylabel("per-sample Spearman")
    ax[0].set_title("a  domain-adversarial adapter (leave-one-cohort-out)")
    ax[0].legend(fontsize=7, frameon=False)

    sd = pd.DataFrame(srows)
    for (src, tgt, frac), g in sd.groupby(["source", "target", "frac"]):
        ls = "-" if frac == 1.0 else "--"
        ax[1].plot(g.iteration, g.spearman_per_sample_median, ls, marker="o", ms=4,
                   label=f"{src[:4]}→{tgt[:4]} f={frac}")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].axhline(0.35, color="0.6", ls=":", lw=0.7)
    ax[1].set_xlabel("self-training iteration")
    ax[1].set_ylabel("per-sample Spearman")
    ax[1].set_title("b  self-training (pseudo-labels)")
    ax[1].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/67a_adaptation.pdf")
    fig.savefig(f"{OUT_P}/67a_adaptation.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
