#!/usr/bin/env python3
"""
72a_uda_unlabeled_target.py — unsupervised domain adaptation that actually USES the unlabeled
target cohort.

Everything tried so far either ignored the target's features (zero-shot, pooling, DANN between the
two labelled source cohorts — 67a/69a) or aligned first/second moments only (58a CORAL, 64b ComBat).
The standard UDA setting is different: labelled source + UNLABELED target, with the target in the
adversarial game. Two variants:

  (a) uda_dann      : labelled source (KPMP) + unlabeled target; a gradient-reversed domain
                      classifier tries to tell source from target, the encoder fights it.
  (b) semi_dann     : labelled source = KPMP + the other labelled cohort, + unlabeled target as a
                      third domain class (3-way domain classifier, λ sweep).
  (c) quantile_match: unsupervised per-dimension histogram matching of the target features to the
                      source distribution (rank-based; richer than z-score), then the source ridge.

In-run control: raw zero-shot reproduces 61c (0.1998 / -0.0016).
Outputs (prefix 72a_):
  Tables/72a_uda_summary.csv
  Plots/72a_uda.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch). Seeds = 0.
Parallelism: not needed - the DANN trains on the GPU; the rest is a few ridge fits.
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
                       y=k.score_full_resid.to_numpy(float), sample=k.gsm.astype(str).to_numpy(),
                       donor=k.donor.to_numpy(str))
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy(),
                            donor=g["sample"].str.split("_").str[0].to_numpy(str))
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy(),
                            donor=t.donor.astype(str).to_numpy(str))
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


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DANN(nn.Module):
    """encoder + y-head + domain head (domain can be binary or multi-class)."""

    def __init__(self, d_in, d=128, n_dom=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head_y = nn.Linear(d, 1)
        self.head_d = nn.Linear(d, n_dom)

    def forward(self, x):
        f = self.enc(x)
        return self.head_y(f).squeeze(-1), self.head_d(f), f


def train_dann(X, y, dom, mask_lab, Xte, lam=0.1, n_dom=2, epochs=40, d=128, bs=1024,
               lr=1e-3, seed=SEED):
    """Semi-supervised DANN: y only on mask_lab rows, domain on all rows."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = DANN(X.shape[1], d, n_dom).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.tensor(X, device=dev)
    yt = torch.tensor(y, device=dev)
    dt = torch.tensor(dom, device=dev)
    ml = torch.tensor(mask_lab, device=dev)
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            py, _, _ = net(Xt[idx])
            m = ml[idx]
            loss_y = nn.functional.mse_loss(py[m], yt[idx][m]) if m.any() else torch.zeros(())
            f = net.enc(Xt[idx])
            dlog = net.head_d(GRL.apply(f, lam))
            loss_d = nn.functional.cross_entropy(dlog, dt[idx])
            loss = loss_y + loss_d
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


def quantile_match(Xs, Xt):
    """Per-dimension empirical histogram matching of the target to the source (rank-based)."""
    out = np.empty_like(Xt)
    qs = np.linspace(0, 1, 2001)
    for j in range(Xs.shape[1]):
        s_sorted = np.sort(Xs[:, j])
        q_src = np.quantile(s_sorted, qs)
        # map each target value to its quantile in the target, then to the source quantile
        ranks = (np.argsort(np.argsort(Xt[:, j])) + 0.5) / len(Xt)
        out[:, j] = np.interp(ranks, qs, q_src)
    return out


def main():
    t0 = time.time()
    co = load()
    for c in COHORTS:
        print(f"[in] {c:10s} {co[c]['E'].shape}", flush=True)

    # ---- control
    sc = StandardScaler().fit(co["KPMP"]["E"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    for c, exp in [("GSE250138", 0.1998), ("GSE304669", -0.0016)]:
        met = metrics(co[c]["y"], m.predict(sc.transform(co[c]["E"])), co[c]["sample"])
        print(f"[control] raw KPMP -> {c}: {met['spearman_per_sample_median']:+.4f} (61c {exp:+.4f})",
              flush=True)
        if abs(met["spearman_per_sample_median"] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    rows = []

    # ---- (c) quantile matching: source ridge, target quantile-matched to source
    for tgt in ["GSE250138", "GSE304669"]:
        Xt_q = quantile_match(co["KPMP"]["E"], co[tgt]["E"])
        met = metrics(co[tgt]["y"], m.predict(sc.transform(Xt_q)), co[tgt]["sample"])
        rows.append(dict(target=tgt, variant="quantile_match", lam=np.nan,
                         trained_on="KPMP", **met))
        print(f"[qmap] quantile-match target -> ridge: {tgt:10s} "
              f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)

    # ---- (a) UDA-DANN: labelled KPMP + unlabeled target
    for tgt in ["GSE250138", "GSE304669"]:
        X = np.concatenate([co["KPMP"]["E"], co[tgt]["E"]])
        y = np.concatenate([co["KPMP"]["y"], np.zeros(len(co[tgt]["y"]))])
        dom = np.concatenate([np.zeros(len(co["KPMP"]["E"])),
                              np.ones(len(co[tgt]["E"]))]).astype(np.int64)
        lab = np.concatenate([np.ones(len(co["KPMP"]["E"])), np.zeros(len(co[tgt]["E"]))]) > 0
        s = StandardScaler().fit(X)
        Xs = s.transform(X).astype(np.float32)
        yz = ((y - y.mean()) / y.std()).astype(np.float32)
        Xte = s.transform(co[tgt]["E"]).astype(np.float32)
        for lam in [0.0, 0.1, 0.5]:
            pred = train_dann(Xs, yz, dom, lab, Xte, lam=lam, n_dom=2)
            met = metrics(co[tgt]["y"], pred, co[tgt]["sample"])
            rows.append(dict(target=tgt, variant="uda_dann", lam=lam, trained_on="KPMP", **met))
            print(f"[uda ] lam={lam} KPMP + unlabeled {tgt:10s} per-sample "
                  f"{met['spearman_per_sample_median']:+.3f}", flush=True)

    # ---- (b) semi-DANN: two labelled cohorts + unlabeled target (3 domain classes)
    for tgt in ["GSE250138", "GSE304669"]:
        src = [c for c in COHORTS if c != tgt]
        X = np.concatenate([co[c]["E"] for c in src] + [co[tgt]["E"]])
        y = np.concatenate([co[c]["y"] for c in src] + [np.zeros(len(co[tgt]["y"]))])
        dom = np.concatenate([np.full(len(co[c]["E"]), i) for i, c in enumerate(src)]
                             + [np.full(len(co[tgt]["E"]), 2)]).astype(np.int64)
        lab = np.concatenate([np.ones(len(co[c]["E"])) for c in src]
                             + [np.zeros(len(co[tgt]["E"]))]) > 0
        s = StandardScaler().fit(X)
        Xs = s.transform(X).astype(np.float32)
        yz = ((y - y.mean()) / y.std()).astype(np.float32)
        Xte = s.transform(co[tgt]["E"]).astype(np.float32)
        for lam in [0.0, 0.1, 0.5]:
            pred = train_dann(Xs, yz, dom, lab, Xte, lam=lam, n_dom=3)
            met = metrics(co[tgt]["y"], pred, co[tgt]["sample"])
            rows.append(dict(target=tgt, variant="semi_dann", lam=lam,
                             trained_on="+".join(src), **met))
            print(f"[semi] lam={lam} {'+'.join(src)} + unlabeled {tgt:10s} per-sample "
                  f"{met['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["target", "variant", "lam", "trained_on", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median",
                             "between_sample"]]
    df.to_csv(f"{OUT_T}/72a_uda_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    tg = ["GSE250138", "GSE304669"]
    variants = ["quantile_match", "uda_dann", "semi_dann"]
    w = 0.25
    for i, v in enumerate(variants):
        vals = []
        for j, t in enumerate(tg):
            sub = df[(df.target == t) & (df.variant == v)]
            vals.append(float(sub.spearman_per_sample_median.max()) if len(sub) else np.nan)
        ax.bar(np.arange(2) + (i - 1) * w, vals, width=w, color=CP["jama"][i], label=v)
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(2)); ax.set_xticklabels(tg)
    ax.set_ylabel("per-sample Spearman (target)")
    ax.set_title("72a — UDA with the unlabeled target (max over λ)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/72a_uda.pdf")
    fig.savefig(f"{OUT_P}/72a_uda.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
