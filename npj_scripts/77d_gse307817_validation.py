#!/usr/bin/env python3
"""
77d_gse307817_validation.py — EXTERNAL VALIDATION of the fixed DAN recipe on a cohort that has
never been used: GSE307817 (human kidney Visium FFPE, 12 sections / 5 blocks).

Reference points, all on the same new cohort:
  * zero_shot_kpmp   : StandardScaler + RidgeCV fitted on all KPMP spots (the canonical
                       zero-shot baseline used throughout 57c/61c/60c)
  * zero_shot_pooled : the same ridge fitted on KPMP + GSE250138 + GSE304669 pooled
  * dan_d128         : the 74a adapter width (hidden 128), λ=1.0, 5-seed ensemble
  * dan_d256         : THE FIXED RECIPE from 76b (hidden 256, λ=1.0, 5-seed ensemble), source =
                       the three known cohorts pooled, target = GSE307817 (unlabeled for the MMD)
  * within_LODO      : leave-one-donor-out ridge inside GSE307817 (the cohort's own ceiling)

Metrics: per-sample (per-section, n=12) Spearman median (the convention), per-block median,
pooled Spearman, AUC for top-quartile spots, between-sample correlation.

Outputs (prefix 77d_):
  Tables/77d_gse307817_validation_summary.csv
  Tables/77d_gse307817_validation_persample.csv
  Plots/77d_gse307817_validation.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch, GPU). Seeds = 0..4.
Parallelism: not needed — the adapters train on the GPU.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, Ridge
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
NEW = "GSE307817"
COHORTS = ["KPMP", "GSE250138", "GSE304669"] + [NEW]
ALPHAS = np.logspace(-1, 4, 11)
SEEDS = [0, 1, 2, 3, 4]
LAM = 1.0
WIDTHS = [128, 256]


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy(), donor=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy(),
                            donor=g.donor.astype(str).to_numpy() if "donor" in g else
                            g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy(),
                            donor=t.donor.astype(str).to_numpy())
    n = pd.read_csv(f"{OUT_T}/77b_gse307817_tile_index.csv")
    out[NEW] = dict(E=np.load(f"{OBJ}/GSE307817/feats/phikon_raw.npy").astype(np.float32),
                    y=n.score_full_resid.to_numpy(float),
                    sample=n.accession.astype(str).to_numpy(),
                    donor=n.donor.astype(str).to_numpy())
    return out


def metrics(pred, y, sample, donor):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic
             for s in np.unique(sample) if len(np.unique(y[sample == s])) > 1]
    per_d = [spearmanr(y[donor == d], pred[donor == d]).statistic for d in np.unique(donor)]
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                spearman_per_donor_median=round(float(np.median(per_d)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4)), per_s, per_d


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
    tgt = co[NEW]
    yt, st, dn = tgt["y"], tgt["sample"], tgt["donor"]

    Xs_all = np.concatenate([co[c]["E"] for c in COHORTS[:-1]])
    ys_all = np.concatenate([co[c]["y"] for c in COHORTS[:-1]])
    s = StandardScaler().fit(Xs_all)
    Xs = s.transform(Xs_all).astype(np.float32)
    Xt = s.transform(tgt["E"]).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)

    rows, ps_rows = [], []

    def add(name, pred):
        met, per_s, per_d = metrics(pred, yt, st, dn)
        met["model"] = name
        rows.append(met)
        for i, sv in enumerate(np.unique(st)):
            ps_rows.append(dict(model=name, sample=sv, spearman=round(float(per_s[i]), 4)))
        print(f"[{name:20s}] pooled={met['spearman_pooled']:+.3f} "
              f"per-sample={met['spearman_per_sample_median']:+.3f} "
              f"per-donor={met['spearman_per_donor_median']:+.3f} "
              f"AUC={met['auc_topquartile_median']:.3f} "
              f"between={met['between_sample']:+.3f}", flush=True)

    # ---- zero-shot: KPMP ridge (canonical) and the 3-cohort pooled ridge
    sc_k = StandardScaler().fit(co["KPMP"]["E"])
    rk = RidgeCV(alphas=ALPHAS).fit(sc_k.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    add("zero_shot_kpmp", rk.predict(sc_k.transform(tgt["E"])))
    rp = RidgeCV(alphas=ALPHAS).fit(s.transform(Xs_all), ys_all)
    add("zero_shot_pooled", rp.predict(s.transform(tgt["E"])))

    # ---- the fixed DAN recipe (d=256) and the previous width (d=128)
    for d in WIDTHS:
        P = np.stack([train_dan(Xs, yz, Xt, Xt, lam=LAM, d=d, seed=sd) for sd in SEEDS])
        indiv = [metrics(P[i], yt, st, dn)[0]["spearman_per_sample_median"] for i in range(len(SEEDS))]
        add(f"dan_d{d}", P.mean(0))
        print(f"    (d={d} individual seeds: {np.mean(indiv):+.3f} ± {np.std(indiv):.3f})", flush=True)

    # ---- within-cohort ceiling: leave-one-block-out ridge inside GSE307817
    p = np.empty(len(yt))
    for b in np.unique(dn):
        tr, te = dn != b, dn == b
        sb = StandardScaler().fit(tgt["E"][tr])
        mb = RidgeCV(alphas=ALPHAS).fit(sb.transform(tgt["E"][tr]), yt[tr])
        p[te] = mb.predict(sb.transform(tgt["E"][te]))
    add("within_LODO", p)

    df = pd.DataFrame(rows)[["model", "spearman_pooled", "spearman_per_sample_median",
                             "spearman_per_donor_median", "auc_topquartile_median",
                             "between_sample"]]
    df.to_csv(f"{OUT_T}/77d_gse307817_validation_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/77d_gse307817_validation_persample.csv", index=False)
    print("\n" + df.to_string(index=False))

    # ---- figure: per-section Spearman for the two key models + the summary bar panel
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    ps = pd.DataFrame(ps_rows)
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.3))
    for i, m in enumerate(["zero_shot_kpmp", "dan_d256"]):
        g = ps[ps.model == m].sort_values("spearman")
        ax[0].plot(range(len(g)), g.spearman.to_numpy(), "o-", color=CP["jama"][i], label=m,
                   ms=4)
    ax[0].axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax[0].set_xlabel("GSE307817 sections (sorted)")
    ax[0].set_ylabel("per-section Spearman")
    ax[0].set_title("77d — GSE307817 per-section Spearman")
    ax[0].legend(fontsize=7, frameon=False)

    vals = df.set_index("model").loc[["zero_shot_kpmp", "zero_shot_pooled", "dan_d128",
                                      "dan_d256", "within_LODO"], "spearman_per_sample_median"]
    ax[1].bar(range(len(vals)), vals.to_numpy(),
              color=[CP["jama"][0], CP["jama"][1], CP["jama"][2], CP["jama"][3], CP["jama"][4]])
    ax[1].axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax[1].set_xticks(range(len(vals)))
    ax[1].set_xticklabels(vals.index, rotation=25, ha="right", fontsize=7)
    ax[1].set_ylabel("per-section Spearman (median)")
    ax[1].set_title("77d — GSE307817: zero-shot vs fixed DAN recipe")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/77d_gse307817_validation.pdf")
    fig.savefig(f"{OUT_P}/77d_gse307817_validation.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
