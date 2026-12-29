#!/usr/bin/env python3
"""
79a_second_programme_transfer.py — generality: does the fixed recipe also read a SECOND
molecular programme (the 11-gene immune-infiltration signature)?

The whole study targets the 760-gene conserved injury programme. A reviewer will ask whether the
adaptation is a programme-specific trick or a general tool. Here the SAME fixed recipe is applied
unchanged to `score_immune` (UCell score of PTPRC, C1QA, C1QB, C1QC, CD14, LYZ, TYROBP, FCER1G,
CD74, AIF1, CTSS — already scored on all five cohorts in 56a/57a/61a/77a):

  zero-shot : the other-development-cohort pooled ridge; KPMP ridge is also reported for
              non-KPMP targets
  DAN       : d=256 adapter, λ=1.0, 5-seed ensemble. Development targets use the other two
              development cohorts as sources; GSE307817 uses all three development cohorts.
              Target features are unlabeled for the MMD in every case.
  reference : within-cohort leave-one-donor-out ridge (leave-one-block-out for GSE307817)

Targets: KPMP, GSE250138, GSE304669 (leave-one-cohort-out) and GSE307817 (external).

Outputs (prefix 79a_):
  Tables/79a_second_programme_summary.csv
  Tables/79a_second_programme_persample.csv
  Plots/79a_second_programme.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch, GPU). Seeds = 0..4.
Parallelism: not needed — the adapters train on the GPU.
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
COHORTS = ["KPMP", "GSE250138", "GSE304669", "GSE307817"]
DEV = COHORTS[:3]
ALPHAS = np.logspace(-1, 4, 11)
SEEDS = [0, 1, 2, 3, 4]
LAM = 1.0
D = 256
YCOL = "score_immune"


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title", YCOL]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    kpmp_donor = k.title.astype(str).str.split("/").str[0].str.strip()
    assert kpmp_donor.nunique() == 22
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k[YCOL].to_numpy(float), sample=k.gsm.astype(str).to_numpy(),
                       donor=kpmp_donor.to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    gs = pd.read_csv(f"{OUT_T}/57a_gse250138_spot_scores.csv")[["accession", "barcode", YCOL]]
    g = g.merge(gs, on=["accession", "barcode"], how="left")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g[YCOL].to_numpy(float), sample=g.accession.astype(str).to_numpy(),
                            donor=g.donor.astype(str).to_numpy() if "donor" in g
                            else g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    ts = pd.read_csv(f"{OUT_T}/61a_gse304669_spot_scores.csv")[["accession", "barcode", YCOL]]
    t = t.merge(ts, on=["accession", "barcode"], how="left")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t[YCOL].to_numpy(float), sample=t.accession.astype(str).to_numpy(),
                            donor=t.donor.astype(str).to_numpy())
    n = pd.read_csv(f"{OUT_T}/77b_gse307817_tile_index.csv")
    ns = pd.read_csv(f"{OUT_T}/77a_gse307817_spot_scores.csv")[["accession", "barcode", YCOL]]
    n = n.merge(ns, on=["accession", "barcode"], how="left")
    out["GSE307817"] = dict(E=np.load(f"{OBJ}/GSE307817/feats/phikon_raw.npy").astype(np.float32),
                            y=n[YCOL].to_numpy(float), sample=n.accession.astype(str).to_numpy(),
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
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                spearman_per_donor_median=round(float(np.median(per_d)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4)), per_s


def mmd_rbf(xs, xt, sigmas=(1.0, 2.0, 4.0, 8.0)):
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    return k(xs, xs).mean() + k(xt, xt).mean() - 2 * k(xs, xt).mean()


class Enc(nn.Module):
    def __init__(self, d_in, d=D):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f).squeeze(-1), f


def train_dan(Xs, ys, Xt, Xte, lam=LAM, d=D, epochs=30, bs=1024, lr=1e-3, seed=SEED):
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
    rows, ps_rows = [], []
    for tgt in COHORTS:
        src = [c for c in DEV if c != tgt] if tgt in DEV else DEV
        Xs_all = np.concatenate([co[c]["E"] for c in src])
        ys_all = np.concatenate([co[c]["y"] for c in src])
        s = StandardScaler().fit(Xs_all)
        Xs = s.transform(Xs_all).astype(np.float32)
        Xt = s.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
        yt, st, dn = co[tgt]["y"], co[tgt]["sample"], co[tgt]["donor"]

        def add(name, pred):
            met, per_s = metrics(pred, yt, st, dn)
            met.update(cohort=tgt, model=name)
            rows.append(met)
            for i, sv in enumerate(np.unique(st)):
                ps_rows.append(dict(cohort=tgt, model=name, sample=sv,
                                    spearman=round(float(per_s[i]), 4)))
            print(f"[79a] {tgt:10s} {name:18s} per-sample {met['spearman_per_sample_median']:+.3f}",
                  flush=True)

        # zero-shot: pooled ridge for every target; KPMP ridge only outside KPMP
        if tgt != "KPMP":
            k = co["KPMP"]
            sk = StandardScaler().fit(k["E"])
            rk = RidgeCV(alphas=ALPHAS).fit(sk.transform(k["E"]), k["y"])
            add("zero_shot_kpmp", rk.predict(sk.transform(co[tgt]["E"])))
        rp = RidgeCV(alphas=ALPHAS).fit(s.transform(Xs_all), ys_all)
        add("zero_shot_pooled", rp.predict(s.transform(co[tgt]["E"])))

        # the fixed DAN recipe
        P = np.stack([train_dan(Xs, yz, Xt, Xt, seed=sd) for sd in SEEDS])
        add("dan_d256_lam1.0_5seed_ens", P.mean(0))

        # within-cohort ceiling
        p = np.empty(len(yt))
        for b in np.unique(dn):
            tr, te = dn != b, dn == b
            sb = StandardScaler().fit(co[tgt]["E"][tr])
            mb = RidgeCV(alphas=ALPHAS).fit(sb.transform(co[tgt]["E"][tr]), yt[tr])
            p[te] = mb.predict(sb.transform(co[tgt]["E"][te]))
        add("within_LODO", p)

    df = pd.DataFrame(rows)[["cohort", "model", "spearman_pooled", "spearman_per_sample_median",
                             "spearman_per_donor_median", "auc_topquartile_median"]]
    df.to_csv(f"{OUT_T}/79a_second_programme_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/79a_second_programme_persample.csv", index=False)
    print("\n" + df.to_string(index=False))

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    order = ["zero_shot_pooled", "dan_d256_lam1.0_5seed_ens", "within_LODO"]
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    w = 0.25
    for i, m in enumerate(order):
        v = [float(df[(df.cohort == c) & (df.model == m)].spearman_per_sample_median.iloc[0])
             for c in COHORTS]
        ax.bar(np.arange(4) + (i - 1) * w, v, width=w, color=CP["jama"][i],
               label=m.replace("_lam1.0_5seed_ens", " (5-seed ens)"))
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(COHORTS)
    ax.set_ylabel("per-sample Spearman (median)")
    ax.set_title("79a — second programme (immune signature): zero-shot vs fixed DAN recipe")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/79a_second_programme.pdf")
    fig.savefig(f"{OUT_P}/79a_second_programme.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
