#!/usr/bin/env python3
"""
90b_new_cohort_validation.py — the fixed DAN recipe on the four new cohorts (the 77d protocol).

For each new cohort (target, unlabelled for the MMD), with the SAME protocol as 77d:
  * zero_shot_kpmp    : StandardScaler + RidgeCV on all KPMP spots (canonical baseline);
  * zero_shot_pooled  : ridge on KPMP + GSE250138 + GSE304669 pooled;
  * dan_d256          : THE FIXED RECIPE (76b) — pooled source features, DAN hidden d=256,
                        lambda 1.0, 30 epochs, MSE + MK-MMD RBF(sigma 1,2,4,8), Adam 1e-3,
                        wd 1e-4, batch 1024, dropout 0.1, 5-seed prediction ensemble (0-4);
  * within_LODO       : leave-one-donor-out ridge inside the new cohort (its own ceiling).

Targets: GSE273978 and GSE308511 (mouse), GSE206306 (human, papilla), GSE300895 (human, HD
pseudo-spots). Metric convention = per-sample Spearman median (the pre-declared 0.35 bar).

Outputs (prefix 90b_):
  npj_tables/90b_new_cohort_validation_summary.csv     (one row per model x cohort)
  npj_tables/90b_new_cohort_validation_persample.csv   (per model x cohort x sample)
Env : /home/meng/envs/spatial/bin/python (torch, GPU). Seeds = 0..4.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
DEV = ["KPMP", "GSE250138", "GSE304669"]
TARGETS = ["GSE273978", "GSE308511", "GSE206306", "GSE300895"]
ALPHAS = np.logspace(-1, 4, 11)
SEEDS = [0, 1, 2, 3, 4]
LAM, WIDTH = 1.0, 256


def load_dev():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy(),
                       donor=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(
        E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
        y=g.score_full_resid.to_numpy(float), sample=g.accession.astype(str).to_numpy(),
        donor=g.donor.astype(str).to_numpy() if "donor" in g else g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy(),
                            donor=t.donor.astype(str).to_numpy())
    return out


def load_target(cohort, idx):
    df = idx[idx.cohort == cohort].reset_index(drop=True)
    return dict(E=np.load(f"{OBJ}/{cohort}/feats/phikon_raw.npy").astype(np.float32),
                y=df.score_full_resid.to_numpy(float),
                sample=df.accession.astype(str).to_numpy(),
                donor=df.donor.astype(str).replace("NA", "").to_numpy())


def metrics(pred, y, sample, donor):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic
             for s in np.unique(sample) if len(np.unique(y[sample == s])) > 1]
    ok = donor != ""
    per_d = [spearmanr(y[donor == d], pred[donor == d]).statistic
             for d in np.unique(donor[ok])]
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.nanmedian(per_s)), 4),
                spearman_per_donor_median=(round(float(np.nanmedian(per_d)), 4) if per_d else np.nan),
                n_samples=int(len(np.unique(sample))),
                n_donors=(int(len(np.unique(donor[ok]))) if ok.any() else 0),
                auc_topquartile_median=round(float(np.nanmedian(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4)), per_s


def mmd_rbf(xs, xt, sigmas=(1.0, 2.0, 4.0, 8.0)):
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    return k(xs, xs).mean() + k(xt, xt).mean() - 2 * k(xs, xt).mean()


class Enc(nn.Module):
    def __init__(self, d_in, d=WIDTH):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f).squeeze(-1), f


def train_dan(Xs, ys, Xt, Xte, lam=LAM, d=WIDTH, epochs=30, bs=1024, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Enc(Xs.shape[1], d).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xs_t = torch.tensor(Xs, device=dev)
    ys_t = torch.tensor(ys, device=dev)
    Xt_t = torch.tensor(Xt, device=dev)
    ns, nt = len(Xs), len(Xt)
    for _ in range(epochs):
        net.train()
        ps = torch.randperm(ns, device=dev)
        for i in range(0, ns, bs):
            ib = ps[i:i + bs]
            jb = torch.randint(0, nt, (min(bs, nt),), device=dev)
            py, fs = net(Xs_t[ib])
            _, ft = net(Xt_t[jb])
            loss = nn.functional.mse_loss(py, ys_t[ib]) + lam * mmd_rbf(fs, ft)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


def main():
    t0 = time.time()
    idx = pd.read_csv(f"{OUT_T}/89a_new_cohorts_tile_index.csv")
    dev = load_dev()

    Xs_all = np.concatenate([dev[c]["E"] for c in DEV])
    ys_all = np.concatenate([dev[c]["y"] for c in DEV])
    sc = StandardScaler().fit(Xs_all)
    Xs = sc.transform(Xs_all).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)

    sc_k = StandardScaler().fit(dev["KPMP"]["E"])
    ridge_k = RidgeCV(alphas=ALPHAS).fit(sc_k.transform(dev["KPMP"]["E"]), dev["KPMP"]["y"])
    ridge_p = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xs_all), ys_all)
    print(f"[src] {len(Xs)} pooled source spots; zero-shot ridges fitted ({time.time() - t0:.0f}s)",
          flush=True)

    rows, ps_rows = [], []
    for cohort in TARGETS:
        tg = load_target(cohort, idx)
        Xt = sc.transform(tg["E"]).astype(np.float32)
        y, s, d = tg["y"], tg["sample"], tg["donor"]

        def add(name, pred, sub=None):
            yy, ss, dd = (y, s, d) if sub is None else (y[sub], s[sub], d[sub])
            met, per_s = metrics(pred, yy, ss, dd)
            met.update(cohort=cohort, model=name)
            rows.append(met)
            for i, sv in enumerate(np.unique(s)):
                ps_rows.append(dict(cohort=cohort, model=name, sample=sv,
                                    spearman=round(float(per_s[i]), 4)))
            print(f"[{cohort} {name:16s}] per-sample={met['spearman_per_sample_median']:+.3f} "
                  f"pooled={met['spearman_pooled']:+.3f} AUC={met['auc_topquartile_median']:.3f} "
                  f"n_s={met['n_samples']} n_d={met['n_donors']}", flush=True)

        add("zero_shot_kpmp", ridge_k.predict(sc_k.transform(tg["E"])))
        add("zero_shot_pooled", ridge_p.predict(sc.transform(tg["E"])))

        P = np.stack([train_dan(Xs, yz, Xt, Xt, seed=sd) for sd in SEEDS])
        indiv = [metrics(P[i], y, s, d)[0]["spearman_per_sample_median"] for i in range(len(SEEDS))]
        add("dan_d256", P.mean(0))
        print(f"    (seeds: {np.mean(indiv):+.3f} ± {np.std(indiv):.3f}; "
              f"{time.time() - t0:.0f}s)", flush=True)

        if len(np.unique(d[d != ""])) >= 2:                       # within-cohort LODO ceiling
            keep = d != ""
            p = np.empty(int(keep.sum()))
            yk, sk, dk = y[keep], s[keep], d[keep]
            Ek = tg["E"][keep]
            for b in np.unique(dk):
                tr, te = dk != b, dk == b
                sb = StandardScaler().fit(Ek[tr])
                mb = RidgeCV(alphas=ALPHAS).fit(sb.transform(Ek[tr]), yk[tr])
                p[te] = mb.predict(sb.transform(Ek[te]))
            met, per_s = metrics(p, yk, sk, dk)
            met.update(cohort=cohort, model="within_LODO")
            rows.append(met)
            for i, sv in enumerate(np.unique(sk)):
                ps_rows.append(dict(cohort=cohort, model="within_LODO", sample=sv,
                                    spearman=round(float(per_s[i]), 4)))
            print(f"[{cohort} {'within_LODO':16s}] "
                  f"per-sample={met['spearman_per_sample_median']:+.3f} "
                  f"pooled={met['spearman_pooled']:+.3f} "
                  f"AUC={met['auc_topquartile_median']:.3f}", flush=True)

    df = pd.DataFrame(rows)[["cohort", "model", "n_samples", "n_donors", "spearman_pooled",
                             "spearman_per_sample_median", "spearman_per_donor_median",
                             "auc_topquartile_median", "between_sample"]]
    df.to_csv(f"{OUT_T}/90b_new_cohort_validation_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/90b_new_cohort_validation_persample.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
