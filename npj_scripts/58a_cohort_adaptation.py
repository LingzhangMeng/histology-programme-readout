#!/usr/bin/env python3
"""
58a_cohort_adaptation.py — can the zero-shot drop (0.59 -> 0.20) be repaired?

Embedding-space adaptations on the cached Phikon embeddings (KPMP 25,851 x 768;
GSE250138 22,715 x 768) — no new images:

  1. baseline zero-shot (KPMP scaler + ridge)                     — reproduces 57c (0.20)
  2. per-cohort z-score   : z-score Ek and Eg with their OWN statistics
  3. CORAL                : align Eg covariance/mean to Ek (whitening + colouring, lambda-reg)
  4. per-slide z-score    : z-score within each of the 23 GSE250138 samples
  5. few-shot             : KPMP + k GSE250138 donors (leave-one-donor-out), k = 0..6

Outputs (prefix 58a_):
  Tables/58a_cohort_adaptation_summary.csv
  Tables/58a_fewshot.csv
  Plots/58a_cohort_adaptation.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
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

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
K_FEAT = f"{OBJ}/GSE183456/feats"
G_FEAT = f"{OBJ}/GSE250138/feats"
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
K_SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"
G_INDEX = f"{OUT_T}/57b_gse250138_tile_index.csv"

ALPHAS = np.logspace(-1, 4, 11)


def metrics(y, pred, sample, donor):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)]
    per_d = [spearmanr(y[donor == d], pred[donor == d]).statistic for d in np.unique(donor)]
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(per_sample_rho=round(float(np.median(per_s)), 4),
                per_donor_rho=round(float(np.median(per_d)), 4),
                auc_topq=round(float(np.median(aucs)), 4),
                pooled=round(float(spearmanr(y, pred).statistic), 4))


def coral(X, target_cov, target_mean, lam=1e-1):
    """Align X to the target covariance/mean (CORAL)."""
    mu = X.mean(0)
    C = np.cov((X - mu).T)
    C = C + lam * np.eye(C.shape[0])
    ev, V = np.linalg.eigh(C)
    ev = np.maximum(ev, 1e-8)
    W = V @ np.diag(ev ** -0.5) @ V.T
    ev2, V2 = np.linalg.eigh(target_cov + lam * np.eye(C.shape[0]))
    W2 = V2 @ np.diag(np.maximum(ev2, 1e-8) ** 0.5) @ V2.T
    return (X - mu) @ W @ W2 + target_mean


def main():
    t0 = time.time()
    k = pd.read_csv(K_INDEX)
    ks = pd.read_csv(K_SCORES)[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    yk = k.score_full_resid.to_numpy(float)
    dk = k.donor.to_numpy()

    g = pd.read_csv(G_INDEX)
    g["donor"] = g["sample"].str.split("_").str[0]
    yg = g.score_full_resid.to_numpy(float)
    dg = g.donor.to_numpy()
    sg = g.accession.to_numpy()

    Ek = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    Eg = np.load(os.path.join(G_FEAT, "phikon_raw.npy")).astype(np.float32)
    print(f"[in] KPMP {Ek.shape} | GSE250138 {Eg.shape} | donors k={len(np.unique(dk))} g={len(np.unique(dg))}", flush=True)

    rows = []

    # 1. baseline zero-shot
    sc = StandardScaler().fit(Ek)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek), yk)
    pred = m.predict(sc.transform(Eg))
    met = metrics(yg, pred, sg, dg)
    met.update(method="zero_shot_baseline")
    rows.append(met)
    print(f"[0 baseline      ] sample {met['per_sample_rho']:+.3f} donor {met['per_donor_rho']:+.3f} AUC {met['auc_topq']:.3f}", flush=True)

    # 2. per-cohort z-score
    Ek_z = StandardScaler().fit_transform(Ek)
    Eg_z = StandardScaler().fit_transform(Eg)
    m2 = RidgeCV(alphas=ALPHAS).fit(Ek_z, yk)
    pred = m2.predict(Eg_z)
    met = metrics(yg, pred, sg, dg)
    met.update(method="cohort_zscore")
    rows.append(met)
    print(f"[1 cohort z-score ] sample {met['per_sample_rho']:+.3f} donor {met['per_donor_rho']:+.3f} AUC {met['auc_topq']:.3f}", flush=True)

    # 3. CORAL
    mu_k, mu_g = Ek.mean(0), Eg.mean(0)
    Ekz = Ek - mu_k
    Sk = (Ekz.T @ Ekz) / len(Ek)
    Eg_c = coral(Eg.astype(np.float64), Sk, mu_k)
    sc3 = StandardScaler().fit(Ek)
    m3 = RidgeCV(alphas=ALPHAS).fit(sc3.transform(Ek), yk)
    pred = m3.predict(StandardScaler().fit(Ek).transform(Eg_c))
    met = metrics(yg, pred, sg, dg)
    met.update(method="coral")
    rows.append(met)
    print(f"[2 CORAL         ] sample {met['per_sample_rho']:+.3f} donor {met['per_donor_rho']:+.3f} AUC {met['auc_topq']:.3f}", flush=True)

    # 4. per-slide z-score
    Eg_sz = Eg.copy()
    for s in np.unique(sg):
        msk = sg == s
        Eg_sz[msk] = StandardScaler().fit_transform(Eg[msk])
    pred = m.predict(Eg_sz)
    met = metrics(yg, pred, sg, dg)
    met.update(method="slide_zscore")
    rows.append(met)
    print(f"[3 slide z-score ] sample {met['per_sample_rho']:+.3f} donor {met['per_donor_rho']:+.3f} AUC {met['auc_topq']:.3f}", flush=True)

    # 5. few-shot: KPMP + k GSE250138 donors (leave-one-donor-out)
    rng = np.random.default_rng(SEED)
    alpha0 = float(m.alpha_)
    donors = list(np.unique(dg))
    fs = []
    for kk in [0, 1, 2, 3, 4, 5, 6]:
        per_s_all = []
        for d in donors:
            others = [x for x in donors if x != d]
            reps = 1 if kk in (0, 6) else 3
            for r in range(reps):
                sel = list(rng.choice(others, size=kk, replace=False)) if kk > 0 else []
                msk = np.isin(dg, sel)
                Xtr = np.concatenate([Ek, Eg[msk]]) if kk else Ek
                ytr = np.concatenate([yk, yg[msk]]) if kk else yk
                s2 = StandardScaler().fit(Xtr)
                mm = Ridge(alpha=alpha0).fit(s2.transform(Xtr), ytr)
                te = dg == d
                p = mm.predict(s2.transform(Eg[te]))
                for s in np.unique(sg[te]):
                    mm2 = sg[te] == s
                    per_s_all.append(spearmanr(yg[te][mm2], p[mm2]).statistic)
        fs.append(dict(k_donors=kk, n_scores=len(per_s_all),
                       per_sample_rho_median=round(float(np.median(per_s_all)), 4),
                       per_sample_rho_mean=round(float(np.mean(per_s_all)), 4)))
        print(f"[fewshot k={kk}] per-sample median {np.median(per_s_all):+.3f} (n={len(per_s_all)})", flush=True)

    out = pd.DataFrame(rows)[["method", "per_sample_rho", "per_donor_rho", "auc_topq", "pooled"]]
    out.to_csv(f"{OUT_T}/58a_cohort_adaptation_summary.csv", index=False)
    fsd = pd.DataFrame(fs)
    fsd.to_csv(f"{OUT_T}/58a_fewshot.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    names = list(out.method)
    ax[0].bar(range(len(out)), out.per_sample_rho, color="#4c72b0")
    ax[0].set_xticks(range(len(out)))
    ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax[0].set_ylabel("median per-sample Spearman")
    ax[0].set_title("a  embedding-space adaptation")
    ax[1].plot(fsd.k_donors, fsd.per_sample_rho_median, marker="o")
    ax[1].axhline(0.200, color="r", ls="--", lw=0.8, label="zero-shot (k=0)")
    ax[1].axhline(0.591, color="0.4", ls=":", lw=0.8, label="within-cohort LODO")
    ax[1].set_xlabel("GSE250138 donors added to the training set")
    ax[1].set_ylabel("median per-sample Spearman (held-out donor)")
    ax[1].set_title("b  few-shot adaptation")
    ax[1].legend(fontsize=6)
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/58a_cohort_adaptation.pdf")
    fig.savefig(f"{OUT_P}/58a_cohort_adaptation.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[out]\n{out.to_string(index=False)}\n{fsd.to_string(index=False)}")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
