#!/usr/bin/env python3
"""
64a_multicohort_train.py — can a SHARED direction learned from two cohorts transfer to a third?

The zero-shot transfer fails (57c: KPMP->GSE250138 0.200; 61c: KPMP->GSE304669 -0.002) and the
learned ridge direction is essentially orthogonal across cohorts (61d: |cos| <= 0.02 in standardized
space, vs a 0.17 split-half reproducibility within KPMP). The standard fix in computational
pathology (multi-site training) has never been tested here: pool the OTHER cohorts and predict the
held-out one — leave-one-COHORT-out.

Variants (all on the cached Phikon embeddings, 768-d, per-spot programme score = score_full_resid):
  zeroshot   : KPMP only -> target                       (the known baseline, reproduced)
  pool_raw   : other two cohorts concatenated, StandardScaler on the pool -> RidgeCV -> target
  pool_z     : each cohort z-scored separately, then concatenated -> RidgeCV -> target (z-scored)
  pool_dummy : other two cohorts concatenated + cohort dummy columns -> RidgeCV -> target

Reported per target: per-sample Spearman (median), AUC top-quartile, between-sample Spearman.
Reference rows: within-cohort LODO ceilings (56f / 57c / 61c).

Outputs (prefix 64a_):
  Tables/64a_multicohort_transfer_summary.csv
  Plots/64a_multicohort_transfer.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: not needed - 12 RidgeCV fits on cached arrays (19 s total); BLAS threads do the work.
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
N_JOBS = min(8, os.cpu_count() or 1)

COHORTS = ["KPMP", "GSE250138", "GSE304669"]
LODO_CEILING = {"KPMP": 0.4994, "GSE250138": 0.5909, "GSE304669": 0.3983}


def load():
    """Per-cohort (E, y, sample, donor) from the cached feature files + the tile indexes."""
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy(),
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
                            donor=t.donor.astype(str).to_numpy())
    return out


def metrics(y, pred, sample):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
             if len(np.unique(y[sample == s])) > 1]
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
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4))


def zscore_within(E, sample):
    out = E.copy()
    for s in np.unique(sample):
        m = sample == s
        out[m] = StandardScaler().fit_transform(E[m])
    return out


def main():
    t0 = time.time()
    co = load()
    for c in COHORTS:
        print(f"[in] {c:10s} {co[c]['E'].shape} spots, {len(np.unique(co[c]['sample']))} slides", flush=True)

    rows = []

    # ---- zero-shot reference (KPMP only), reproduced here
    sc = StandardScaler().fit(co["KPMP"]["E"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    for c in COHORTS[1:]:
        pred = m.predict(sc.transform(co[c]["E"]))
        rows.append(dict(target=c, trained_on="KPMP", variant="zeroshot",
                         **metrics(co[c]["y"], pred, co[c]["sample"])))
        print(f"[zs  ] KPMP -> {c:10s} per-sample {rows[-1]['spearman_per_sample_median']:+.3f}",
              flush=True)

    # ---- leave-one-cohort-out: train on the other two
    for target in COHORTS:
        train = [c for c in COHORTS if c != target]
        Etr = np.concatenate([co[c]["E"] for c in train])
        ytr = np.concatenate([co[c]["y"] for c in train])
        Ete, yte, ste = co[target]["E"], co[target]["y"], co[target]["sample"]

        # 1. pool_raw
        sc1 = StandardScaler().fit(Etr)
        m1 = RidgeCV(alphas=ALPHAS).fit(sc1.transform(Etr), ytr)
        rows.append(dict(target=target, trained_on="+".join(train), variant="pool_raw",
                         **metrics(yte, m1.predict(sc1.transform(Ete)), ste)))
        print(f"[pool] {'+'.join(train):20s} -> {target:10s} per-sample "
              f"{rows[-1]['spearman_per_sample_median']:+.3f}", flush=True)

        # 2. pool_z (per-cohort z-scored features)
        Etr_s = np.concatenate([zscore_within(co[c]["E"], co[c]["sample"]) for c in train])
        Ete_s = zscore_within(Ete, ste)
        sc2 = StandardScaler().fit(Etr_s)
        m2 = RidgeCV(alphas=ALPHAS).fit(sc2.transform(Etr_s), ytr)
        rows.append(dict(target=target, trained_on="+".join(train), variant="pool_z",
                         **metrics(yte, m2.predict(sc2.transform(Ete_s)), ste)))
        print(f"[pz  ] {'+'.join(train):20s} -> {target:10s} per-sample "
              f"{rows[-1]['spearman_per_sample_median']:+.3f}", flush=True)

        # 3. pool_dummy (cohort dummy columns, added before scaling)
        def dummies(E, code, n):
            d = np.zeros((len(E), n), np.float32)
            d[:, code] = 1.0
            return np.hstack([E, d])

        n_tr = len(train)
        Xtr = np.concatenate([dummies(co[c]["E"], i, n_tr + 1) for i, c in enumerate(train)])
        Xte = dummies(Ete, 0, n_tr + 1)      # target gets the reference (all-zero) coding
        sc3 = StandardScaler().fit(Xtr)
        m3 = RidgeCV(alphas=ALPHAS).fit(sc3.transform(Xtr), ytr)
        rows.append(dict(target=target, trained_on="+".join(train), variant="pool_dummy",
                         **metrics(yte, m3.predict(sc3.transform(Xte)), ste)))
        print(f"[pdm ] {'+'.join(train):20s} -> {target:10s} per-sample "
              f"{rows[-1]['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["target", "trained_on", "variant", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median",
                             "between_sample"]]
    df["within_cohort_LODO_ceiling"] = df.target.map(LODO_CEILING)
    df.to_csv(f"{OUT_T}/64a_multicohort_transfer_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    variants = ["zeroshot", "pool_raw", "pool_z", "pool_dummy"]
    cols = [CP["jama"][0], CP["jama"][1], CP["jama"][2], CP["jama"][4]]
    w = 0.2
    for i, v in enumerate(variants):
        vals, xs = [], []
        for j, c in enumerate(COHORTS[1:]):
            sub = df[(df.target == c) & (df.variant == v)]
            if len(sub):
                vals.append(float(sub.spearman_per_sample_median.iloc[0]))
                xs.append(j + (i - 1.5) * w)
        ax.bar(xs, vals, width=w, color=cols[i], label=v)
    for j, c in enumerate(COHORTS[1:]):
        ax.hlines(LODO_CEILING[c], j - 0.42, j + 0.42, color="0.4", ls="--", lw=1)
        ax.text(j + 0.44, LODO_CEILING[c], f"LODO {LODO_CEILING[c]:.2f}", fontsize=6.5, color="0.3")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(COHORTS) - 1))
    ax.set_xticklabels(COHORTS[1:])
    ax.set_ylabel("per-sample Spearman")
    ax.set_title("leave-one-cohort-out training vs zero-shot")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/64a_multicohort_transfer.pdf")
    fig.savefig(f"{OUT_P}/64a_multicohort_transfer.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
