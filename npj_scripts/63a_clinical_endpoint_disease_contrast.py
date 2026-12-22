#!/usr/bin/env python3
"""
63a_clinical_endpoint_disease_contrast.py — the clinical endpoint: does the H&E readout of the
conserved programme reproduce the disease contrasts that the molecular score shows?

Motivation. The AI paper has no clinical endpoint yet, and npj Digital Medicine wants one. The
molecular (spot-level UCell) programme score already separates disease groups in KPMP
(`49e_kpmp_spatial_disease.csv`: DKD vs Reference +0.0445, permutation p 0.0082) and the Xenium
human-LN contrast (`49d_human_spatial_disease.csv`: SLE < ANCA < GBM, control lowest). The question
here is whether the **histology-predicted** score reproduces those contrasts out of donor — i.e.
whether the readout carries clinical information.

Design.
  * molecular score  : slide mean of `score_full_resid` (the 49e quantity, recomputed from 56a/57a/61a)
  * predicted score  : slide mean of the within-cohort LEAVE-ONE-DONOR-OUT Phikon ridge prediction
                       (the zero-shot model is known to fail — 57c / 61c — so the out-of-donor
                       within-cohort model is the honest clinical readout)
  * contrasts        : KPMP  DKD vs Reference · AKI vs Reference  (23 slides / 22 donors)
                       GSE250138  ANCA-GN vs control                (23 slides / 7 donors)
                       GSE304669  descriptive only                  (4 biopsies, 4 conditions)
  * statistics       : difference in group means, slide-level AUROC, Mann-Whitney p, and a
                       10,000-draw label-permutation p (slide level, seeded) — the 49e style.
                       Donor-level repeats for KPMP (donor mean of slide means; 10 DKD / 6 Ref /
                       6 AKI donors) so the inference is not slide-pseudo-replicated.

Outputs (prefix 63a_):
  Tables/63a_disease_contrast_molecular_vs_predicted.csv
  Tables/63a_slide_level_scores.csv
  Plots/63a_clinical_endpoint.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: per-donor LODO ridge fits under joblib (N_JOBS = 8).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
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
N_PERM = 10000


def _lodo_fold(X, y, donor, d):
    tr, te = donor != d, donor == d
    s = StandardScaler().fit(X[tr])
    m = RidgeCV(alphas=ALPHAS).fit(s.transform(X[tr]), y[tr])
    return te, m.predict(s.transform(X[te]))


def lodo_pred(X, y, donor):
    from joblib import Parallel, delayed
    folds = Parallel(n_jobs=N_JOBS)(delayed(_lodo_fold)(X, y, donor, d) for d in np.unique(donor))
    p = np.empty(len(y))
    for te, pr in folds:
        p[te] = pr
    return p


def load_cohorts():
    """slide-level tables: slide, donor, group, n_spots, y_mol, y_pred (LODO)."""
    out = {}

    # ---- KPMP (Reference / DKD / AKI)
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    k["slide"] = k["gsm"].astype(str)
    k["group"] = k["disease"].astype(str).str.replace("Diabetic Kidney Disease \\(DKD\\)", "DKD", regex=True) \
                                           .str.replace("Acute Kidney Injury \\(AKI\\)", "AKI", regex=True)
    Ek = np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32)
    k["y_mol"] = k.score_full_resid.to_numpy(float)
    k["y_pred"] = lodo_pred(Ek, k.y_mol.to_numpy(float), k.donor.to_numpy())
    out["KPMP"] = k[["slide", "donor", "group", "y_mol", "y_pred"]]

    # ---- GSE250138 (ANCA-GN vs control)
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    g["donor"] = g["sample"].str.split("_").str[0]
    g["slide"] = g["accession"].astype(str)
    g["group"] = np.where(g.donor == "CTRL1", "control", "ANCA")
    Eg = np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32)
    g["y_mol"] = g.score_full_resid.to_numpy(float)
    g["y_pred"] = lodo_pred(Eg, g.y_mol.to_numpy(float), g.donor.to_numpy())
    out["GSE250138"] = g[["slide", "donor", "group", "y_mol", "y_pred"]]

    # ---- GSE304669 (4 transplant conditions)
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    t["slide"] = t["accession"].astype(str)
    t["group"] = t["condition"].astype(str)
    Et = np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32)
    t["y_mol"] = t.score_full_resid.to_numpy(float)
    t["y_pred"] = lodo_pred(Et, t.y_mol.to_numpy(float), t.donor.to_numpy())
    out["GSE304669"] = t[["slide", "donor", "group", "y_mol", "y_pred"]]

    return out


def slide_level(df, by="slide"):
    return (df.groupby([by, "group", "donor"], as_index=False)
              .agg(y_mol=("y_mol", "mean"), y_pred=("y_pred", "mean"), n_spots=("y_mol", "size")))


def contrast(sub, group, ref, col, rng, n_perm=N_PERM):
    """Difference in means, AUROC, MWU p and a label-permutation p at the unit level."""
    v_g = sub.loc[sub.group == group, col].to_numpy(float)
    v_r = sub.loc[sub.group == ref, col].to_numpy(float)
    if len(v_g) == 0 or len(v_r) == 0:
        return None
    obs = v_g.mean() - v_r.mean()
    y = np.concatenate([np.ones(len(v_g)), np.zeros(len(v_r))])
    s = np.concatenate([v_g, v_r])
    # AUC in the direction "higher in group"
    auc = roc_auc_score(y, s)
    try:
        p_mwu = mannwhitneyu(v_g, v_r, alternative="two-sided").pvalue
    except ValueError:
        p_mwu = np.nan
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(s)
        if abs(perm[:len(v_g)].mean() - perm[len(v_g):].mean()) >= abs(obs):
            cnt += 1
    return dict(n_group=len(v_g), n_ref=len(v_r),
                mean_group=round(float(v_g.mean()), 4), mean_ref=round(float(v_r.mean()), 4),
                diff=round(float(obs), 4), auc=round(float(auc), 4),
                mwu_p=round(float(p_mwu), 4), perm_p=round((cnt + 1) / (n_perm + 1), 5))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    co = load_cohorts()

    sl = {c: slide_level(v) for c, v in co.items()}
    rows = []

    # ---- slide-level contrasts
    for c, contrasts in [("KPMP", [("DKD", "Reference"), ("AKI", "Reference")]),
                         ("GSE250138", [("ANCA", "control")])]:
        for grp, ref in contrasts:
            for col, tag in [("y_mol", "molecular"), ("y_pred", "predicted")]:
                r = contrast(sl[c], grp, ref, col, rng)
                if r:
                    rows.append(dict(cohort=c, unit="slide", contrast=f"{grp} vs {ref}",
                                     score=tag, **r))
                    print(f"[slide] {c:10s} {grp} vs {ref:9s} {tag:9s} diff {r['diff']:+.4f} "
                          f"AUC {r['auc']:.3f} perm p {r['perm_p']:.4f}", flush=True)

    # ---- donor-level repeats for KPMP (donor mean of slide means)
    don = (sl["KPMP"].groupby(["donor", "group"], as_index=False)
           .agg(y_mol=("y_mol", "mean"), y_pred=("y_pred", "mean")))
    for grp, ref in [("DKD", "Reference"), ("AKI", "Reference")]:
        for col, tag in [("y_mol", "molecular"), ("y_pred", "predicted")]:
            r = contrast(don, grp, ref, col, rng)
            if r:
                rows.append(dict(cohort="KPMP", unit="donor", contrast=f"{grp} vs {ref}",
                                 score=tag, **r))
                print(f"[donor] KPMP       {grp} vs {ref:9s} {tag:9s} diff {r['diff']:+.4f} "
                      f"AUC {r['auc']:.3f} perm p {r['perm_p']:.4f}", flush=True)

    # ---- descriptive for GSE304669 (4 biopsies, no test)
    desc = sl["GSE304669"].sort_values("y_mol")
    for _, rr in desc.iterrows():
        rows.append(dict(cohort="GSE304669", unit="biopsy", contrast=f"{rr.group} (descriptive)",
                         score="molecular", n_group=1, n_ref=np.nan,
                         mean_group=round(float(rr.y_mol), 4), mean_ref=np.nan, diff=np.nan,
                         auc=np.nan, mwu_p=np.nan, perm_p=np.nan))
        rows.append(dict(cohort="GSE304669", unit="biopsy", contrast=f"{rr.group} (descriptive)",
                         score="predicted", n_group=1, n_ref=np.nan,
                         mean_group=round(float(rr.y_pred), 4), mean_ref=np.nan, diff=np.nan,
                         auc=np.nan, mwu_p=np.nan, perm_p=np.nan))

    res = pd.DataFrame(rows)[["cohort", "unit", "contrast", "score", "n_group", "n_ref",
                              "mean_group", "mean_ref", "diff", "auc", "mwu_p", "perm_p"]]
    res.to_csv(f"{OUT_T}/63a_disease_contrast_molecular_vs_predicted.csv", index=False)

    # ---- slide-level table (for the figure / the record)
    outp = []
    for c, d in sl.items():
        d2 = d.copy()
        d2.insert(0, "cohort", c)
        outp.append(d2)
    sltab = pd.concat(outp, ignore_index=True)
    sltab.to_csv(f"{OUT_T}/63a_slide_level_scores.csv", index=False)

    # ---- how well do slide-level predictions track slide-level molecular means?
    print("\n[slide-level agreement]")
    for c, d in sl.items():
        r = spearmanr(d.y_mol, d.y_pred)
        print(f"  {c:10s} n={len(d):2d} slides  Spearman(mol, pred) = {r.statistic:+.3f} "
              f"(p={r.pvalue:.3g})", flush=True)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a, (c, pal) in zip(ax, [("KPMP", CP["jama"]), ("GSE250138", CP["jama"]),
                                ("GSE304669", CP["nature"])]):
        d = sl[c]
        groups = list(pd.unique(d.group))
        for i, gname in enumerate(groups):
            sub = d[d.group == gname]
            a.scatter(sub.y_mol, sub.y_pred, s=48, alpha=0.9,
                      color=pal[i % len(pal)], label=f"{gname} (n={len(sub)})", edgecolor="white",
                      linewidth=0.5)
        a.axhline(0, color="0.7", lw=0.6)
        a.axvline(0, color="0.7", lw=0.6)
        a.set_xlabel("molecular programme score (slide mean)")
        a.set_ylabel("Phikon prediction, LODO (slide mean)")
        a.set_title(c)
        a.legend(fontsize=6.5, frameon=False)
        rr = spearmanr(d.y_mol, d.y_pred)
        a.text(0.03, 0.95, f"between-slide rho = {rr.statistic:+.2f}",
               transform=a.transAxes, fontsize=7, va="top", color="0.3")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/63a_clinical_endpoint.pdf")
    fig.savefig(f"{OUT_P}/63a_clinical_endpoint.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + res.dropna(subset=["diff"]).to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
