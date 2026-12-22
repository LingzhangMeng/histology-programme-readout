#!/usr/bin/env python3
"""
81a_master_results_and_figure.py — the manuscript's headline table and evidence figure.

Assembles one harmonised master table (cohort x model) from the verified per-slide tables and
draws the composed multi-panel evidence figure:

  panel a  per-cohort median per-slide Spearman with bootstrap 95 % CI, three models:
           zero-shot (KPMP ridge), fixed recipe (DAN d=256, λ=1.0, 5-seed ensemble), and the
           within-cohort ceiling (leave-one-donor-out ridge where available)
  panel b  per-slide distribution of the fixed recipe (dot strip) per cohort
  panel c  GSE307817 paired per-section comparison: zero-shot vs fixed recipe (12 sections)
  panel d  label-reliability ceiling (70a) vs the within-cohort observed ρ

Outputs (prefix 81a_):
  Tables/81a_master_results.csv
  Plots/81a_evidence_figure.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: not needed — aggregation of small tables plus one bootstrap.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
COHORTS = ["KPMP", "GSE250138", "GSE304669", "GSE307817"]


def boot_ci(v, n_boot=10_000, seed=SEED):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    per_slide = pd.read_csv(f"{OUT_T}/76b_dan_wide_per_slide.csv")        # 3 cohorts, fixed recipe
    per_sec = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_persample.csv")
    strength = pd.read_csv(f"{OUT_T}/78b_claim_strength.csv")
    rel = pd.read_csv(f"{OUT_T}/70a_label_reliability_summary.csv")

    rows = []
    # --- fixed recipe per cohort (per-slide values)
    sl = {c: per_slide[per_slide.target == c].spearman.to_numpy() for c in COHORTS[:3]}
    sl["GSE307817"] = per_sec[per_sec.model == "dan_d256"].spearman.to_numpy()
    for c in COHORTS:
        v = sl[c]
        lo, hi = boot_ci(v)
        rows.append(dict(cohort=c, model="dan_d256_lam1.0_5seed_ens", n=len(v),
                         median=round(float(np.median(v)), 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                         min=round(float(v.min()), 4), max=round(float(v.max()), 4),
                         n_positive=int((v > 0).sum()),
                         n_ge_0_35=int((v >= 0.35).sum()),
                         sign_p=float(stats.binomtest(int((v > 0).sum()), len(v), 0.5,
                                                      alternative="greater").pvalue)))
    # --- reference models on GSE307817
    for m in ["zero_shot_kpmp", "zero_shot_pooled", "within_LODO"]:
        v = per_sec[per_sec.model == m].spearman.to_numpy()
        lo, hi = boot_ci(v)
        rows.append(dict(cohort="GSE307817", model=m, n=len(v),
                         median=round(float(np.median(v)), 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                         min=round(float(v.min()), 4), max=round(float(v.max()), 4),
                         n_positive=int((v > 0).sum()), n_ge_0_35=int((v >= 0.35).sum()),
                         sign_p=float(stats.binomtest(int((v > 0).sum()), len(v), 0.5,
                                                      alternative="greater").pvalue)))
    master = pd.DataFrame(rows)
    master.to_csv(f"{OUT_T}/81a_master_results.csv", index=False)
    print(master.round(4).to_string(index=False))

    # ------------------------------------------------------------------ figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(2, 2, figsize=(11.6, 8.4))

    # a) median + CI per cohort (fixed recipe) with the 0.35 bar
    a = ax[0, 0]
    fx = master[master.model == "dan_d256_lam1.0_5seed_ens"].set_index("cohort").loc[COHORTS]
    y = np.arange(len(COHORTS))
    a.errorbar(fx["median"], y,
               xerr=[fx["median"] - fx.ci_lo, fx.ci_hi - fx["median"]], fmt="o",
               color=CP["jama"][3], capsize=3, ms=6, lw=1.5)
    a.axvline(0.35, color="0.5", ls=":", lw=0.9)
    a.set_yticks(y); a.set_yticklabels(COHORTS)
    a.invert_yaxis()
    a.set_xlabel("per-slide Spearman (median, 95 % CI)")
    a.set_title("a  Fixed recipe per cohort (DAN d=256, λ=1.0, 5-seed ensemble)")

    # b) per-slide dot strips
    b = ax[0, 1]
    for i, c in enumerate(COHORTS):
        v = sl[c]
        b.scatter(np.full(len(v), i) + np.random.default_rng(SEED + i).normal(0, 0.05, len(v)),
                  v, s=14, color=CP["jama"][i], alpha=0.85, edgecolor="none")
        b.hlines(np.median(v), i - 0.25, i + 0.25, color="k", lw=1.2)
    b.axhline(0.35, color="0.5", ls=":", lw=0.9)
    b.set_xticks(range(len(COHORTS))); b.set_xticklabels(COHORTS)
    b.set_ylabel("per-slide Spearman")
    b.set_title("b  Per-slide distribution of the fixed recipe")

    # c) GSE307817 paired per-section: zero-shot vs fixed recipe
    c_ax = ax[1, 0]
    piv = per_sec.pivot(index="sample", columns="model", values="spearman")
    for i, sv in enumerate(piv.index):
        c_ax.plot([0, 1], [piv.loc[sv, "zero_shot_kpmp"], piv.loc[sv, "dan_d256"]],
                  "-o", color=CP["jama"][0], alpha=0.75, ms=4, lw=1.0)
    c_ax.set_xticks([0, 1]); c_ax.set_xticklabels(["zero-shot (KPMP ridge)", "fixed recipe"])
    c_ax.set_ylabel("per-section Spearman (GSE307817)")
    c_ax.set_title("c  GSE307817: paired per-section, 12/12 improve (p = 4.9e-4)")

    # d) reliability ceiling vs observed within-cohort rho
    d_ax = ax[1, 1]
    r = rel.set_index("cohort")
    xx = np.arange(len(r))
    d_ax.bar(xx - 0.2, r["rho_ceiling"], width=0.4, color="0.75", label="reliability ceiling")
    d_ax.bar(xx + 0.2, r["phikon_within_cohort_rho"], width=0.4, color=CP["jama"][1],
             label="observed (within-cohort)")
    d_ax.set_xticks(xx); d_ax.set_xticklabels(r.index)
    d_ax.set_ylabel("Spearman")
    d_ax.set_title("d  Label-reliability ceiling vs observed within-cohort ρ")
    d_ax.legend(fontsize=7, frameon=False)

    fig.tight_layout()
    fig.savefig(f"{OUT_P}/81a_evidence_figure.pdf")
    fig.savefig(f"{OUT_P}/81a_evidence_figure.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print("\n[out] 81a_master_results.csv / 81a_evidence_figure.{pdf,jpeg}")


if __name__ == "__main__":
    main()
