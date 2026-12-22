#!/usr/bin/env python3
"""
78b_claim_strength.py — how strong is the final evidence, statistically?

Reads the per-slide / per-section tables of the fixed recipe (76b, d=256, λ=1.0, 5-seed ensemble)
and of the external validation (77d, GSE307817) and computes, per cohort:

  * per-slide (per-section) Spearman: n, median, IQR, min, max, share > 0
  * binomial sign test (one-sided) of "all slides positive"
  * bootstrap 95 % CI of the median (10,000 resamples, seed 0)
  * GSE307817: paired Wilcoxon signed-rank of dan_d256 vs zero_shot_kpmp and vs zero_shot_pooled
    on the same 12 sections; share of sections above the pre-declared 0.35 bar

Outputs (prefix 78b_):
  Tables/78b_claim_strength.csv          per-cohort statistics
  Tables/78b_paired_validation.csv       GSE307817 paired model comparisons
  Plots/78b_claim_strength.{pdf,jpeg}    forest plot: per-cohort median + bootstrap CI
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: not needed — the bootstrap is vectorised (10,000 resamples over <= 23 values).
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
N_BOOT = 10_000


def boot_ci(v, n_boot=N_BOOT, seed=SEED):
    """Bootstrap 95 % CI of the median."""
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    m = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def describe(v):
    v = np.asarray(v, float)
    lo, hi = boot_ci(v)
    k = int((v > 0).sum())
    p_sign = stats.binomtest(k, len(v), 0.5, alternative="greater").pvalue
    return dict(n=len(v), median=round(float(np.median(v)), 4),
                q1=round(float(np.percentile(v, 25)), 4),
                q3=round(float(np.percentile(v, 75)), 4),
                min=round(float(v.min()), 4), max=round(float(v.max()), 4),
                n_positive=k, sign_p=f"{p_sign:.2e}",
                ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                n_ge_0_35=int((v >= 0.35).sum()))


def main():
    per_slide = pd.read_csv(f"{OUT_T}/76b_dan_wide_per_slide.csv")
    per_sec = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_persample.csv")

    rows = []
    for tgt, g in per_slide.groupby("target"):
        rows.append(dict(cohort=tgt, model="dan_d256_lam1.0_5seed_ens",
                         **describe(g.spearman.to_numpy())))
    v = per_sec[per_sec.model == "dan_d256"].spearman.to_numpy()
    rows.append(dict(cohort="GSE307817", model="dan_d256_lam1.0_5seed_ens", **describe(v)))
    for m in ["zero_shot_kpmp", "zero_shot_pooled", "within_LODO"]:
        vm = per_sec[per_sec.model == m].spearman.to_numpy()
        rows.append(dict(cohort="GSE307817", model=m, **describe(vm)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/78b_claim_strength.csv", index=False)
    print(df.to_string(index=False))

    # ---- paired comparisons on the 12 GSE307817 sections
    piv = per_sec.pivot(index="sample", columns="model", values="spearman")
    pr = []
    for a, b in [("dan_d256", "zero_shot_kpmp"), ("dan_d256", "zero_shot_pooled"),
                 ("dan_d256", "within_LODO")]:
        d = piv[a] - piv[b]
        w = stats.wilcoxon(piv[a], piv[b])
        pr.append(dict(comparison=f"{a} vs {b}", n=len(d),
                       median_diff=round(float(np.median(d)), 4),
                       n_positive=int((d > 0).sum()),
                       wilcoxon_p=f"{w.pvalue:.2e}"))
    pdf = pd.DataFrame(pr)
    pdf.to_csv(f"{OUT_T}/78b_paired_validation.csv", index=False)
    print("\n" + pdf.to_string(index=False))

    # ---- forest plot
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    sub = df[df.model == "dan_d256_lam1.0_5seed_ens"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(sub))
    ax.errorbar(sub["median"], y,
                xerr=[sub["median"] - sub.ci_lo, sub.ci_hi - sub["median"]],
                fmt="o", color=CP["jama"][3], capsize=3, lw=1.4, ms=5)
    ax.scatter(sub["min"], y, marker="|", color="0.5", s=40)
    ax.scatter(sub["max"], y, marker="|", color="0.5", s=40)
    ax.axvline(0.35, color="0.5", ls=":", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(sub.cohort)
    ax.set_xlabel("per-slide Spearman (median, bootstrap 95 % CI; ticks = min/max)")
    ax.set_title("78b — fixed recipe (DAN d=256, λ=1.0, 5-seed ensemble)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/78b_claim_strength.pdf")
    fig.savefig(f"{OUT_P}/78b_claim_strength.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print("\n[out] 78b_claim_strength.csv / 78b_paired_validation.csv / 78b_claim_strength.pdf")


if __name__ == "__main__":
    main()
