#!/usr/bin/env python3
"""
91a_new_cohorts_figure.py — Supplementary boundary figure: the fixed recipe on three later human
cohorts (GSE206306/GSE300895 from 88c-90b and 13 image-paired GSE211785 donors from 98d).

Every number drawn comes from an npj_tables CSV — nothing is literal except the pre-declared
0.35 pass bar:

  * 90b_new_cohort_validation_summary.csv   cohort x model medians (per-sample Spearman)
  * 90b_new_cohort_validation_persample.csv per-sample values
  * 84a_new_cohort_donor_structure.csv      units / donors / nesting labels

Panels
  a  per-sample Spearman for the four models, one lane per model inside each cohort, median bar
     drawn, 0.35 pass bar dotted. Pass = median >= 0.35.
  b  the fixed recipe against an empirical within-deposit reference per cohort (filled =
     frozen-recipe median, open = leave-one-donor-out ridge). GSE206306's 0.253 donor-fold value is
     not a clean capture-unit reference because a mixed-donor unit can cross folds.

Outputs (prefix 91a_):
  npj_plots/91a_new_cohorts.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (matplotlib only; no GPU).
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from fig_common import (OUT_T, M_ZERO, M_POOL, M_FIX, M_CEIL, bar_line, journal_style,  # noqa: E402
                        nice_axes, panel, qa)

OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
COHORTS = ["GSE206306", "GSE300895", "GSE211785"]
def fmt3(v):
    """Half-up 3-dp string on the stored 4-dp value (same rule as 84c: 0.0715 -> 0.072)."""
    return str(Decimal(str(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


MODELS = [("zero_shot_kpmp", "zero-shot (KPMP)", M_ZERO),
          ("zero_shot_pooled", "zero-shot (pooled)", M_POOL),
          ("dan_d256", "fixed recipe", M_FIX),
          ("within_LODO", "within reference", M_CEIL)]


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"],
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    summ = pd.read_csv(f"{OUT_T}/90b_new_cohort_validation_summary.csv")
    ps = pd.read_csv(f"{OUT_T}/90b_new_cohort_validation_persample.csv")
    st = pd.read_csv(f"{OUT_T}/84a_new_cohort_donor_structure.csv").set_index("cohort")
    new_summary = pd.read_csv(f"{OUT_T}/98d_gse211785_validation_summary.csv")
    new_summary["cohort"] = "GSE211785"
    new_summary["model"] = new_summary.model.replace({
        "dan_fixed_d256_lam1": "dan_d256"})
    new_summary = new_summary[new_summary.model.isin([m for m, _, _ in MODELS])]
    summ = pd.concat([summ, new_summary], ignore_index=True, sort=False)
    new_predictions = pd.read_csv(f"{OUT_T}/98d_gse211785_predictions.csv")
    new_predictions["model"] = new_predictions.model.replace({
        "dan_fixed_d256_lam1": "dan_d256"})
    new_predictions = new_predictions[new_predictions.model.isin([m for m, _, _ in MODELS])]
    new_ps = (new_predictions.groupby(["model", "sample"])
              .apply(lambda x: spearmanr(x.score_full_resid, x.prediction).statistic,
                     include_groups=False).rename("spearman").reset_index())
    new_ps["cohort"] = "GSE211785"
    ps = pd.concat([ps, new_ps], ignore_index=True, sort=False)
    ps = ps[ps.cohort.isin(COHORTS)].copy()
    summ = summ[summ.cohort.isin(COHORTS)].copy()
    st.loc["GSE211785"] = [35130, 13, 13, 0, 0, True]

    # inspect-then-save: print what goes into the figure first
    piv = summ.pivot_table(index="cohort", columns="model",
                           values="spearman_per_sample_median").loc[COHORTS]
    print(piv.round(4).to_string())
    assert set(COHORTS) == set(ps.cohort), "per-sample table does not cover the three human cohorts"
    n_ps = ps.groupby(["cohort", "model"]).size().unstack().loc[COHORTS]
    print("\n" + n_ps.to_string())

    journal_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]

    # ---- panel a: per-sample values, four lanes per cohort -------------------
    w = 0.19
    for i, c in enumerate(COHORTS):
        for j, (m, _, col) in enumerate(MODELS):
            v = ps[(ps.cohort == c) & (ps.model == m)].spearman.to_numpy()
            x = i + (j - 1.5) * w
            jit = np.linspace(-0.05, 0.05, len(v)) if len(v) > 1 else np.zeros(1)
            ax.scatter(np.full(len(v), x) + jit, v, s=6, color=col, edgecolor="none", zorder=3,
                       label=("" if i else MODELS[j][1]))
            ax.plot([x - w * 0.42, x + w * 0.42], [np.median(v)] * 2, color=col, lw=1.1, zorder=4)
    bar_line(ax, label="0.35 bar")
    def sample_label(c):
        return {"GSE206306": "Papilla", "GSE300895": "NS-HD", "GSE211785": "FFPE"}[c]

    ax.set_xticks(range(len(COHORTS)))
    ax.set_xticklabels([sample_label(c) for c in COHORTS], fontsize=5.0)
    ax.set_ylabel("per-sample Spearman (programme score)")
    ax.set_xlim(-0.5, len(COHORTS) - 0.5)
    ax.set_ylim(-0.6, 1.0)
    nice_axes(ax)
    panel(ax, "a", x=-0.09)
    ax.legend(loc="lower left", ncol=2, fontsize=6, frameon=False, handletextpad=0.3,
              columnspacing=0.8, borderpad=0.1, labelspacing=0.2)

    # ---- panel b: fixed recipe vs the empirical within-deposit reference -------------------
    ax = axes[1]
    x = np.arange(len(COHORTS))
    dan = piv["dan_d256"].to_numpy()
    ceil = piv["within_LODO"].to_numpy()
    ax.bar(x - 0.19, dan, width=0.36, color=M_FIX, label="fixed recipe", zorder=3)
    ax.bar(x + 0.19, ceil, width=0.36, color="white", edgecolor=M_CEIL, hatch="////",
           lw=0.7, label="within reference", zorder=3)
    bar_line(ax, label="")
    for xi, (d, c2) in enumerate(zip(dan, ceil)):
        ax.annotate(fmt3(d), (xi - 0.19, max(d, 0) + 0.03), ha="center", fontsize=5.6)
        ax.annotate(fmt3(c2), (xi + 0.19, c2 + (0.03 if c2 >= 0 else -0.055)),
                    ha="center", fontsize=5.6)
    ax.axhline(0, color="0.75", lw=0.5, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([sample_label(c) for c in COHORTS], fontsize=6.5)
    ax.set_xlabel("cohort")
    ax.set_ylabel("per-sample Spearman median")
    ax.set_ylim(-0.4, 1.18)
    nice_axes(ax)
    panel(ax, "b", x=-0.20)
    ax.legend(loc="upper center", ncol=2, fontsize=6, frameon=False, handlelength=1.1,
              borderpad=0.1, columnspacing=0.9, bbox_to_anchor=(0.5, 1.04))

    from figure_style import relabel_cohorts
    relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/91a_new_cohorts.pdf")
    fig.savefig(f"{OUT_P}/91a_new_cohorts.svg")
    fig.savefig(f"{OUT_P}/91a_new_cohorts.jpeg", dpi=300, facecolor="white")
    fig.savefig(f"{OUT_P}/91a_new_cohorts.png", dpi=300, facecolor="white")
    print(f"\n[saved] 91a_new_cohorts.pdf/.jpeg")
    qa("91a_new_cohorts")
    plt.close(fig)


if __name__ == "__main__":
    main()
