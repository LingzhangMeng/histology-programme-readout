#!/usr/bin/env python3
"""
82d_fig4_what_the_readout_is.py — Figure 4: what the histology model actually reads.

Panels (every number is read from an npj_tables CSV):
  a  colour-blind probe, KPMP (59b_haematoxylin_summary): per-donor Spearman of Phikon on the raw
     tile vs the colour-blind variants (haematoxylin h / hr / hs, luminance), against the
     27-number colour descriptor baselines (56d_colour_diagnosis_summary)
  b  the same arms paired per donor against the two colour baselines
     (59b_haematoxylin_paired: median delta, n better, Wilcoxon p)
  c  occlusion: centre/border ratio per cohort (71a_occlusion_summary) and the importance-map
     similarity of the adapted vs zero-shot model with the cohort's own model
     (80a_dan_occlusion_similarity)
  d  count-thinning reference sqrt(rel) vs the observed within-cohort rho
     (70a_label_reliability_summary)

Outputs (prefix 82d_):
  npj_plots/82d_fig4_what_the_readout_is.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (pure table aggregation + matplotlib).
Parallelism: not needed — a handful of small CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

import fig_common as FC

STEM = "82d_fig4_what_the_readout_is"
ARMS = ["phikon_raw", "phikon_gray", "phikon_hs", "phikon_h", "phikon_hr"]
ARM_LAB = {"phikon_raw": "raw RGB", "phikon_gray": "luminance", "phikon_hs": "H, per-slide z",
           "phikon_h": "haematoxylin H", "phikon_hr": "H, Reinhard"}
CEIL3 = ["KPMP", "GSE250138", "GSE304669"]


def main():
    FC.journal_style(7.0)
    s59 = FC.read("59b_haematoxylin_summary.csv").set_index("feature")
    p59 = FC.read("59b_haematoxylin_paired.csv")
    c56 = FC.read("56d_colour_diagnosis_summary.csv").set_index("feature")
    o71 = FC.read("71a_occlusion_summary.csv").set_index("cohort")
    s80 = FC.read("80a_dan_occlusion_similarity.csv").iloc[0]
    r70 = FC.read("70a_label_reliability_summary.csv").set_index("cohort")

    fig = plt.figure(figsize=(FC.MAX_W, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.42)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.945, bottom=0.085)

    # ---- a: colour-blind probe
    ax = fig.add_subplot(gs[0, 0]); FC.nice_axes(ax)
    labs = ARMS + ["colour_raw", "colour_slidenorm", "hed_nuclei"]
    cols = [FC.M_FIX if a == "phikon_raw" else FC.COH_COL["GSE250138"] for a in ARMS] + \
           ["0.80", "0.62", "0.70"]
    vals = [float(s59.loc[a, "spearman_per_donor_median"]) for a in ARMS] + \
           [float(c56.loc[c, "spearman_per_donor_median"]) for c in
            ["colour_raw", "colour_slidenorm", "hed_nuclei"]]
    xt = ["raw RGB", "luminance", "H z", "H", "H Reinhard",
          "colour 27", "colour sn", "nuclei 9"]
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.72, zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.006, f"{v:.2f}", ha="center", fontsize=5.4, color="0.15")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(xt, fontsize=5.4, rotation=30, ha="right")
    ax.set_ylim(0, 0.60)
    ax.set_ylabel("per-donor Spearman (KPMP, n = 22)")
    ax.set_title("colour-blind probe vs colour descriptors", loc="left", pad=4)
    FC.panel(ax, "a", x=-0.17, y=1.05)

    # ---- b: paired deltas vs the colour baselines
    ax = fig.add_subplot(gs[0, 1]); FC.nice_axes(ax)
    w = 0.36
    for k, ref in enumerate(["colour_raw", "colour_slidenorm"]):
        d = p59[(p59.reference == ref)].set_index("feature")
        dv = [float(d.loc[a, "median_delta"]) for a in ARMS]
        ax.bar(np.arange(len(ARMS)) + (k - 0.5) * w, dv, width=w * 0.92,
               color=("0.62" if k == 0 else "0.85"), zorder=2,
               label=("vs colour_raw" if k == 0 else "vs colour_slidenorm"))
        for i, a in enumerate(ARMS):
            p = float(d.loc[a, "wilcoxon_p"])
            star = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
            y = dv[i] + (0.022 if dv[i] >= 0 else -0.038)
            ax.text(i + (k - 0.5) * w, y, star, ha="center", fontsize=5.0, color="0.25")
    ax.axhline(0, color="0.4", lw=0.5)
    ax.set_ylim(-0.24, 0.32)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([ARM_LAB[a] for a in ARMS], fontsize=5.4, rotation=40, ha="right")
    ax.set_ylabel("paired Δ per-donor Spearman")
    ax.set_title("the arms against the colour baselines (paired, n = 22)", loc="left", pad=4)
    FC.despine_legend(ax, fontsize=5.2, loc="upper left")
    FC.panel(ax, "b", x=-0.17, y=1.05)

    # ---- c: occlusion
    ax = fig.add_subplot(gs[1, 0]); FC.nice_axes(ax)
    xs = np.arange(len(CEIL3))
    ax.bar(xs - 0.19, [float(o71.loc[c, "centre_over_border"]) for c in CEIL3], width=0.36,
           color=[FC.COH_COL[c] for c in CEIL3], zorder=2, label="centre / border importance")
    ax.axhline(1.0, color="0.5", ls=":", lw=0.8)
    ax.set_ylim(0, 1.55)
    ax.set_xticks(xs); ax.set_xticklabels(CEIL3, fontsize=5.8, rotation=15, ha="right")
    ax.set_ylabel("ratio")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xs + 0.19, [float(o71.loc[c, "spearman_with_nuclei"]) for c in CEIL3], "o",
             color="0.25", ms=4.2, label="ρ with nuclei density")
    ax2.set_ylabel("ρ with nuclei density")
    ax2.set_ylim(-0.7, 0.45)
    ax.set_title("occlusion: where the model looks", loc="left", pad=4)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=5.0, frameon=False, loc="lower left")
    ax.text(0.02, 0.93,
            f"map similarity with the cohort's own ridge:\n"
            f"adapted {float(s80['dan_d256|within_cohort_ridge']):.2f} · "
            f"zero-shot {float(s80['zero_shot_kpmp|within_cohort_ridge']):.2f} · "
            f"adapted vs zero-shot {float(s80['zero_shot_kpmp|dan_d256']):.2f}",
            transform=ax.transAxes, fontsize=5.0, va="top", color="0.25", linespacing=1.3)
    FC.panel(ax, "c", x=-0.17, y=1.05)

    # ---- d: count-thinning reference
    ax = fig.add_subplot(gs[1, 1]); FC.nice_axes(ax)
    xx = np.arange(len(CEIL3))
    ax.bar(xx - 0.19, [float(r70.loc[c, "rho_ceiling"]) for c in CEIL3], width=0.36, color="0.82",
           zorder=2, label="√split-half reliability")
    ax.bar(xx + 0.19, [float(r70.loc[c, "phikon_within_cohort_rho"]) for c in CEIL3], width=0.36,
           color=FC.M_CEIL, zorder=2, label="observed within-cohort ρ")
    for i, c in enumerate(CEIL3):
        ax.text(i, 1.02, f"{100 * float(r70.loc[c, 'observed_over_ceiling']):.0f} %",
                ha="center", fontsize=5.6, color="0.2")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(xx); ax.set_xticklabels(CEIL3, fontsize=5.8, rotation=15, ha="right")
    ax.set_ylabel("Spearman")
    ax.set_title("count-thinning reference vs within-cohort readout", loc="left", pad=4)
    FC.despine_legend(ax, fontsize=5.2, loc="lower right")
    FC.panel(ax, "d", x=-0.17, y=1.05)

    FC.save(fig, STEM, tight=False,
            title="Figure 4 | The readout contains colour-associated and non-chromatic information")
    print(pd.DataFrame({"feature": labs, "per_donor_rho": np.round(vals, 4)}).to_string(index=False))


if __name__ == "__main__":
    main()
