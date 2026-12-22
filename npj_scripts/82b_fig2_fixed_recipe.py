#!/usr/bin/env python3
"""
82b_fig2_fixed_recipe.py — Figure 2: one fixed recipe clears the pre-declared bar in four cohorts.

Panels (every number is read from an npj_tables CSV):
  a  per-cohort median per-slide Spearman of the fixed recipe (DAN d=256, lambda=1.0, 5-seed
     ensemble) with its bootstrap 95 % CI, against the within-cohort leave-one-donor-out ceiling
     (81a_master_results, 62b_colourblind_transfer_summary raw/LODO rows,
     77d_gse307817_validation_summary)
     DUPLICATE-FREE (2026-12-22): the zero-shot baseline is NOT re-plotted here — it is the
     KPMP row of the transfer matrix in Fig. 1c
  b  the same per-slide distribution as dot strips (76b_dan_wide_per_slide,
     77d_gse307817_validation_persample)
  c  GSE307817, the never-used cohort: paired per-section zero-shot vs fixed recipe
     (77d persample + 78b_paired_validation)
  d  individual seeds vs the 5-seed ensemble (76b_dan_wide_confirm_summary, 77e_gse307817_perseed)
  e  the fixed recipe against a within-section label-shuffle null (77e robustness summary)

Outputs (prefix 82b_):
  npj_plots/82b_fig2_fixed_recipe.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (pure table aggregation + matplotlib).
Parallelism: not needed — a handful of small CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

import fig_common as FC

STEM = "82b_fig2_fixed_recipe"
COH = ["KPMP", "GSE250138", "GSE304669", "GSE307817"]


def main():
    FC.journal_style(7.0)
    master = FC.read("81a_master_results.csv")
    per_slide3 = FC.read("76b_dan_wide_per_slide.csv")
    per_sec7 = FC.read("77d_gse307817_validation_persample.csv")
    sum7 = FC.read("77d_gse307817_validation_summary.csv")
    conf = FC.read("76b_dan_wide_confirm_summary.csv")
    paired = FC.read("78b_paired_validation.csv").set_index("comparison")
    seed7 = FC.read("77e_gse307817_perseed.csv")
    rob = FC.read("77e_gse307817_robustness_summary.csv").set_index("model")
    cb = FC.read("62b_colourblind_transfer_summary.csv")

    fx = master[master.model == "dan_d256_lam1.0_5seed_ens"].set_index("cohort").loc[COH]
    ceil = {t: float(cb[(cb.arm == "raw") & (cb.setting == f"{t}_LODO")]
                     .spearman_per_sample_median.iloc[0]) for t in COH[:3]}
    ceil["GSE307817"] = float(sum7.set_index("model").loc["within_LODO",
                                                          "spearman_per_sample_median"])

    fig = plt.figure(figsize=(FC.MAX_W, 6.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.62, wspace=0.50)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.085)

    # ---- a: fixed recipe vs within-cohort ceiling
    ax = fig.add_subplot(gs[0, 0]); FC.nice_axes(ax)
    ys = np.arange(len(COH))
    for i, c in enumerate(COH):
        r = fx.loc[c]
        ax.errorbar(r["median"], i, xerr=[[r["median"] - r.ci_lo], [r.ci_hi - r["median"]]],
                    fmt="o", ms=5.5, color=FC.M_FIX, capsize=2.5, lw=1.4, zorder=4,
                    label="fixed recipe" if i == 0 else None)
        ax.plot(ceil[c], i, "D", ms=4.6, mfc="white", mec=FC.M_CEIL, mew=1.2, zorder=3,
                label="within-cohort ceiling" if i == 0 else None)
        if c == COH[0]:
            ax.text(0.02, i, "training domain", fontsize=5.0, color="0.45", va="center",
                    ha="left", transform=ax.get_yaxis_transform())
    FC.bar_line(ax, horiz=True)
    ax.set_yticks(ys); ax.set_yticklabels(COH, fontsize=6.4); ax.invert_yaxis()
    ax.set_xlim(-0.05, 0.72)
    ax.set_xlabel("per-slide Spearman (zero-shot baseline: Fig. 1c)")
    ax.set_title("fixed recipe vs within-cohort ceiling", loc="left", pad=4)
    FC.despine_legend(ax, fontsize=5.3, loc="lower right")
    FC.panel(ax, "a", x=-0.36, y=1.05)

    # ---- b: per-slide dot strips
    ax = fig.add_subplot(gs[0, 1:]); FC.nice_axes(ax)
    per = {c: per_slide3[per_slide3.target == c].spearman.to_numpy() for c in COH[:3]}
    per["GSE307817"] = per_sec7[per_sec7.model == "dan_d256"].spearman.to_numpy()
    rng = np.random.default_rng(FC.SEED)
    for i, c in enumerate(COH):
        v = per[c]
        ax.scatter(i + rng.normal(0, 0.055, len(v)), v, s=9, color=FC.COH_COL[c], alpha=0.85,
                   edgecolor="none", zorder=3)
        ax.hlines(np.median(v), i - 0.28, i + 0.28, color="k", lw=1.1, zorder=4)
        ax.text(i, 0.79, f"{np.median(v):.3f}\n{(v > 0).sum()}/{len(v)} > 0", ha="center",
                fontsize=5.4, color="0.2", linespacing=1.15)
    FC.bar_line(ax)
    ax.set_xticks(range(len(COH))); ax.set_xticklabels(COH, fontsize=6.4)
    ax.set_ylim(-0.12, 0.90)
    ax.set_ylabel("per-slide Spearman (fixed recipe)")
    ax.set_title("per-slide distribution, 62 slides in four cohorts", loc="left", pad=4)
    FC.panel(ax, "b", x=-0.075, y=1.05)

    # ---- c: GSE307817 paired per-section
    ax = fig.add_subplot(gs[1, 0]); FC.nice_axes(ax)
    piv = per_sec7.pivot(index="sample", columns="model", values="spearman")
    for sv in piv.index:
        ax.plot([0, 1], [piv.loc[sv, "zero_shot_kpmp"], piv.loc[sv, "dan_d256"]], "-o",
                color=FC.COH_COL["GSE307817"], alpha=0.65, ms=3, lw=0.9)
    p = paired.loc["dan_d256 vs zero_shot_kpmp"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["zero-shot\n(KPMP ridge)", "fixed\nrecipe"], fontsize=5.8)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("per-section Spearman")
    ax.set_title(f"c)  GSE307817 paired (p = {p.wilcoxon_p:.1e})", loc="left", pad=4)
    FC.bar_line(ax)

    # ---- d: seeds vs ensemble
    ax = fig.add_subplot(gs[1, 1]); FC.nice_axes(ax)
    w = 0.36
    for i, c in enumerate(COH):
        if c == "GSE307817":
            m, s = rob.loc["dan_d256", "seeds_mean"], rob.loc["dan_d256", "seeds_sd"]
            e = float(sum7.set_index("model").loc["dan_d256", "spearman_per_sample_median"])
        else:
            r = conf[(conf.target == c) & (conf.width == 256) & (conf.lam == 1.0)].iloc[0]
            m, s, e = r.indiv_mean, r.indiv_sd, r.ens_spearman_per_sample
        ax.bar(i - w / 2, m, width=w, color=FC.M_SEED, zorder=2)
        ax.errorbar(i - w / 2, m, yerr=s, fmt="none", ecolor="0.25", capsize=1.8, lw=0.8,
                    zorder=3)
        ax.bar(i + w / 2, e, width=w, color=FC.M_FIX, zorder=2)
    FC.bar_line(ax)
    ax.set_xticks(range(len(COH))); ax.set_xticklabels(COH, fontsize=5.8, rotation=20, ha="right")
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("per-slide Spearman (median)")
    ax.set_title("d)  single seed vs 5-seed ensemble", loc="left", pad=4)
    ax.bar([], [], color=FC.M_SEED, label="single seed (mean ± sd)")
    ax.bar([], [], color=FC.M_FIX, label="5-seed ensemble")
    FC.despine_legend(ax, fontsize=5.2, loc="lower right")

    # ---- e: shuffle null
    ax = fig.add_subplot(gs[1, 2]); FC.nice_axes(ax)
    labs = ["fixed\nrecipe", "zero-shot\n(KPMP)"]
    obs = [rob.loc["dan_d256", "observed"], rob.loc["zero_shot_kpmp", "observed"]]
    q95 = [rob.loc["dan_d256", "null_q95"], rob.loc["zero_shot_kpmp", "null_q95"]]
    xx = np.arange(2)
    ax.bar(xx - 0.18, obs, width=0.34, color=[FC.M_FIX, FC.M_ZERO], zorder=2)
    ax.bar(xx + 0.18, q95, width=0.34, color="0.82", zorder=2)
    for i, (o, q) in enumerate(zip(obs, q95)):
        ax.text(i - 0.18, o + 0.02, f"{o:.2f}", ha="center", fontsize=5.4)
        ax.text(i + 0.18, q + 0.02, f"{q:.2f}", ha="center", fontsize=5.4)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=5.8)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("per-section Spearman (median)")
    ax.set_title("e)  vs within-section shuffle null", loc="left", pad=4)
    ax.bar([], [], color="0.82", label="shuffle null, 95th pct")
    FC.despine_legend(ax, fontsize=5.2, loc="upper right")

    FC.save(fig, STEM, tight=False)
    print(fx.round(4).to_string())


if __name__ == "__main__":
    main()
