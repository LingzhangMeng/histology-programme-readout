#!/usr/bin/env python3
"""
82e_fig5_scope.py — Figure 5: how far the result reaches.

Panels (every number is read from an npj_tables CSV):
  a  the recipe is programme-specific: a second, 11-gene immune programme fails at the same
     protocol (79a_second_programme_summary) — per cohort, zero-shot, the fixed recipe, ceiling
  b  cross-species (mouse LN, GSE322686): zero-shot, within-mouse leave-one-section-out, and
     the few-shot curve (60c_gse322686_crossspecies_summary, 60d_gse322686_fewshot)
  c  disease contrasts: AUC of the molecular score vs the predicted score, with permutation p
     (63a_disease_contrast_molecular_vs_predicted); the AKI contrast is a class cue, flagged
  d  molecular vs predicted at slide level, coloured by disease group, with the within-group
     Spearman computed from 63a_slide_level_scores

Outputs (prefix 82e_):
  npj_plots/82e_fig5_scope.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (pure table aggregation + matplotlib).
Parallelism: not needed — a handful of small CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib.pyplot as plt

import fig_common as FC

STEM = "82e_fig5_scope"
COH4 = ["KPMP", "GSE250138", "GSE304669", "GSE307817"]


def main():
    FC.journal_style(7.0)
    p79 = FC.read("79a_second_programme_summary.csv")
    c60 = FC.read("60c_gse322686_crossspecies_summary.csv").set_index("model")
    f60 = FC.read("60d_gse322686_fewshot.csv")
    d63 = FC.read("63a_disease_contrast_molecular_vs_predicted.csv")
    s63 = FC.read("63a_slide_level_scores.csv")

    fig = plt.figure(figsize=(FC.MAX_W, 6.9))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.42)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.945, bottom=0.085)

    # ---- a: second programme
    ax = fig.add_subplot(gs[0, 0]); FC.nice_axes(ax)
    mods = [("zero_shot_kpmp", "zero-shot", FC.M_ZERO),
            ("dan_d256_lam1.0_5seed_ens", "fixed recipe", FC.M_FIX),
            ("within_LODO", "within-cohort ceiling", FC.M_CEIL)]
    w = 0.26
    for k, (m, lab, col) in enumerate(mods):
        v = [float(p79[(p79.cohort == c) & (p79.model == m)].spearman_per_sample_median.iloc[0])
             for c in COH4]
        ax.bar(np.arange(len(COH4)) + (k - 1) * w, v, width=w * 0.92, color=col, zorder=2,
               label=lab)
    FC.bar_line(ax)
    ax.axhline(0, color="0.4", lw=0.5)
    ax.set_xticks(range(len(COH4))); ax.set_xticklabels(COH4, fontsize=5.6, rotation=20, ha="right")
    ax.set_ylim(-0.2, 0.5)
    ax.set_ylabel("per-slide Spearman (median)")
    ax.set_title("second programme (11-gene immune): the recipe does not transfer", loc="left",
                 pad=4)
    FC.despine_legend(ax, fontsize=5.0, loc="lower left")
    FC.panel(ax, "a", x=-0.16, y=1.05)

    # ---- b: mouse cross-species + few-shot
    ax = fig.add_subplot(gs[0, 1]); FC.nice_axes(ax)
    ax.plot(f60.k_sections, f60.per_section_rho_median, "o-", color=FC.COH_COL["GSE322686"],
            ms=4.6, lw=1.2, zorder=3)
    ax.fill_between(f60.k_sections, f60.per_section_rho_min, f60.per_section_rho_max,
                    color=FC.COH_COL["GSE322686"], alpha=0.18, lw=0, zorder=2)
    loso = float(c60.loc["phikon_mouse_LOSO", "spearman_per_section_median"])
    ax.axhline(loso, color=FC.M_CEIL, ls="--", lw=0.9)
    ax.text(2.55, loso + 0.015, f"within-mouse LOSO {loso:.2f}", fontsize=5.2, color=FC.M_CEIL,
            ha="right")
    FC.bar_line(ax)
    ax.set_xticks(f60.k_sections)
    ax.set_xlabel("labelled mouse sections added (k)")
    ax.set_ylabel("per-section Spearman (median)")
    ax.set_ylim(-0.12, 0.75)
    ax.set_title(f"mouse LN: zero-shot {f60.per_section_rho_median.iloc[0]:+.2f}, "
                 f"k=1 → {f60.per_section_rho_median.iloc[1]:.2f}", loc="left", pad=4)
    FC.panel(ax, "b", x=-0.16, y=1.05)

    # ---- c: disease contrasts
    ax = fig.add_subplot(gs[1, 0]); FC.nice_axes(ax)
    keep = d63[d63.auc.notna()].copy()
    labs, mol, pred, pv, cols = [], [], [], [], []
    for r in keep.itertuples():
        labs.append(f"{r.cohort}\n{r.contrast}\n({r.unit})")
        mol.append(float(r.auc) if r.score == "molecular" else np.nan)
        pred.append(float(r.auc) if r.score == "predicted" else np.nan)
        pv.append(r.perm_p)
    n = len(labs) // 2
    mol = np.array(mol[:2 * n]).reshape(n, 2)[:, 0]
    pred = np.array(pred[:2 * n]).reshape(n, 2)[:, 0]
    pvals = np.array(pv[:2 * n], float).reshape(n, 2)[:, 1]
    pair_lab = [labs[i].replace("\n", " ") for i in range(0, 2 * n, 2)]
    xx = np.arange(n)
    ax.bar(xx - 0.19, mol, width=0.36, color="0.72", zorder=2, label="molecular score")
    ax.bar(xx + 0.19, pred, width=0.36, color=FC.M_FIX, zorder=2, label="predicted score")
    for i in range(n):
        ax.text(i, max(mol[i], pred[i]) + 0.03, f"p={pvals[i]:.3g}", ha="center", fontsize=5.0,
                rotation=90, color="0.25")
    ax.axhline(0.5, color="0.5", ls=":", lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels(pair_lab, fontsize=4.8, rotation=20, ha="right")
    ax.set_ylim(0.3, 1.28)
    ax.set_ylabel("AUC")
    ax.set_title("disease contrasts (permutation p above each pair)", loc="left", pad=4)
    FC.despine_legend(ax, fontsize=5.0, loc="upper left")
    FC.panel(ax, "c", x=-0.16, y=1.05)

    # ---- d: slide-level agreement, coloured by group
    ax = fig.add_subplot(gs[1, 1]); FC.nice_axes(ax)
    grp_col = {"Reference": "0.55", "DKD": FC.COH_COL["KPMP"], "AKI": FC.COH_COL["GSE304669"],
               "ANCA": FC.COH_COL["GSE250138"], "control": "0.80"}
    txt = []
    for g, d in s63.groupby("group"):
        if len(d) < 2:
            ax.scatter(d.y_mol, d.y_pred, s=12, color=grp_col.get(g, "0.3"), alpha=0.85,
                       edgecolor="none")
            continue
        rho = spearmanr(d.y_mol, d.y_pred).statistic
        ax.scatter(d.y_mol, d.y_pred, s=16, color=grp_col.get(g, "0.3"), alpha=0.9,
                   edgecolor="none", label=f"{g} (ρ = {rho:+.2f}, n = {len(d)})")
        txt.append(f"{g} {rho:+.2f}")
    ax.axhline(0, color="0.8", lw=0.5); ax.axvline(0, color="0.8", lw=0.5)
    ax.set_xlabel("molecular score (slide mean)")
    ax.set_ylabel("predicted score (slide mean)")
    ax.set_title("slide-level agreement within disease group", loc="left", pad=4)
    FC.despine_legend(ax, fontsize=5.0, loc="upper left")
    FC.panel(ax, "d", x=-0.16, y=1.05)

    FC.save(fig, STEM, tight=False)
    print("; ".join(txt))


if __name__ == "__main__":
    main()
