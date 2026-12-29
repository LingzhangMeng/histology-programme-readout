#!/usr/bin/env python3
"""
82c_fig3_remedy_ladder_uda.py — Figure 3: every cheap remedy tested, and the UDA search that
produced the fixed recipe.

Panels (every number is read from an npj_tables CSV; the pass bar is the pre-declared 0.35):
  a  remedy ladder — for each remedy family, the BEST per-target value it reached (max over that
     family's variants / lambda), so each row is optimistic for the remedy
     (sources per family: 64a pooling · 64b ComBat · 66a stain augmentation · 67a DANN adapter ·
     68a nuclei morphology · 72a UDA · 75a DAN ensembles)
     DUPLICATE-FREE (2026-12-22): the zero-shot baseline lives in Fig. 1c, the standard UDA suite
     in panel b, and the fixed recipe in Fig. 2a, so those three rows are NOT re-plotted here
  b  the standard UDA suite, method by method (73a_uda_suite_summary)
  c  the nine adapter variants at lambda=1.0 (76a_dan_variant_sweep) — d=256 is the only one
     that clears the bar in all three cohorts
  d  lambda is not tuned per target: the 4-seed ensemble against lambda (74a_dan_lambda_rule)

Outputs (prefix 82c_):
  npj_plots/82c_fig3_remedy_ladder_uda.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (pure table aggregation + matplotlib).
Parallelism: not needed — a handful of small CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

import fig_common as FC

STEM = "82c_fig3_remedy_ladder_uda"
TGT = ["KPMP", "GSE250138", "GSE304669"]
NAN = np.nan


def _pick(df, keycols, tcol="target", v="spearman_per_sample_median"):
    """Best SINGLE setting of a family: most cohorts at/over the bar, then highest median."""
    best, best_key, best_vals = None, None, None
    for key, g in df.groupby(keycols if isinstance(keycols, list) else [keycols], dropna=True):
        vals = {c: float(g[g[tcol] == c][v].max()) for c in TGT if (g[tcol] == c).any()}
        if not vals:
            continue
        npass = sum(x >= FC.BAR for x in vals.values())
        med = float(np.median(list(vals.values())))
        score = (npass, med, len(vals))
        if best is None or score > best:
            best, best_key, best_vals = score, key, vals
    lab = " / ".join(str(x) for x in (best_key if isinstance(best_key, tuple) else (best_key,)))
    return lab, best_vals


def ladder():
    """(label, chosen single setting, {target: per-sample median}) for each remedy family."""
    a64 = FC.read("64a_multicohort_transfer_summary.csv")
    b64 = FC.read("64b_combat_transfer_summary.csv")
    a66 = FC.read("66a_stain_augmentation_summary.csv").set_index("setting")
    a67 = FC.read("67a_adapter_summary.csv")
    a68 = FC.read("68a_nuclei_baseline_summary.csv").set_index("cohort")
    a72 = FC.read("72a_uda_summary.csv")
    a75 = FC.read("75a_dan_ensemble_summary.csv")

    rows = []
    rows.append(("pooling", *_pick(a64[a64.variant != "zeroshot"], "variant")))
    rows.append(("ComBat on embeddings", *_pick(b64, "variant")))
    rows.append(("stain augmentation", "aug_only",
                 {"GSE250138": float(a66.loc["aug_only_to_GSE250138", "spearman_per_sample_median"]),
                  "GSE304669": float(a66.loc["aug_only_to_GSE304669", "spearman_per_sample_median"])}))
    rows.append(("DANN adapter", *_pick(a67, "lam")))
    rows.append(("nuclei morphology", "7 feats",
                 {c: float(a68.loc[c, "spearman_per_sample_median"]) for c in TGT}))
    rows.append(("UDA on unlabeled target", *_pick(a72, ["variant", "lam"])))
    rows.append(("DAN + stain-aug ensemble", *_pick(a75, "variant")))
    return rows


def main():
    FC.journal_style(7.0)
    rows = ladder()
    a73 = FC.read("73a_uda_suite_summary.csv")
    a76 = FC.read("76a_dan_variant_sweep.csv")
    a74 = FC.read("74a_dan_lambda_rule_summary.csv")

    fig = plt.figure(figsize=(FC.MAX_W, 8.3))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1.0, 0.8], hspace=0.62, wspace=0.45)
    fig.subplots_adjust(left=0.275, right=0.985, top=0.955, bottom=0.065)

    # ---- a: the ladder
    ax = fig.add_subplot(gs[0, :]); FC.nice_axes(ax)
    n = len(rows)
    for i, (lab, setting, d) in enumerate(rows):
        for c, v in d.items():
            ax.plot(v, i, "o", ms=4.4, color=FC.COH_COL[c], mec="none", zorder=4, alpha=0.9)
        npass = sum(x >= FC.BAR for x in d.values())
        ax.text(0.535, i, f"{npass}/{len(d)}", fontsize=5.4, va="center", ha="right",
                color="0.2")
    FC.bar_line(ax, horiz=True)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{r[0]} — {r[1]}" for r in rows], fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.06, 0.55)
    ax.set_xlabel("per-slide Spearman (one setting per family; n/N = cohorts over the 0.35 bar)\n"
                  "zero-shot baseline: Fig. 1c · standard UDA suite: panel b · fixed recipe: Fig. 2a")
    ax.set_title("every remedy family, at its own best single setting", loc="left", pad=4)
    for c in TGT:
        ax.plot([], [], "o", color=FC.COH_COL[c], ms=4.4, label=c)
    FC.despine_legend(ax, ncol=3, fontsize=5.4, loc="lower left")
    FC.panel(ax, "a", x=-0.30, y=1.03)

    # ---- b: standard UDA suite, method by method
    ax = fig.add_subplot(gs[1, 0]); FC.nice_axes(ax)
    meth = ["noda", "dan", "deepcoral", "wdgrl", "ot"]
    for i, m in enumerate(meth):
        for c in TGT:
            v = a73[(a73.method == m) & (a73.target == c)].spearman_per_sample_median
            if len(v):
                ax.plot(float(v.max()), i, "o", ms=4.4, color=FC.COH_COL[c], zorder=3,
                        alpha=0.9)
    FC.bar_line(ax, horiz=True)
    ax.set_yticks(range(len(meth))); ax.set_yticklabels(meth, fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 0.47)
    ax.set_xlabel("per-slide Spearman (best source / λ)")
    ax.set_title("standard UDA suite", loc="left", pad=4)
    FC.panel(ax, "b", x=-0.30, y=1.04)

    # ---- c: the nine adapter variants
    ax = fig.add_subplot(gs[1, 1]); FC.nice_axes(ax)
    order = (a76.pivot(index="variant", columns="target", values="ens")
             .reindex(columns=TGT).sort_values("KPMP").index.tolist())
    for i, var in enumerate(order):
        for c in TGT:
            v = float(a76[(a76.variant == var) & (a76.target == c)].ens.iloc[0])
            ax.plot(v, i, "o", ms=4.4, color=FC.COH_COL[c], zorder=3, alpha=0.9)
    FC.bar_line(ax, horiz=True)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.2, 0.48)
    ax.set_xlabel("per-slide Spearman (ensemble)")
    ax.set_title("adapter variants at λ = 1.0", loc="left", pad=4)
    FC.panel(ax, "c", x=-0.28, y=1.04)

    # ---- d: lambda sweep (4-seed ensemble)
    ax = fig.add_subplot(gs[2, :]); FC.nice_axes(ax)
    for c in TGT:
        d = a74[a74.target == c].copy()
        d["lam"] = pd.to_numeric(d["lam"], errors="coerce")
        d = d.dropna(subset=["lam", "seed_ensemble"])
        ax.plot(d.lam, d.seed_ensemble, "o-", color=FC.COH_COL[c], ms=4.2, lw=1.1, label=c)
    FC.bar_line(ax)
    ax.set_xscale("log")
    ax.set_xticks([0.03, 0.1, 0.3, 1.0])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1.0"])
    ax.set_xlabel("λ (MK-MMD weight)")
    ax.set_ylabel("4-seed ensemble")
    ax.set_ylim(0.24, 0.46)
    ax.set_title("λ = 1.0 is fixed, not tuned per target (dashed: 0.35 pass bar)",
                 loc="left", pad=4)
    FC.despine_legend(ax, ncol=3, fontsize=5.4, loc="lower left")
    FC.panel(ax, "d", x=-0.155, y=1.05)

    FC.save(fig, STEM, tight=False,
            title="Figure 3 | Adaptation outperforms simpler remedies in the development cohorts")
    for lab, setting, d in rows:
        print(f"{lab:26s} {str(setting):26s} " + "  ".join(
            f"{c}={d[c]:+.3f}" if c in d else f"{c}=  na " for c in TGT))


if __name__ == "__main__":
    main()
