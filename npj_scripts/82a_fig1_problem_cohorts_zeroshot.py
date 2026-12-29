#!/usr/bin/env python3
"""
82a_fig1_problem_cohorts_zeroshot.py — Figure 1: the problem, the cohorts, the zero-shot gap.

Panels (every number is read from an npj_tables CSV):
  a  study schematic — H&E tile -> frozen Phikon -> DAN adapter -> per-spot programme score,
     with four human cohorts and their sizes underneath (56a/57a/61a/77a sample summaries)
  b  cohort map: spots per cohort, slides / donors / programme-gene coverage
  c  zero-shot transfer matrix (61d_transfer_matrix.csv); the diagonal is the within-cohort
     reference, NOT a transfer number
  d  embedding shift against its matched-size null (61d_cohort_shift_summary.csv; the
     colour |delta| per slide is printed on each bar)
  e  direction agreement cos(w_KPMP, w_cohort) in the STANDARDISED space, against the KPMP
     split-half reference (61d_cohort_shift_summary.csv)
  f  colour-blind input does not rescue zero-shot transfer (62b_colourblind_transfer_summary.csv)

Outputs (prefix 82a_):
  npj_plots/82a_fig1_problem_cohorts_zeroshot.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (pure table aggregation + matplotlib).
Parallelism: not needed — a handful of small CSVs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import fig_common as FC  # Arial, colour library, 7.2-in guard, OUT_T/OUT_P

STEM = "82a_fig1_problem_cohorts_zeroshot"


def cohort_facts():
    """Slides, spots and programme-gene coverage per cohort, straight from the sample summaries."""
    k = FC.read("56a_kpmp_spot_summary.csv")
    g2 = FC.read("57a_gse250138_sample_summary.csv")
    g3 = FC.read("61a_gse304669_sample_summary.csv")
    g7 = FC.read("77a_gse307817_sample_summary.csv")
    m_don = FC.read("77b_gse307817_tile_index.csv").donor.nunique()
    d_don = FC.read("61b_gse304669_tile_index.csv").donor.nunique()
    rows = [
        dict(cohort="KPMP", slides=k.gsm.nunique(),
             donors=k.title.str.split("/").str[0].nunique(), spots=int(k.n_spots.sum()),
             genes=int((k.n_up + k.n_down).max()), role="training domain"),
        dict(cohort="GSE250138", slides=g2.gsm.nunique(), donors=np.nan,
             spots=int(g2.n_spots.sum()), genes=int((g2.n_up + g2.n_down).max()),
             role="development cohort"),
        dict(cohort="GSE304669", slides=g3.accession.nunique(), donors=d_don,
             spots=int(g3.n_spots.sum()), genes=int((g3.n_up + g3.n_down).max()),
             role="development cohort"),
        dict(cohort="GSE307817", slides=g7.accession.nunique(), donors=m_don,
             spots=int(g7.n_spots.sum()), genes=int((g7.n_up + g7.n_down).max()),
             role="external validation"),
    ]
    return pd.DataFrame(rows)


def draw_schematic(ax, f):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    boxes = [
        (0.000, 0.205, "routine H&E\ntile 224 px · 143.6 µm", "0.93"),
        (0.265, 0.205, "Phikon\nfrozen ViT-B/16 · 768-d", FC.COH_COL["GSE250138"]),
        (0.530, 0.205, "DAN adapter\nd=256 · λ=1.0\n5-seed ensemble", FC.M_FIX),
        (0.795, 0.205, "per-spot score\nUCell · 760-gene\nprogramme", FC.COH_COL["GSE307817"]),
    ]
    for i, (x0, w, txt, col) in enumerate(boxes):
        fc = col if col == "0.93" else col
        tc = "black" if col == "0.93" else "white"
        ax.add_patch(FancyBboxPatch((x0, 0.42), w, 0.40, boxstyle="round,pad=0.012,rounding_size=0.02",
                                    linewidth=0.7, edgecolor="0.35", facecolor=fc,
                                    transform=ax.transAxes, zorder=2))
        ax.text(x0 + w / 2, 0.62, txt, ha="center", va="center", fontsize=6.4, color=tc,
                transform=ax.transAxes, zorder=3, linespacing=1.25)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x0 + w + 0.008, 0.62), (boxes[i + 1][0] - 0.008, 0.62),
                                         arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
                                         color="0.3", transform=ax.transAxes, zorder=3))
    # cohort strip: four evenly spaced mini-labels (name · size · role)
    xs = np.linspace(0.10, 0.90, len(f))
    for x, r in zip(xs, f.itertuples()):
        ax.text(x, 0.30, r.cohort, ha="center", fontsize=6.2, fontweight="bold",
                color=FC.COH_COL[r.cohort], transform=ax.transAxes)
        ax.text(x, 0.17, f"{int(r.spots):,} spots", ha="center",
                fontsize=5.6, color="0.15", transform=ax.transAxes)
        ax.text(x, 0.03, r.role, ha="center", fontsize=5.2, color="0.40", style="italic",
                transform=ax.transAxes)


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"],
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    FC.journal_style(7.0)
    f = cohort_facts()
    sh = FC.read("61d_cohort_shift_summary.csv")
    tm = FC.read("61d_transfer_matrix.csv")
    cb = FC.read("62b_colourblind_transfer_summary.csv")

    fig = plt.figure(figsize=(FC.MAX_W, 8.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 2.35, 2.05], hspace=0.62, wspace=0.55,
                          left=0.085, right=0.930, top=0.965, bottom=0.065)
    fig.subplots_adjust(left=0.085, right=0.930, top=0.965, bottom=0.065)

    ax_s = fig.add_subplot(gs[0, :]); draw_schematic(ax_s, f); FC.panel(ax_s, "a", x=-0.075, y=0.92)

    # ---- b: cohort map
    ax = fig.add_subplot(gs[1, 0]); FC.nice_axes(ax)
    fo = f.set_index("cohort").loc[FC.COHORT_ORDER]
    y = np.arange(len(fo))
    ax.barh(y, fo.spots.to_numpy() / 1000, color=[FC.COH_COL[c] for c in fo.index],
            height=0.62, zorder=2)
    for i, r in enumerate(fo.itertuples()):
        ax.text(r.spots / 1000 + 0.6, i, f"{int(r.slides)} slides\n{int(r.genes)}/760 genes",
                fontsize=5.4, va="center", ha="left", color="0.25", linespacing=1.15)
    ax.set_yticks(y); ax.set_yticklabels(fo.index, fontsize=6.2); ax.invert_yaxis()
    ax.set_xlim(0, 44)
    ax.set_xlabel("spots (thousands)")
    ax.set_title("cohort map", loc="left", pad=4)
    FC.panel(ax, "b", x=-0.42, y=1.04)

    # ---- c: transfer matrix
    ax = fig.add_subplot(gs[1, 1:]); FC.nice_axes(ax)
    coh3 = ["KPMP", "GSE250138", "GSE304669"]
    m = tm.pivot(index="train", columns="test", values="spearman_per_sample").loc[coh3, coh3]
    cmap = LinearSegmentedColormap.from_list("fc", ["#F2F2F0", "#9EBFD6", "#2C7BB6", "#173F5F"])
    im = ax.imshow(m.to_numpy(), cmap=cmap, vmin=0, vmax=0.62, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = m.iloc[i, j]
            on_diag = i == j
            ax.text(j, i - (0.10 if on_diag else 0), f"{v:+.2f}" if not on_diag else f"{v:.2f}",
                    ha="center", va="center", fontsize=6.6,
                    color="white" if v > 0.33 else "0.1",
                    fontweight="bold" if on_diag else "normal")
            if on_diag:
                ax.text(j, i + 0.22, "within-cohort reference", ha="center", va="center",
                        fontsize=5.2, style="italic",
                        color="white" if v > 0.33 else "0.35")
    ax.set_xticks(range(3)); ax.set_xticklabels(coh3, fontsize=6.2)
    ax.set_yticks(range(3)); ax.set_yticklabels(coh3, fontsize=6.2)
    ax.set_xlabel("test cohort (labels never seen)"); ax.set_ylabel("training cohort")
    ax.set_title("zero-shot transfer: per-sample Spearman", loc="left", pad=4)
    cb_ = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb_.ax.tick_params(labelsize=5.5, length=2); cb_.outline.set_linewidth(0.4)
    cb_.set_label("Spearman", fontsize=5.8, labelpad=1.5)
    FC.panel(ax, "c", x=-0.115, y=1.04)

    # ---- d: shift magnitude vs matched null
    ax = fig.add_subplot(gs[2, 0]); FC.nice_axes(ax)
    order = ["GSE250138", "GSE304669"]
    sh = sh.set_index("cohort").loc[order]
    xs = np.arange(len(order))
    ax.bar(xs, sh.imb_shift_ratio, color=[FC.COH_COL[c] for c in order], width=0.62,
           zorder=2)
    ax.set_yscale("log")
    for i, r in enumerate(sh.itertuples()):
        ax.text(i, r.imb_shift_ratio * 1.25, f"{r.imb_shift_ratio:.0f}×", ha="center",
                fontsize=6.0, color="0.15")
        ax.text(i, 0.95, f"colour |Δ| {r.colour_median_abs_d_slide:.2f}\ncolour AUC "
                         f"{r.colour_cohort_auc:.2f}", ha="center", fontsize=5.2, color="0.25",
                linespacing=1.15)
    ax.set_ylim(0.7, 700)
    ax.set_xticks(xs); ax.set_xticklabels(order, fontsize=6.2)
    ax.set_ylabel("embedding shift / matched-size null")
    ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"])
    ax.set_title("feature shift vs matched null", loc="left", pad=4)
    FC.panel(ax, "d", x=-0.30, y=1.04)

    # ---- e: fitted weight cosines in separately standardised and raw coordinates
    ax = fig.add_subplot(gs[2, 1]); FC.nice_axes(ax)
    w = 0.34
    ax.bar(xs - w / 2, sh.weight_cosine_std_vs_KPMP,
           color=[FC.COH_COL[c] for c in order], width=w, zorder=2,
           label="separately standardised")
    ax.bar(xs + w / 2, sh.weight_cosine_raw_vs_KPMP, color="0.75", width=w, zorder=2,
           label="raw coordinates")
    ref = float(sh.kpmp_split_half_cosine_std.iloc[0])
    ax.axhline(ref, color=FC.M_CEIL, ls="--", lw=0.9, zorder=3)
    ax.text(len(xs) - 0.55, ref + 0.012, f"KPMP split-half {ref:.2f}", fontsize=5.6,
            color=FC.M_CEIL, ha="right")
    ax.axhline(0, color="0.4", lw=0.5)
    for i, v in enumerate(sh.weight_cosine_std_vs_KPMP):
        ax.text(i, v + (0.012 if v >= 0 else -0.03), f"{v:+.2f}", ha="center", fontsize=5.8)
    ax.set_xticks(xs); ax.set_xticklabels(order, fontsize=6.2)
    ax.set_ylim(-1.18, 1.18)
    ax.set_ylabel("ridge-weight cosine")
    ax.set_title("weight cosines are coordinate dependent", loc="left", pad=4)
    FC.despine_legend(ax, fontsize=5.0, loc="upper left")
    FC.panel(ax, "e", x=-0.30, y=1.04)

    # ---- f: colour-blind input does not rescue transfer
    ax = fig.add_subplot(gs[2, 2]); FC.nice_axes(ax)
    arms = ["raw", "h", "hq", "gray"]
    arm_lab = ["raw RGB", "haematoxylin", "per-cohort H", "luminance"]
    tgt = ["GSE250138", "GSE304669"]
    w = 0.2
    for k, (a, al) in enumerate(zip(arms, arm_lab)):
        vals = []
        for t in tgt:
            row = cb[(cb.arm == a) & (cb.setting == f"zero_shot_to_{t}")]
            vals.append(float(row.spearman_per_sample_median.iloc[0]) if len(row) else np.nan)
        ax.bar(np.arange(len(tgt)) + (k - 1.5) * w, vals, width=w * 0.92,
               color=[FC.COH_COL[c] for c in tgt]
               if a == "raw" else plt.cm.Greys(0.35 + 0.15 * k),
               zorder=2, label=al)
    FC.bar_line(ax)
    ax.set_xticks(range(len(tgt))); ax.set_xticklabels(tgt, fontsize=5.8)
    ax.set_ylim(-0.28, 0.42)
    ax.set_ylabel("zero-shot per-slide Spearman")
    ax.set_title("colour-blind input does not help", loc="left", pad=4)
    FC.despine_legend(ax, ncol=1, fontsize=5.2, loc="lower left")
    FC.panel(ax, "f", x=-0.30, y=1.04)

    FC.save(fig, STEM, tight=False,
            title="Figure 1 | Initial cross-cohort transfer is weak despite within-cohort readout")
    fig.savefig(f"{FC.OUT_P}/{STEM}.pdf")
    fig.savefig(f"{FC.OUT_P}/{STEM}.svg")
    fig.savefig(f"{FC.OUT_P}/{STEM}.png", dpi=300, facecolor="white")
    print(f.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
