#!/usr/bin/env python3
"""
86e_phikon2_sweep_figure.py — width × λ heatmaps of the Phikon-v2 sweep (`86d` table only).

Reads `npj_tables/86d_phikon2_sweep_summary.csv` (no recomputation, no literal measurement — the
same contract as 82a–82e): one panel per cohort, rows = adapter width d ∈ {128, 256, 512},
columns = λ ∈ {0.1, 0.3, 1.0, 3.0}; cell = per-slide Spearman of the 5-seed ensemble; bold
values clear the pre-declared 0.35 bar.

Outputs (prefix 86e_):
  npj_plots/86e_phikon2_sweep.{pdf,jpeg}   7.2 in, Arial, vector PDF + 300-dpi JPEG, qa on save
Env : /home/meng/envs/sidish_env/bin/python (matplotlib only). Reads one CSV.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import fig_common as FC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226"]
WIDTHS = [128, 256, 512]
LAMS = [0.1, 0.3, 1.0, 3.0]
BAR = FC.BAR


def main():
    df = pd.read_csv(f"{FC.OUT_T}/86d_phikon2_sweep_summary.csv")
    FC.journal_style()
    cm = FC.as_cmap("featureplot_gradient")
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.95), sharey=True)
    vmin = float(np.floor(df.ens_spearman_per_sample.min() * 20) / 20)
    vmax = float(np.ceil(df.ens_spearman_per_sample.max() * 20) / 20)
    for k, (ax, coh) in enumerate(zip(axes, ORDER)):
        g = (df[df.cohort == coh].pivot(index="width", columns="lam",
                                        values="ens_spearman_per_sample")
             .loc[WIDTHS, LAMS])
        im = ax.pcolormesh(np.arange(len(LAMS) + 1) - 0.5, np.arange(len(WIDTHS) + 1) - 0.5,
                           g.to_numpy(), cmap=cm, vmin=vmin, vmax=vmax, shading="flat")
        for i, d in enumerate(WIDTHS):
            for j, lam in enumerate(LAMS):
                v = g.loc[d, lam]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.6,
                        color="white" if v > (vmin + vmax) / 2 else "black",
                        fontweight="bold" if v >= BAR else "normal")
        ax.set_xticks(range(len(LAMS)))
        ax.set_xticklabels([f"{x:g}" for x in LAMS], fontsize=5)
        ax.set_yticks(range(len(WIDTHS)))
        ax.set_yticklabels(WIDTHS if k == 0 else [], fontsize=5)
        ax.set_xlabel("λ", fontsize=6)
        if k == 0:
            ax.set_ylabel("adapter width d", fontsize=6)
        ax.tick_params(length=2, pad=1.5)
        ax.set_title(coh, fontsize=6)
        for s in ax.spines.values():
            s.set_visible(False)
        FC.panel(ax, "abcde"[k], x=-0.25, y=1.12, size=7.5)
    # colorbar in its own axis: no chance of colliding with the last panel's cell labels
    cax = fig.add_axes([0.925, 0.22, 0.011, 0.62])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("per-slide Spearman (5-seed ensemble)", fontsize=5.5, labelpad=2)
    cb.ax.tick_params(labelsize=5, length=2, width=0.5, pad=1)
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.065, right=0.90, bottom=0.22, top=0.87, wspace=0.12)
    FC.save(fig, "86e_phikon2_sweep", tight=False)


if __name__ == "__main__":
    main()
