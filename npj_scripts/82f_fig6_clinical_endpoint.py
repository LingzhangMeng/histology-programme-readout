#!/usr/bin/env python3
"""
82f_fig6_clinical_endpoint.py — Figure 6: exploratory participant-level clinical associations.

Every number is read from an npj_tables CSV (86f_kpmp_clinical_donor_table.csv,
86f_kpmp_clinical_association.csv); the panel statistics are quoted from the association table,
not recomputed here.

Panels:
  a  baseline eGFR vs the PREDICTED programme score, 15 KPMP donors (6 AKI, 9 DKD), with the
     Spearman rho, bootstrap 95 % CI and p from the association table
  b  the same donors, eGFR vs the MOLECULAR programme score (the label the model is trained on)
  c  proteinuria bin (ordinal) vs the predicted score, 11 donors

Exploratory by construction: 15 donors with eGFR (the 6 healthy references have none in the open
table), two disease ontologies, one baseline timepoint.

Outputs (prefix 82f_):
  npj_plots/82f_fig6_clinical_endpoint.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python (table aggregation + matplotlib).
Parallelism: not needed — one 22-row table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib.pyplot as plt

import fig_common as FC

STEM = "82f_fig6_clinical_endpoint"
PROT_LAB = ["<150", "150–500", "500–1000", "≥1000"]


def main():
    FC.journal_style(7.0)
    d = FC.read("86f_kpmp_clinical_donor_table.csv")
    a = FC.read("86f_kpmp_clinical_association.csv").set_index("association")
    col = {"DKD": FC.CP["jama"][0], "AKI": FC.CP["jama"][1]}

    s = d[d.egfr.notna()].copy()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=0.52))

    for j, (key, ylab, letter) in enumerate([
            ("eGFR vs predicted (all with eGFR)", "predicted score", "a"),
            ("eGFR vs molecular (all with eGFR)", "molecular score", "b")]):
        v = "predicted" if j == 0 else "molecular"
        aa = ax[j]
        for g in ["DKD", "AKI"]:
            gg = s[s.geo_disease == g]
            aa.scatter(gg.egfr, gg[v], s=17, color=col[g], linewidths=0, label=g, zorder=3)
        r = a.loc[key]
        aa.set_xlabel("baseline eGFR (ml/min/1.73 m²)", fontsize=6)
        aa.set_ylabel(ylab, fontsize=6)
        aa.text(0.03, 0.97,
                f"$\\rho$ {r.spearman:+.2f}\n95 % CI {r.ci_lo:+.2f} to {r.ci_hi:+.2f}\np {r.p:.4f}, n {int(r.n)}",
                transform=aa.transAxes, va="top", ha="left", fontsize=5.4, color="0.25")
        aa.set_title(ylab, loc="right", fontsize=5.8, color="0.35")
        FC.panel(aa, letter, x=-0.30, y=1.10, size=8.0)
    ax[0].legend(frameon=False, fontsize=5.2, handletextpad=0.2, borderpad=0.1,
                 labelspacing=0.25, loc="lower left")

    ac = ax[2]
    for k, g in enumerate(["DKD", "AKI"]):
        gg = d[(d.geo_disease == g) & d.proteinuria_ord.notna()]
        ac.scatter(gg.proteinuria_ord + (k - 0.5) * 0.14, gg.predicted, s=17, color=col[g],
                   linewidths=0, label=g, zorder=3)
    means = d.dropna(subset=["proteinuria_ord"]).groupby("proteinuria_ord").predicted.mean()
    ac.plot(means.index, means.to_numpy(), color="0.35", lw=0.8, zorder=2)
    rp = a.loc["proteinuria bin vs predicted"]
    ac.text(0.03, 0.97, f"$\\rho$ {rp.spearman:+.2f}\np {rp.p:.3f}, n {int(rp.n)}",
            transform=ac.transAxes, va="top", ha="left", fontsize=5.4, color="0.25")
    ac.set_xticks([1, 2, 3, 4])
    ac.set_xticklabels(PROT_LAB, fontsize=5.2, rotation=25)
    ac.set_xlabel("proteinuria (mg/g creatinine, binned)", fontsize=6)
    ac.set_ylabel("predicted score", fontsize=6)
    ac.set_title("proteinuria", loc="right", fontsize=5.8, color="0.35")
    FC.panel(ac, "c", x=-0.30, y=1.10, size=8.0)

    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.235, top=0.88)
    FC.save(fig, STEM, tight=False,
            title="Figure 6 | Exploratory clinical associations of the adapted score")


if __name__ == "__main__":
    main()
