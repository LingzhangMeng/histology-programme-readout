#!/usr/bin/env python3
"""
84f_label_cost.py — what does a new cohort cost in labels? Zero labels vs k labelled target
donors, assembled from the few-shot tables already on disk (nothing is retrained here).

The question a clinical reader asks about the fixed recipe is "how much do I have to label in my
own cohort?". Three cohorts have an explicit few-shot sweep (target donors added on top of the
KPMP source):

  * GSE250138  58a_fewshot.csv          k = 0..6   (thousands of subsets, per-sample rho median)
  * GSE304669  61c_gse304669_fewshot.csv k = 0..3
  * mouse      60d_gse322686_fewshot.csv k = 0..3  (sections, not donors)

The k = 0 point of those sweeps is the ZERO-SHOT ridge, which is NOT our recipe. The fixed recipe
uses zero target labels (unsupervised DAN, d = 256, λ = 1.0, 5-seed ensemble) and its numbers are
quoted separately from 76b (GSE250138 0.4034, GSE304669 0.3583) and 60c (mouse -0.0143) — so the
CSV carries both zero-label baselines (the zero-shot ridge k=0 rows of the sweeps, and the fixed
recipe); the figure draws the few-shot curve and marks the fixed recipe, so the reader sees that
target labels are not required at all.

Outputs (prefix 84f_):
  npj_tables/84f_label_cost.csv
  npj_plots/84f_label_cost.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. No randomness (all numbers read from tables).
Parallelism: not needed — three small tables.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE  # noqa: E402
import fig_common as FC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"


def fewshot(f, kcol, vcol, cohort, unit_meaning):
    d = pd.read_csv(f"{OUT_T}/{f}")
    return pd.DataFrame({"cohort": cohort, "n_labeled": d[kcol].astype(int),
                         "spearman": d[vcol].astype(float),
                         "unit": unit_meaning, "source": f})


def main():
    parts = [
        fewshot("58a_fewshot.csv", "k_donors", "per_sample_rho_median", "GSE250138", "donors"),
        fewshot("61c_gse304669_fewshot.csv", "k_donors", "per_donor_rho_median", "GSE304669",
                "donors"),
        fewshot("60d_gse322686_fewshot.csv", "k_sections", "per_section_rho_median",
                "GSE322686 (mouse)", "sections"),
    ]
    d = pd.concat(parts, ignore_index=True)

    # the fixed recipe at ZERO target labels (unsupervised DAN) — read from its own tables
    m76 = pd.read_csv(f"{OUT_T}/76b_dan_wide_confirm_summary.csv")
    m76 = m76[(m76.width == 256) & (m76.lam == 1.0)].set_index("target")
    m60 = pd.read_csv(f"{OUT_T}/60c_gse322686_crossspecies_summary.csv").set_index("model")
    fixed = {"GSE250138": float(m76.loc["GSE250138", "ens_spearman_per_sample"]),
             "GSE304669": float(m76.loc["GSE304669", "ens_spearman_per_sample"]),
             "GSE322686 (mouse)": float(m60.loc["phikon_mouse_zeroshot",
                                                "spearman_per_section_median"])}
    rec = pd.DataFrame([dict(cohort=c, n_labeled=0, spearman=v, unit="donors",
                             source="76b / 60c (fixed recipe, no target labels)",
                             recipe="fixed recipe (0 labels, unsupervised DAN)")
                        for c, v in fixed.items()])
    rec.loc[rec.cohort == "GSE322686 (mouse)", "unit"] = "sections"
    out = pd.concat([d.assign(recipe=np.where(d.n_labeled == 0, "zero-shot ridge (k = 0)",
                                               "few-shot ridge (KPMP + k target units)")),
                     rec], ignore_index=True)
    out["note"] = np.where(out.cohort.str.contains("mouse") & (out.n_labeled == 0),
                           "no DAN on the mouse arm — the zero-shot value IS the 0-label value",
                           "")
    out.to_csv(f"{OUT_T}/84f_label_cost.csv", index=False)
    print(out.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- figure
    FC.journal_style()
    cohorts = ["GSE250138", "GSE304669", "GSE322686 (mouse)"]
    col = {c: FC.CP["jama"][i] for i, c in enumerate(cohorts)}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw=dict(wspace=0.42))
    for i, c in enumerate(cohorts):
        a = ax[i]
        g = d[d.cohort == c].sort_values("n_labeled")
        a.plot(g.n_labeled, g.spearman, "o-", ms=2.6, lw=0.9, color=col[c], zorder=3)
        a.axhline(fixed[c], color="0.45", ls=(0, (1, 1.6)), lw=0.8, zorder=0)
        a.annotate(f"{fixed[c]:.2f}", xy=(0.99, fixed[c]), xycoords=("axes fraction", "data"),
                   xytext=(-1, 2), textcoords="offset points", ha="right", fontsize=5.2,
                   color="0.35")
        FC.bar_line(a)
        a.axhline(0, color="0.85", lw=0.5, zorder=0)
        a.set_title(c.replace(" (mouse)", "") + (" · sections" if "mouse" in c else " · donors"),
                    loc="right", fontsize=5.6, color="0.35")
        a.set_xlabel("labelled target donors" if "mouse" not in c else "labelled mouse sections",
                     fontsize=6)
        if i == 0:
            a.set_ylabel("per-slide Spearman (median)", fontsize=6)
        FC.panel(a, "abc"[i], x=-0.30, y=1.10, size=8.0)
    fig.text(0.5, 0.018, "dotted grey = the fixed recipe (0 target labels, unsupervised DAN); "
             "dotted light = the 0.35 pre-declared bar", ha="center", fontsize=5.2, color="0.4")
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.30, top=0.87)
    FC.save(fig, "84f_label_cost", tight=False)


if __name__ == "__main__":
    main()
