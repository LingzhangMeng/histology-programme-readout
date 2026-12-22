#!/usr/bin/env python3
"""
86f_kpmp_open_clinical_endpoint.py — participant-level CLINICAL anchor for the fixed recipe,
from the KPMP Atlas v2 OPEN-ACCESS clinical table (no DUA required).

Provenance (see npj_docs/CLINICAL_ENDPOINT_PUBLIC_KPMP.md for the full audit):
  KPMP-Scientific/KPMP-Atlas-v2 (MIT), pathways/KPMP_v2_data/Metadata/
  20250606_OpenAccessClinicalData.csv, pinned commit bca48da6, sha256 b0b8d8df…, 705 x 20.
  Citation: KPMP Atlas v2 bioRxiv 10.1101/2025.09.26.678707 · data DOI 10.48698/16dd-vj20.

Cohort: the 23 KPMP slides / 22 donors already used as the training domain (GSE183456). GSM title
= Participant ID; the four Indiana University nephrectomy references ship as IU-F59 / IU-F52 /
IU-M61 / IU-M32 and appear in the clinical file as F59 / F52 / M61 / M32. 21/22 donors resolve;
baseline eGFR exists for 15 (6/6 AKI, 9/10 DKD, 0/6 Reference) — so the eGFR analyses are the 15
disease donors, and the Reference donors cannot enter them.

Per donor:
  molecular = mean of the donor's per-slide programme score    (56a mean_full_resid)
  predicted = mean of the donor's per-slide fixed-recipe prediction (84d_calibration_perslide.csv)
  slide_rho = the donor's mean per-slide Spearman               (84d)
  group     = the GEO `disease` label of 56a (Reference / DKD / AKI; asserted 6 / 10 / 6) —
              never a hand-typed participant list

Statistics (n = 15 is small, so non-parametric everywhere and the CI is a bootstrap):
  * Spearman of baseline eGFR with predicted and with molecular score (n = 15)
  * the same within DKD (n = 9) and within AKI (n = 6) — the pooled number mixes two ontologies
  * proteinuria bin (ordinal, n = 11) with predicted and molecular
  * DKD vs AKI contrast (Mann–Whitney) on predicted and molecular
  * predicted vs molecular at the donor level, all 22 donors, for reference
Every p-value is named with its null (Spearman: no monotone association; MWU: same distribution).

This is an EXPLORATORY participant-level anchor, not a validated clinical endpoint: 15 donors,
one timepoint, two disease ontologies, binned exposure variables.

Inputs : npj_obj/KPMP_clinical/20250606_OpenAccessClinicalData.csv (fetched + sha256-checked on
         first run), npj_tables/56a_kpmp_spot_summary.csv, npj_tables/84d_calibration_perslide.csv
Outputs (prefix 86f_):
  npj_tables/86f_kpmp_clinical_donor_table.csv   one row per donor (22)
  npj_tables/86f_kpmp_clinical_association.csv   the association tests
  npj_plots/86f_kpmp_clinical_endpoint.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seed = 0 (bootstrap).
Parallelism: not needed — 22 donors.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ, SEED  # noqa: E402
import fig_common as FC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
CLIN_DIR = f"{OBJ}/KPMP_clinical"
CLIN_CSV = f"{CLIN_DIR}/20250606_OpenAccessClinicalData.csv"
CLIN_URL = ("https://raw.githubusercontent.com/KPMP-Scientific/KPMP-Atlas-v2/"
            "bca48da639a99e22786e37c134334612e97042c5/pathways/KPMP_v2_data/Metadata/"
            "20250606_OpenAccessClinicalData.csv")
CLIN_SHA = "b0b8d8df58c8c990f30ef1edbd380dedf202f49bf232c6464e5bbfbffb60cfff"

# the four IU nephrectomy references: GEO title vs the clinical-file ID
ALIAS = {"IU-F59": "F59", "IU-F52": "F52", "IU-M61": "M61", "IU-M32": "M32"}
DISEASE_SHORT = {"Reference": "Reference", "Diabetic Kidney Disease (DKD)": "DKD",
                 "Acute Kidney Injury (AKI)": "AKI"}
PROT_BIN = {"<150 mg/g cr": 1.0, "150 to <500 mg/g cr": 2.0, "500 to <1000 mg/g cr": 3.0,
            ">=1000 mg/g cr": 4.0}
N_BOOT = 5000


def ensure_clinical():
    """Fetch the open-access table once and verify its sha256."""
    os.makedirs(CLIN_DIR, exist_ok=True)
    if not os.path.exists(CLIN_CSV):
        import urllib.request
        print(f"[fetch] {CLIN_URL}", flush=True)
        urllib.request.urlretrieve(CLIN_URL, CLIN_CSV)
    h = hashlib.sha256(open(CLIN_CSV, "rb").read()).hexdigest()
    assert h == CLIN_SHA, f"clinical table sha256 mismatch: {h}"
    c = pd.read_csv(CLIN_CSV)
    c.columns = [x.strip() for x in c.columns]
    return c


def boot_spearman(x, y):
    rng = np.random.default_rng(SEED)
    v = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            v.append(stats.spearmanr(x[i], y[i]).statistic)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def spearman_row(name, x, y):
    r = stats.spearmanr(x, y)
    lo, hi = boot_spearman(np.asarray(x, float), np.asarray(y, float))
    return dict(association=name, n=int(len(x)), spearman=round(float(r.statistic), 4),
                ci_lo=round(lo, 4), ci_hi=round(hi, 4), p=round(float(r.pvalue), 4),
                null="no monotone association (2-sided Spearman)",
                note="")


def main():
    t0 = time.time()
    clin = ensure_clinical()
    clin["Participant ID"] = clin["Participant ID"].astype(str)

    k = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_summary.csv")[["gsm", "title", "disease",
                                                          "mean_full_resid"]]
    k["participant"] = k.title.astype(str).str.split("/").str[0].map(lambda t: ALIAS.get(t, t))
    cal = pd.read_csv(f"{OUT_T}/84d_calibration_perslide.csv")
    cal = cal[cal.cohort == "KPMP"][["slide", "spearman", "pred_mean", "n_spots"]]
    k = k.rename(columns={"gsm": "slide"}).merge(cal, on="slide", how="left")
    assert k.pred_mean.notna().all(), "84d perslide table is missing KPMP rows"

    don = (k.groupby("participant")
             .agg(n_slides=("slide", "nunique"), n_spots=("n_spots", "sum"),
                  molecular=("mean_full_resid", "mean"),
                  predicted=("pred_mean", "mean"),
                  slide_rho=("spearman", "mean"),
                  geo_disease=("disease", "first"))
             .reset_index())
    assert len(don) == 22, len(don)

    keep = ["Participant ID", "Enrollment Category", "Primary Adjudicated Category", "Sex",
            "Age (Years) (Binned)", "KDIGO Stage", "Baseline eGFR (ml/min/1.73m2)",
            "Proteinuria (mg) (Binned)", "Albuminuria (mg) (Binned)", "A1c (%) (Binned)",
            "Diabetes History", "Hypertension History"]
    c = clin[keep].rename(columns={
        "Participant ID": "participant", "Enrollment Category": "enrollment",
        "Primary Adjudicated Category": "adjudicated", "Sex": "sex",
        "Age (Years) (Binned)": "age_bin", "KDIGO Stage": "kdigo_stage",
        "Baseline eGFR (ml/min/1.73m2)": "egfr",
        "Proteinuria (mg) (Binned)": "proteinuria_bin",
        "Albuminuria (mg) (Binned)": "albuminuria_bin",
        "A1c (%) (Binned)": "a1c_bin",
        "Diabetes History": "dm_history", "Hypertension History": "htn_history"})
    d = don.merge(c, on="participant", how="left")
    # the GEO `disease` label is the grouping — never a hand-typed participant list
    d["geo_disease"] = d.geo_disease.map(DISEASE_SHORT)
    assert d.geo_disease.value_counts().to_dict() == {"DKD": 10, "AKI": 6, "Reference": 6}, \
        d.geo_disease.value_counts().to_dict()
    d["proteinuria_ord"] = d.proteinuria_bin.map(PROT_BIN)
    d.to_csv(f"{OUT_T}/86f_kpmp_clinical_donor_table.csv", index=False)
    print(f"[in] {len(d)} donors · eGFR n={int(d.egfr.notna().sum())} · "
          f"proteinuria n={int(d.proteinuria_ord.notna().sum())}", flush=True)
    print(d[["participant", "geo_disease", "n_slides", "molecular", "predicted", "egfr",
             "proteinuria_bin"]].round(3).to_string(index=False), flush=True)

    rows = []
    e = d[d.egfr.notna()]
    rows.append(spearman_row("eGFR vs predicted (all with eGFR)", e.egfr, e.predicted))
    rows.append(spearman_row("eGFR vs molecular (all with eGFR)", e.egfr, e.molecular))
    for g in ["DKD", "AKI"]:
        s = e[e.geo_disease == g]
        if len(s) >= 5:
            rows.append(spearman_row(f"eGFR vs predicted ({g})", s.egfr, s.predicted))
            rows.append(spearman_row(f"eGFR vs molecular ({g})", s.egfr, s.molecular))
    p = d[d.proteinuria_ord.notna()]
    rows.append(spearman_row("proteinuria bin vs predicted", p.proteinuria_ord, p.predicted))
    rows.append(spearman_row("proteinuria bin vs molecular", p.proteinuria_ord, p.molecular))
    rows.append(spearman_row("predicted vs molecular (all 22 donors)", d.molecular, d.predicted))

    g1, g2 = e[e.geo_disease == "DKD"], e[e.geo_disease == "AKI"]
    for col in ["predicted", "molecular", "egfr"]:
        u = stats.mannwhitneyu(g1[col], g2[col])
        rows.append(dict(association=f"DKD vs AKI — {col}", n=int(len(g1) + len(g2)),
                         spearman=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                         p=round(float(u.pvalue), 4),
                         null="same distribution (2-sided Mann–Whitney)",
                         note=f"DKD n={len(g1)} median {g1[col].median():.3f} · "
                              f"AKI n={len(g2)} median {g2[col].median():.3f}"))
    assoc = pd.DataFrame(rows)
    assoc.to_csv(f"{OUT_T}/86f_kpmp_clinical_association.csv", index=False)
    print("\n" + assoc.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- figure
    FC.journal_style()
    col = {"DKD": FC.CP["jama"][0], "AKI": FC.CP["jama"][1], "Reference": FC.CP["jama"][2]}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.5))

    for j, (v, lab) in enumerate([("predicted", "predicted score"),
                                  ("molecular", "molecular score")]):
        a = ax[j]
        s = d[d.egfr.notna()]
        for g in ["DKD", "AKI"]:
            gg = s[s.geo_disease == g]
            a.scatter(gg.egfr, gg[v], s=16, color=col[g], linewidths=0, label=g, zorder=3)
        r = stats.spearmanr(s.egfr, s[v])
        a.set_xlabel("baseline eGFR (ml/min/1.73 m$^2$)", fontsize=6)
        a.set_ylabel(lab, fontsize=6)
        a.text(0.03, 0.97, f"$\\rho$ {r.statistic:+.2f}\np {r.pvalue:.3f}, n {len(s)}",
               transform=a.transAxes, va="top", ha="left", fontsize=5.4, color="0.25")
        a.set_title(lab.title(), loc="right", fontsize=5.8, color="0.35")
        FC.panel(a, "ab"[j], x=-0.30, y=1.10, size=8.0)
        if j == 0:
            a.legend(frameon=False, fontsize=5.2, handletextpad=0.2, borderpad=0.1,
                     labelspacing=0.25, loc="lower left")

    a = ax[2]
    bins = [1, 2, 3, 4]
    for k2, g in enumerate(["DKD", "AKI"]):
        s = d[(d.geo_disease == g) & d.proteinuria_ord.notna()]
        a.scatter(s.proteinuria_ord + (k2 - 0.5) * 0.14, s.predicted, s=16, color=col[g],
                  linewidths=0, label=g, zorder=3)
    means = d.dropna(subset=["proteinuria_ord"]).groupby("proteinuria_ord").predicted.mean()
    a.plot(means.index, means.to_numpy(), color="0.35", lw=0.8, zorder=2)
    a.set_xticks(bins)
    a.set_xticklabels(["<150", "150–500", "500–1000", "≥1000"], fontsize=5.2, rotation=25)
    a.set_xlabel("proteinuria (mg/g creatinine, binned)", fontsize=6)
    a.set_ylabel("predicted score", fontsize=6)
    a.set_title("proteinuria", loc="right", fontsize=5.8, color="0.35")
    FC.panel(a, "c", x=-0.30, y=1.10, size=8.0)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.235, top=0.88)
    FC.save(fig, "86f_kpmp_clinical_endpoint", tight=False)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
