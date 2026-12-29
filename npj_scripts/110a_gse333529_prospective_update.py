#!/usr/bin/env python3
"""
110a_gse333529_prospective_update.py — reliability and nine-cohort feasibility update.

Computes unchanged 70a split-half reliability for P1–P4, validates raw rows against 109a, then appends
the frozen 109e result to the 104a cohort table. One prospective concordant cohort is reported as such;
it does not complete the required five-new-cohort validation. Outputs prefix 110a_ plus PDF/JPEG.
Env: spatial Python; four reliability workers with single-threaded BLAS.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

import fig_common as FC
from config import DATASET, NPJ_TABLES, P1_TABLES, SEED

GSE = Path(DATASET) / "GSE333529"
OUT_T = Path(NPJ_TABLES)
N_BOOT = 10_000
m70a = importlib.import_module("70a_label_reliability")
m109a = importlib.import_module("109a_gse333529_spot_scores")


def compute_reliability(prefix, expected, up, down):
    with gzip.open(GSE / f"{prefix}_matrix.mtx.gz", "rb") as handle:
        matrix = scipy.io.mmread(handle).tocsc()
    barcodes = pd.read_csv(GSE / f"{prefix}_barcodes.tsv.gz", header=None)[0].astype(str).to_numpy()
    features = pd.read_csv(GSE / f"{prefix}_features.tsv.gz", sep="\t", header=None)
    symbols = features[1].astype(str).to_numpy()
    C = sp.csr_matrix(matrix.T.astype(np.float32))
    pos = m109a.read_positions(GSE / f"{prefix}_tissue_positions.csv.gz").set_index("barcode")
    common = pd.Index(barcodes).intersection(pos.index)
    C = C[pd.Index(barcodes).get_indexer(common)]
    pos = pos.loc[common]
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = (total >= 200) & (pos.in_tissue.to_numpy() == 1)
    C = C[keep].tocsr()
    retained = pos.index.astype(str).to_numpy()[keep]
    assert retained.tolist() == expected.barcode.astype(str).tolist()
    np.testing.assert_array_equal(np.asarray(C.sum(1)).ravel(), expected.total_counts.to_numpy())
    y1, y2 = m70a.half_scores(C, symbols, up, down, SEED)
    rho = float(stats.spearmanr(y1, y2).statistic)
    return dict(cohort="GSE333529", section=expected["sample"].iloc[0], n_spots=len(expected),
                split_half_r=rho)


def boot(x, y):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        index = rng.integers(0, len(x), len(x))
        if len(np.unique(x[index])) > 1 and len(np.unique(y[index])) > 1:
            values.append(stats.spearmanr(x[index], y[index]).statistic)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def new_cohort_row(reliability):
    scores = pd.read_csv(OUT_T / "109a_gse333529_spot_scores.csv")
    summary = pd.read_csv(OUT_T / "109a_gse333529_sample_summary.csv")
    models = pd.read_csv(OUT_T / "109e_gse333529_validation_summary.csv").set_index("model")
    split = float(reliability.split_half_r.median())
    section_counts = scores.groupby("sample").total_counts.median()
    section_genes = scores.groupby("sample").n_genes.median()
    section_iqr = scores.groupby("sample").score_full_resid.quantile(0.75) - scores.groupby("sample").score_full_resid.quantile(0.25)
    fixed = float(models.loc["dan_fixed_d256_lam1", "spearman_per_sample_median"])
    ridge = float(models.loc["zero_shot_pooled", "spearman_per_sample_median"])
    reference = float(models.loc["within_LODO", "spearman_per_sample_median"])
    return dict(cohort="GSE333529", role="prospective_external_small", n_model_sections=4, n_model_donors=4,
        dan_fixed_median=fixed, pooled_ridge_median=ridge, adapted_minus_ridge=fixed-ridge,
        within_cohort_reference=reference, reference_unit="section_donor_folds",
        reference_at_or_above_0_35=reference >= 0.35, dan_at_or_above_0_35=fixed >= 0.35,
        evidence_status="prospective_single_cohort_concordant_not_full_validation",
        fixed_source="109e_gse333529_validation_summary.csv", ridge_source="109e_gse333529_validation_summary.csv",
        reference_source="109e_gse333529_validation_summary.csv",
        caveat="Four donors; 3/4 positive DAN-ridge delta, sign p=0.3125 and CI spans zero; P4 delta negative.",
        n_reliability_sections=4, split_half_r=split, spearman_brown_reliability=2*split/(1+split),
        reliability_scope="matched_model_sections", reliability_source="110a_gse333529_reliability.csv",
        n_molecular_sections=4, n_spots_pseudospots=len(scores), programme_genes_min=736, programme_genes_max=736,
        programme_coverage_min=736/760, programme_coverage_max=736/760,
        median_section_counts=float(section_counts.median()), median_section_detected_genes=float(section_genes.median()),
        median_section_score_sd=float(summary.sd_score_resid.median()), min_section_score_sd=float(summary.sd_score_resid.min()),
        max_section_score_sd=float(summary.sd_score_resid.max()), median_section_score_iqr=float(section_iqr.median()),
        median_depth_rho=float(summary.depth_rho.median()), max_abs_depth_rho=float(summary.depth_rho.abs().max()),
        median_moran_i=float(summary.morans_I_full.median()), n_sections_moran=4,
        feasibility_quadrant="reference_high_dan_high")


def make_figure(cohorts):
    FC.journal_style(base=6.5)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    FC.bar_line(ax)
    FC.bar_line(ax, horiz=True)
    ax.axhline(0, color="0.85", lw=0.5)
    ax.axvline(0, color="0.85", lw=0.5)
    old = cohorts[cohorts.cohort != "GSE333529"]
    ax.scatter(old.within_cohort_reference, old.dan_fixed_median, s=27, color="0.65",
               edgecolor="white", linewidth=0.4, label="previous eight cohorts")
    new = cohorts[cohorts.cohort == "GSE333529"].iloc[0]
    ax.scatter(new.within_cohort_reference, new.dan_fixed_median, s=70, marker="*", color=FC.M_FIX,
               edgecolor="white", linewidth=0.5, label="prospective GSE333529", zorder=4)
    ax.annotate("GSE333529", (new.within_cohort_reference, new.dan_fixed_median), xytext=(-68, 8),
                textcoords="offset points", fontsize=6, color=FC.M_FIX)
    ax.set_xlabel("within-cohort empirical reference")
    ax.set_ylabel("fixed DAN per-section Spearman")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    FC.save(fig, "110a_prospective_feasibility_update", tight=True)


def main():
    programme = pd.read_csv(P1_TABLES / "31c_conserved_program.csv")
    up = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    scores = pd.read_csv(OUT_T / "109a_gse333529_spot_scores.csv")
    prefixes = sorted(scores.accession.unique())
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=4)(delayed(compute_reliability)(p, scores[scores.accession == p].reset_index(drop=True), up, down)
                              for p in prefixes)
    reliability = pd.DataFrame(rows)
    reliability.to_csv(OUT_T / "110a_gse333529_reliability.csv", index=False)
    base = pd.read_csv(OUT_T / "104a_cohort_feasibility.csv")
    assert "GSE333529" not in set(base.cohort)
    new = new_cohort_row(reliability)
    cohorts = pd.concat([base, pd.DataFrame([new])[base.columns]], ignore_index=True)
    assert len(cohorts) == 9 and cohorts.n_model_sections.sum() == 96
    x = cohorts.within_cohort_reference.to_numpy(float)
    y = cohorts.dan_fixed_median.to_numpy(float)
    lo, hi = boot(x, y)
    external = cohorts[cohorts.role != "development"]
    quadrants = cohorts.feasibility_quadrant.value_counts().to_dict()
    association = pd.DataFrame([dict(n_cohorts=9, spearman_reference_vs_dan=float(stats.spearmanr(x, y).statistic),
        bootstrap_ci_lo=lo, bootstrap_ci_hi=hi, n_non_development=len(external),
        spearman_non_development=float(stats.spearmanr(external.within_cohort_reference, external.dan_fixed_median).statistic),
        n_reference_high_dan_high=quadrants.get("reference_high_dan_high", 0),
        n_reference_low_dan_low=quadrants.get("reference_low_dan_low", 0),
        n_discordant=int(((cohorts.reference_at_or_above_0_35) != (cohorts.dan_at_or_above_0_35)).sum()),
        prospective_new_cohorts=1, prospective_concordant_cohorts=1,
        confirmatory_status="1_of_minimum_5_new_cohorts; full prospective validation incomplete")])
    sensitivity = []
    for omitted in [None] + cohorts.cohort.tolist():
        current = cohorts if omitted is None else cohorts[cohorts.cohort != omitted]
        sensitivity.append(dict(omitted_cohort="none_full_analysis" if omitted is None else omitted,
                                n_cohorts=len(current), spearman=float(stats.spearmanr(
                                    current.within_cohort_reference, current.dan_fixed_median).statistic)))
    cohorts.to_csv(OUT_T / "110a_prospective_feasibility_cohorts.csv", index=False)
    association.to_csv(OUT_T / "110a_prospective_feasibility_association.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(OUT_T / "110a_prospective_feasibility_sensitivity.csv", index=False)
    make_figure(cohorts)
    print(reliability.round(5).to_string(index=False))
    print(association.round(6).to_string(index=False))
    print(cohorts[cohorts.cohort == "GSE333529"][["cohort", "dan_fixed_median", "pooled_ridge_median",
          "within_cohort_reference", "split_half_r", "feasibility_quadrant"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
