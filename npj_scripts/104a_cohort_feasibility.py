#!/usr/bin/env python3
"""
104a_cohort_feasibility.py — exploratory eight-cohort feasibility and molecular-QC analysis.

Reads frozen score and model-result tables without retraining or changing any predictions. Requires
the verified 104b per-section reliability table for model-matched reliability integration. Molecular
QC covers all 93 retained capture units; original fixed-DAN summaries cover the 92 image-evaluable
units. The continuous within-cohort empirical reference is the primary feasibility axis. The 0.35
split is a secondary post hoc description, never an exclusion rule or validated cutoff.

Outputs (prefix 104a_):
  npj_tables/104a_section_molecular_qc.csv
  npj_tables/104a_model_per_section.csv
  npj_tables/104a_cohort_feasibility.csv
  npj_tables/104a_feasibility_association.csv
  npj_tables/104a_feasibility_sensitivity.csv
  npj_tables/104a_input_manifest.csv
  npj_plots/104a_cohort_feasibility.{pdf,jpeg}
Env: /home/meng/envs/sidish_env/bin/python. Seed = 0. Parallelism: not needed; 132,592 rows.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.neighbors import NearestNeighbors

import fig_common as FC
from config import KNN_K_VISIUM, NPJ, NPJ_PLOTS, NPJ_TABLES, SEED

OUT_T = Path(NPJ_TABLES)
OUT_P = Path(NPJ_PLOTS)
PROJECT = Path(NPJ)
BAR = 0.35
N_BOOT = 10_000
N_PROGRAMME = 760
COHORTS = ["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226",
           "GSE206306", "GSE300895", "GSE211785"]
DEVELOPMENT = {"KPMP", "GSE250138", "GSE304669"}
MAIN_EXTERNAL = {"GSE307817", "GSE317226"}
SCORE_SOURCES = {
    "KPMP": ("56a_kpmp_spot_scores.csv", "56a_kpmp_spot_summary.csv", "gsm", "depth_rho_raw"),
    "GSE250138": ("57a_gse250138_spot_scores.csv", "57a_gse250138_sample_summary.csv", "accession", "depth_rho"),
    "GSE304669": ("61a_gse304669_spot_scores.csv", "61a_gse304669_sample_summary.csv", "accession", "depth_rho"),
    "GSE307817": ("77a_gse307817_spot_scores.csv", "77a_gse307817_sample_summary.csv", "accession", "depth_rho"),
    "GSE317226": ("83b_gse317226_pseudospot_scores.csv", "83b_gse317226_sample_summary.csv", "accession", "depth_rho"),
    "GSE206306": ("88c_gse206306_spot_scores.csv", "88c_gse206306_sample_summary.csv", "accession", "depth_rho"),
    "GSE300895": ("88d_gse300895_pseudospot_scores.csv", "88d_gse300895_sample_summary.csv", "accession", "depth_rho"),
    "GSE211785": ("98a_gse211785_spot_scores.csv", "98a_gse211785_sample_summary.csv", "accession", "depth_rho"),
}
REFERENCE_UNITS = {
    "KPMP": "donor",
    "GSE250138": "section_donor_folds",
    "GSE304669": "section_donor_folds",
    "GSE307817": "section_block_folds",
    "GSE317226": "section_donor_folds",
    "GSE206306": "capture_unit_donor_folds_mixed_caveat",
    "GSE300895": "section_donor_folds",
    "GSE211785": "section_donor_folds",
}
CAVEATS = {
    "KPMP": "Reference is donor-level; fixed-DAN headline is section-level; two sections share one donor.",
    "GSE250138": "Twenty-three sections nest within seven donors.",
    "GSE304669": "Four donors; donor-level inference has coarse resolution.",
    "GSE307817": "Twelve sections nest within five independently held-out blocks.",
    "GSE317226": "Four donors; donor-level inference has coarse resolution.",
    "GSE206306": "One capture unit pools donor kidneys; donor-fold reference is not a clean capture-unit reference.",
    "GSE300895": "Three donors; descriptive estimates are imprecise.",
    "GSE211785": "Molecular QC uses 14 samples; reference and model summaries use 13 image-paired donors.",
}
INPUTS: set[Path] = set()


def read_table(name: str) -> pd.DataFrame:
    path = OUT_T / name
    INPUTS.add(path)
    return pd.read_csv(path)


def morans_i(values: np.ndarray, coords: np.ndarray, k: int = KNN_K_VISIUM) -> float:
    n = len(values)
    if n < k + 1 or not np.isfinite(values).all() or np.std(values) == 0:
        return np.nan
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    neighbours = nn.kneighbors(coords, return_distance=False)[:, 1:]
    W = sp.csr_matrix((np.ones(n * k, np.float32),
                       (np.repeat(np.arange(n), k), neighbours.ravel())), shape=(n, n))
    z = values - values.mean()
    return float((n / W.sum()) * (z @ (W @ z)) / (z @ z))


def section_qc() -> pd.DataFrame:
    rows = []
    for cohort in COHORTS:
        score_name, summary_name, section_col, depth_source = SCORE_SOURCES[cohort]
        scores = read_table(score_name)
        summary = read_table(summary_name)
        n_col = "n_spots" if "n_spots" in summary else "n_pseudospots"
        keep = [section_col, n_col, "n_up", "n_down", depth_source]
        if "morans_I_full" in summary:
            keep.append("morans_I_full")
        source = summary[keep].rename(columns={
            section_col: "section", n_col: "n_spots_source", depth_source: "depth_rho_source"})
        cohort_rows = []
        for section, group in scores.groupby(section_col, sort=True):
            values = group.score_full_resid.to_numpy(float)
            coords = (group[["pxl_row", "pxl_col"]].to_numpy(float)
                      if {"pxl_row", "pxl_col"}.issubset(group.columns) else None)
            depth = stats.spearmanr(group.score_full, np.log1p(group.total_counts)).statistic
            cohort_rows.append(dict(
                cohort=cohort,
                section=str(section),
                n_spots=int(len(group)),
                median_total_counts=float(group.total_counts.median()),
                q25_total_counts=float(group.total_counts.quantile(0.25)),
                q75_total_counts=float(group.total_counts.quantile(0.75)),
                median_n_genes=float(group.n_genes.median()),
                score_sd_resid=float(np.std(values, ddof=1)),
                score_iqr_resid=float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
                depth_rho=float(depth),
                moran_i=(morans_i(values, coords) if coords is not None else np.nan),
            ))
        current = pd.DataFrame(cohort_rows).merge(source, on="section", validate="one_to_one")
        assert (current.n_spots == current.n_spots_source).all(), cohort
        rounding_tolerance = 0.00051 if cohort != "GSE211785" else 1e-8
        assert np.max(np.abs(current.depth_rho - current.depth_rho_source)) < rounding_tolerance, cohort
        if "morans_I_full" in current:
            assert np.max(np.abs(current.moran_i - current.morans_I_full)) <= 0.00000051, cohort
        current["programme_genes"] = current.n_up + current.n_down
        current["programme_coverage"] = current.programme_genes / N_PROGRAMME
        rows.append(current)
    out = pd.concat(rows, ignore_index=True)
    assert len(out) == 93 and out.n_spots.sum() == 132592
    assert not out[["cohort", "section"]].isna().any().any()
    assert not out.duplicated(["cohort", "section"]).any()
    numeric = out.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy()).any()
    return out


def model_per_section() -> pd.DataFrame:
    rows = []

    def add(cohort: str, model: str, frame: pd.DataFrame, section: str, value: str, source: str):
        rows.append(pd.DataFrame({
            "cohort": cohort,
            "section": frame[section].astype(str).to_numpy(),
            "model": model,
            "spearman": frame[value].to_numpy(float),
            "source_table": source,
        }))

    fixed_dev = read_table("76b_dan_wide_per_slide.csv")
    for cohort in ["KPMP", "GSE250138", "GSE304669"]:
        group = fixed_dev[fixed_dev.target == cohort]
        add(cohort, "dan_fixed", group, "slide", "spearman", "76b_dan_wide_per_slide.csv")
    for cohort, name in [("GSE250138", "57c_gse250138_zeroshot_persample.csv"),
                         ("GSE304669", "61c_gse304669_transfer_persample.csv")]:
        frame = read_table(name)
        group = frame[frame.model == "phikon_within_cohort_LODO"]
        add(cohort, "within_reference", group, "sample", "spearman", name)
    for cohort, name in [("GSE307817", "77d_gse307817_validation_persample.csv"),
                         ("GSE317226", "83e_gse317226_validation_persample.csv")]:
        frame = read_table(name)
        for model, tag in [("dan_fixed", "dan_d256"), ("pooled_ridge", "zero_shot_pooled"),
                           ("within_reference", "within_LODO")]:
            add(cohort, model, frame[frame.model == tag], "sample", "spearman", name)
    frame = read_table("90b_new_cohort_validation_persample.csv")
    for cohort in ["GSE206306", "GSE300895"]:
        current = frame[frame.cohort == cohort]
        for model, tag in [("dan_fixed", "dan_d256"), ("pooled_ridge", "zero_shot_pooled"),
                           ("within_reference", "within_LODO")]:
            add(cohort, model, current[current.model == tag], "sample", "spearman",
                "90b_new_cohort_validation_persample.csv")
    predictions = read_table("98d_gse211785_predictions.csv")
    model_map = {"dan_fixed_d256_lam1": "dan_fixed", "zero_shot_pooled": "pooled_ridge",
                 "within_LODO": "within_reference"}
    predictions = predictions[predictions.model.isin(model_map)]
    for (tag, section), group in predictions.groupby(["model", "sample"], sort=True):
        rho = stats.spearmanr(group.score_full_resid, group.prediction).statistic
        rows.append(pd.DataFrame([dict(
            cohort="GSE211785", section=str(section), model=model_map[tag], spearman=float(rho),
            source_table="98d_gse211785_predictions.csv")]))
    out = pd.concat(rows, ignore_index=True)
    assert len(out[out.model == "dan_fixed"]) == 92
    assert out[out.model == "dan_fixed"].section.nunique() == 92
    assert not out.duplicated(["cohort", "section", "model"]).any()
    return out


def reliability_sections() -> pd.DataFrame:
    frame = read_table("104b_label_reliability_per_section.csv")
    for cohort in ["GSE250138", "GSE304669"]:
        summary = read_table(SCORE_SOURCES[cohort][1])
        mapping = dict(zip(summary.gsm.astype(str), summary.accession.astype(str)))
        mask = frame.cohort == cohort
        mapped = frame.loc[mask, "section"].astype(str).map(mapping)
        assert mapped.notna().all(), cohort
        frame.loc[mask, "section"] = mapped.to_numpy()
    return frame


def summary_value(name: str, model: str, column: str = "spearman_per_sample_median",
                  key_column: str = "model", cohort: str | None = None) -> float:
    frame = read_table(name)
    if cohort is not None and "cohort" in frame:
        frame = frame[frame.cohort == cohort]
    row = frame[frame[key_column] == model]
    assert len(row) == 1, (name, model, len(row))
    return float(row[column].iloc[0])


def cohort_table(qc: pd.DataFrame, per_section: pd.DataFrame) -> pd.DataFrame:
    aggregate = qc.groupby("cohort").agg(
        n_molecular_sections=("section", "nunique"),
        n_spots_pseudospots=("n_spots", "sum"),
        programme_genes_min=("programme_genes", "min"),
        programme_genes_max=("programme_genes", "max"),
        programme_coverage_min=("programme_coverage", "min"),
        programme_coverage_max=("programme_coverage", "max"),
        median_section_counts=("median_total_counts", "median"),
        median_section_detected_genes=("median_n_genes", "median"),
        median_section_score_sd=("score_sd_resid", "median"),
        min_section_score_sd=("score_sd_resid", "min"),
        max_section_score_sd=("score_sd_resid", "max"),
        median_section_score_iqr=("score_iqr_resid", "median"),
        median_depth_rho=("depth_rho", "median"),
        max_abs_depth_rho=("depth_rho", lambda x: float(np.max(np.abs(x)))),
        median_moran_i=("moran_i", "median"),
        n_sections_moran=("moran_i", "count"),
    )
    donors = read_table("84a_donor_level_inference.csv").set_index("cohort").n_donors
    reliability_per = reliability_sections()
    fixed_dev_summary = read_table("76b_dan_wide_confirm_summary.csv")
    rows = []
    for cohort in COHORTS:
        fixed_per_section = per_section[(per_section.cohort == cohort) &
                                        (per_section.model == "dan_fixed")].spearman
        if cohort in DEVELOPMENT:
            selected = fixed_dev_summary[(fixed_dev_summary.target == cohort) &
                                         (fixed_dev_summary.width == 256) &
                                         (fixed_dev_summary.lam == 1.0)]
            assert len(selected) == 1
            fixed = float(selected.ens_spearman_per_sample.iloc[0])
            fixed_source = "76b_dan_wide_confirm_summary.csv"
        else:
            source = {"GSE307817": "77d_gse307817_validation_summary.csv",
                      "GSE317226": "83e_gse317226_validation_summary.csv",
                      "GSE206306": "90b_new_cohort_validation_summary.csv",
                      "GSE300895": "90b_new_cohort_validation_summary.csv",
                      "GSE211785": "98d_gse211785_validation_summary.csv"}[cohort]
            tag = "dan_fixed_d256_lam1" if cohort == "GSE211785" else "dan_d256"
            fixed = summary_value(source, tag, cohort=cohort)
            fixed_source = source
        assert abs(float(fixed_per_section.median()) - fixed) <= 0.00011, cohort

        if cohort == "KPMP":
            reference = summary_value("56f_phikon_summary.csv", "phikon_raw",
                                      "spearman_per_donor_median", key_column="feature")
            reference_source = "56f_phikon_summary.csv"
        elif cohort == "GSE250138":
            reference = summary_value("57c_gse250138_zeroshot_summary.csv",
                                      "phikon_within_cohort_LODO")
            reference_source = "57c_gse250138_zeroshot_summary.csv"
        elif cohort == "GSE304669":
            reference = summary_value("61c_gse304669_transfer_summary.csv",
                                      "phikon_within_cohort_LODO")
            reference_source = "61c_gse304669_transfer_summary.csv"
        else:
            reference = summary_value(fixed_source, "within_LODO", cohort=cohort)
            reference_source = fixed_source

        if cohort in DEVELOPMENT:
            ridge = np.nan
            ridge_source = "not_available_source_matched_on_disk"
        else:
            ridge = summary_value(fixed_source, "zero_shot_pooled", cohort=cohort)
            ridge_source = fixed_source
        role = ("development" if cohort in DEVELOPMENT else
                "main_external" if cohort in MAIN_EXTERNAL else "later_external")
        n_donors = (13 if cohort == "GSE211785" else donors.get(cohort, np.nan))
        fixed_keys = per_section[(per_section.cohort == cohort) &
                                 (per_section.model == "dan_fixed")].section
        current_reliability = reliability_per[(reliability_per.cohort == cohort) &
                                              (reliability_per.section.isin(fixed_keys))]
        assert len(current_reliability) == len(fixed_per_section)
        split_half = float(current_reliability.split_half_r.median())
        full_reliability = 2 * split_half / (1 + split_half)
        reliability_source = ("70a_label_reliability_per_slide.csv" if cohort in DEVELOPMENT
                              else "104b_label_reliability_per_section.csv")
        rows.append(dict(
            cohort=cohort,
            role=role,
            n_model_sections=int(len(fixed_per_section)),
            n_model_donors=n_donors,
            dan_fixed_median=fixed,
            pooled_ridge_median=ridge,
            adapted_minus_ridge=fixed - ridge if np.isfinite(ridge) else np.nan,
            within_cohort_reference=reference,
            reference_unit=REFERENCE_UNITS[cohort],
            reference_at_or_above_0_35=bool(reference >= BAR),
            dan_at_or_above_0_35=bool(fixed >= BAR),
            evidence_status="E1_post_hoc_descriptive",
            fixed_source=fixed_source,
            ridge_source=ridge_source,
            reference_source=reference_source,
            caveat=CAVEATS[cohort],
            n_reliability_sections=int(len(current_reliability)),
            split_half_r=split_half,
            spearman_brown_reliability=full_reliability,
            reliability_scope="matched_model_sections",
            reliability_source=reliability_source,
        ))
    out = pd.DataFrame(rows).merge(aggregate.reset_index(), on="cohort", validate="one_to_one")
    out["feasibility_quadrant"] = np.select(
        [out.reference_at_or_above_0_35 & out.dan_at_or_above_0_35,
         out.reference_at_or_above_0_35 & ~out.dan_at_or_above_0_35,
         ~out.reference_at_or_above_0_35 & out.dan_at_or_above_0_35],
        ["reference_high_dan_high", "reference_high_dan_low", "reference_low_dan_high"],
        default="reference_low_dan_low")
    assert len(out) == 8 and out.n_model_sections.sum() == 92
    assert out.n_molecular_sections.sum() == 93 and out.n_spots_pseudospots.sum() == 132592
    return out


def bootstrap_association(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    rng = np.random.default_rng(SEED)
    values = []
    n = len(x)
    for _ in range(N_BOOT):
        index = rng.integers(0, n, n)
        if len(np.unique(x[index])) > 1 and len(np.unique(y[index])) > 1:
            values.append(stats.spearmanr(x[index], y[index]).statistic)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), len(values)


def association_tables(cohorts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = cohorts.within_cohort_reference.to_numpy(float)
    y = cohorts.dan_fixed_median.to_numpy(float)
    rho = float(stats.spearmanr(x, y).statistic)
    lo, hi, valid = bootstrap_association(x, y)
    quadrants = cohorts.feasibility_quadrant.value_counts().to_dict()
    external = cohorts[cohorts.role != "development"]
    external_quadrants = external.feasibility_quadrant.value_counts().to_dict()
    association = pd.DataFrame([dict(
        analysis="post_hoc_cohort_level_descriptive",
        evidence_status="E1",
        n_cohorts=len(cohorts),
        spearman_reference_vs_dan=rho,
        bootstrap_ci_lo=lo,
        bootstrap_ci_hi=hi,
        n_bootstrap_valid=valid,
        n_non_development_cohorts=len(external),
        spearman_reference_vs_dan_non_development=float(stats.spearmanr(
            external.within_cohort_reference, external.dan_fixed_median).statistic),
        spearman_reliability_vs_reference=float(stats.spearmanr(
            cohorts.split_half_r, cohorts.within_cohort_reference).statistic),
        spearman_reliability_vs_dan=float(stats.spearmanr(
            cohorts.split_half_r, cohorts.dan_fixed_median).statistic),
        n_reference_high_dan_high=quadrants.get("reference_high_dan_high", 0),
        n_reference_high_dan_low=quadrants.get("reference_high_dan_low", 0),
        n_reference_low_dan_high=quadrants.get("reference_low_dan_high", 0),
        n_reference_low_dan_low=quadrants.get("reference_low_dan_low", 0),
        n_non_development_reference_high_dan_high=external_quadrants.get("reference_high_dan_high", 0),
        n_non_development_reference_low_dan_low=external_quadrants.get("reference_low_dan_low", 0),
        threshold_status="exploratory_secondary_no_exclusion",
    )])
    sensitivity_rows = []
    for omitted in [None] + COHORTS:
        current = cohorts if omitted is None else cohorts[cohorts.cohort != omitted]
        sensitivity_rows.append(dict(
            omitted_cohort="none_full_analysis" if omitted is None else omitted,
            n_cohorts=len(current),
            spearman_reference_vs_dan=float(stats.spearmanr(
                current.within_cohort_reference, current.dan_fixed_median).statistic),
        ))
    return association, pd.DataFrame(sensitivity_rows)


def write_manifest():
    rows = []
    for path in sorted(INPUTS):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        rows.append(dict(path=str(path.relative_to(PROJECT)), size_bytes=path.stat().st_size,
                         sha256=digest.hexdigest()))
    pd.DataFrame(rows).to_csv(OUT_T / "104a_input_manifest.csv", index=False)


def make_figure(cohorts: pd.DataFrame, qc: pd.DataFrame, reliability: pd.DataFrame):
    FC.journal_style(base=6.4)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    palette = list(FC.CP["jama"]) + list(FC.CP["science"])
    colours = {c: palette[i] for i, c in enumerate(COHORTS)}
    offsets = {"KPMP": (-50, 8), "GSE250138": (5, 5), "GSE304669": (5, -12),
               "GSE307817": (5, 5), "GSE317226": (-48, 6), "GSE206306": (5, 5),
               "GSE300895": (8, 6), "GSE211785": (5, 5)}

    ax = axes[0, 0]
    FC.bar_line(ax)
    FC.bar_line(ax, horiz=True)
    ax.axhline(0, color="0.85", lw=0.5, zorder=0)
    ax.axvline(0, color="0.85", lw=0.5, zorder=0)
    for _, row in cohorts.iterrows():
        ax.scatter(row.within_cohort_reference, row.dan_fixed_median, s=27,
                   color=colours[row.cohort], edgecolor="white", linewidth=0.4, zorder=3)
        ax.annotate(FC.COH_LAB[row.cohort],
                    (row.within_cohort_reference, row.dan_fixed_median),
                    xytext=offsets[row.cohort], textcoords="offset points", fontsize=5.2)
    ax.set_xlim(-0.14, 0.93)
    ax.set_ylim(-0.11, 0.76)
    ax.set_xlabel("within-cohort empirical reference")
    ax.set_ylabel("fixed DAN per-section Spearman")
    rho = stats.spearmanr(cohorts.within_cohort_reference, cohorts.dan_fixed_median).statistic
    ax.text(0.03, 0.96, f"cohort Spearman = {rho:.3f} (exploratory)", transform=ax.transAxes,
            va="top", fontsize=5.4, color="0.3")
    FC.panel(ax, "a", x=-0.20, y=1.04)

    ax = axes[0, 1]
    FC.bar_line(ax)
    ax.axhline(0, color="0.85", lw=0.5, zorder=0)
    model_style = {"dan_fixed": (FC.M_FIX, -0.17, "fixed DAN"),
                   "pooled_ridge": (FC.M_POOL, 0.0, "pooled ridge"),
                   "within_reference": (FC.M_CEIL, 0.17, "within reference")}
    for i, cohort in enumerate(COHORTS):
        row = cohorts[cohorts.cohort == cohort].iloc[0]
        for model, (colour, shift, _) in model_style.items():
            column = {"dan_fixed": "dan_fixed_median", "pooled_ridge": "pooled_ridge_median",
                      "within_reference": "within_cohort_reference"}[model]
            if np.isfinite(row[column]):
                ax.scatter(i + shift, row[column], s=15, color=colour, linewidth=0, zorder=3)
    for model, (colour, _, label) in model_style.items():
        ax.scatter([], [], s=15, color=colour, label=label)
    ax.set_xticks(range(len(COHORTS)))
    ax.set_xticklabels([FC.COH_LAB[c] for c in COHORTS], rotation=38, ha="right",
                       rotation_mode="anchor", fontsize=5.0)
    ax.set_ylabel("cohort median Spearman")
    ax.legend(frameon=False, fontsize=4.9, loc="upper left", borderpad=0.1,
              handletextpad=0.25, labelspacing=0.25)
    FC.panel(ax, "b", x=-0.17, y=1.04)

    rng = np.random.default_rng(SEED)
    for panel, frame, column, label in [
            ("c", reliability, "split_half_r", "programme split-half correlation"),
            ("d", qc, "depth_rho", "Spearman(score, log counts)")]:
        ax = axes[1, 0] if panel == "c" else axes[1, 1]
        for i, cohort in enumerate(COHORTS):
            values = frame.loc[frame.cohort == cohort, column].to_numpy(float)
            xx = i + rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(xx, values, s=5, color=colours[cohort], alpha=0.62, linewidth=0, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color="k", lw=0.8, zorder=4)
        if panel == "d":
            ax.axhline(0, color="0.8", lw=0.5, zorder=0)
        ax.set_xticks(range(len(COHORTS)))
        ax.set_xticklabels([FC.COH_LAB[c] for c in COHORTS], rotation=38, ha="right",
                           rotation_mode="anchor", fontsize=5.0)
        ax.set_ylabel(label)
        ax.set_title("section values; bar = median", loc="right", fontsize=5.0, color="0.35")
        FC.panel(ax, panel, x=-0.20 if panel == "c" else -0.17, y=1.04)

    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.12, top=0.95, wspace=0.34, hspace=0.55)
    FC.save(fig, "104a_cohort_feasibility", tight=False)


def main():
    qc = section_qc()
    per_section = model_per_section()
    cohorts = cohort_table(qc, per_section)
    association, sensitivity = association_tables(cohorts)
    qc.to_csv(OUT_T / "104a_section_molecular_qc.csv", index=False)
    per_section.to_csv(OUT_T / "104a_model_per_section.csv", index=False)
    cohorts.to_csv(OUT_T / "104a_cohort_feasibility.csv", index=False)
    association.to_csv(OUT_T / "104a_feasibility_association.csv", index=False)
    sensitivity.to_csv(OUT_T / "104a_feasibility_sensitivity.csv", index=False)
    reliability = reliability_sections()
    fixed_keys = per_section[per_section.model == "dan_fixed"][["cohort", "section"]]
    matched_reliability = reliability.merge(fixed_keys, on=["cohort", "section"], validate="one_to_one")
    assert len(matched_reliability) == 92
    write_manifest()
    make_figure(cohorts, qc, matched_reliability)
    columns = ["cohort", "n_model_sections", "dan_fixed_median", "pooled_ridge_median",
               "within_cohort_reference", "adapted_minus_ridge", "split_half_r",
               "median_section_score_sd", "median_depth_rho", "median_moran_i",
               "feasibility_quadrant"]
    print("\n" + cohorts[columns].round(5).to_string(index=False), flush=True)
    print("\n" + association.to_string(index=False), flush=True)
    print("\n" + sensitivity.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
