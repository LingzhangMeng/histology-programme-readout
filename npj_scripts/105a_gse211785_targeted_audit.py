#!/usr/bin/env python3
"""
105a_gse211785_targeted_audit.py — exploratory geometry, composition and between-section analysis.

Uses frozen 98a/98b/98d objects without new model fitting. The secondary between-section endpoint is
Spearman correlation of section mean observed and predicted scores across 13 image-paired donors,
with a Disease-only confounding sensitivity. Deposited cell-type labels are used verbatim.

Outputs (prefix 105a_): section audit, composition, cell-type score summary, between-section scores/
summary, covariate associations, input manifest, and npj_plots/105a_gse211785_targeted_audit.{pdf,jpeg}.
Env: /home/meng/envs/sidish_env/bin/python. Seed=0; N_BOOT=5000. Parallelism: not needed; 13 donors.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import fig_common as FC
from config import DATASET, NPJ, NPJ_TABLES, SEED

OUT_T = Path(NPJ_TABLES)
PROJECT = Path(NPJ)
DATA = Path(DATASET)
N_BOOT = 5000
MODELS = ["zero_shot_kpmp", "zero_shot_pooled", "dan_fixed_d256_lam1",
          "dan_selected_d512_lam3", "within_LODO"]
MODEL_LABEL = {"zero_shot_kpmp": "KPMP ridge", "zero_shot_pooled": "pooled ridge",
               "dan_fixed_d256_lam1": "fixed DAN", "dan_selected_d512_lam3": "selected DAN",
               "within_LODO": "within reference"}
INPUTS: set[Path] = set()


def read_table(name: str) -> pd.DataFrame:
    path = OUT_T / name
    INPUTS.add(path)
    return pd.read_csv(path)


def bootstrap_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    rng = np.random.default_rng(SEED)
    values = []
    n = len(x)
    for _ in range(N_BOOT):
        index = rng.integers(0, n, n)
        if len(np.unique(x[index])) > 1 and len(np.unique(y[index])) > 1:
            values.append(stats.spearmanr(x[index], y[index]).statistic)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), len(values)


def load_composition(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metadata_path = DATA / "GSE211785" / "GSE211785_ST_metadata.txt.gz"
    INPUTS.add(metadata_path)
    metadata = pd.read_csv(metadata_path, sep=None, engine="python")
    metadata["barcode"] = metadata["Unnamed: 0"].astype(str).str.replace(r"_[0-9]+$", "", regex=True)
    merged = scores.merge(metadata[["orig.ident", "barcode", "Status", "celltype"]],
                          left_on=["sample", "barcode"], right_on=["orig.ident", "barcode"],
                          how="left", validate="one_to_one")
    assert len(merged) == len(scores) == 37143
    assert not merged.celltype.isna().any()
    assert (merged.condition == merged.Status).all()
    counts = merged.groupby(["sample", "celltype"]).size().rename("n_spots").reset_index()
    totals = counts.groupby("sample").n_spots.transform("sum")
    counts["fraction"] = counts.n_spots / totals
    rows = []
    for sample, group in counts.groupby("sample"):
        p = group.fraction.to_numpy(float)
        entropy = float(-np.sum(p * np.log(p)))
        rows.append(dict(sample=sample, n_celltypes=int(len(group)),
                         composition_entropy=entropy,
                         effective_celltypes=float(np.exp(entropy)),
                         dominant_celltype=group.loc[group.fraction.idxmax(), "celltype"],
                         dominant_celltype_fraction=float(group.fraction.max())))
    section = pd.DataFrame(rows)
    score_rows = []
    for scope, frame in [("All", merged)] + list(merged.groupby("condition")):
        for celltype, group in frame.groupby("celltype"):
            score_rows.append(dict(scope=scope, celltype=celltype, n_spots=len(group),
                                   n_sections=group["sample"].nunique(),
                                   mean_score=float(group.score_full_resid.mean()),
                                   median_score=float(group.score_full_resid.median()),
                                   sd_score=float(group.score_full_resid.std())))
    return counts, section, pd.DataFrame(score_rows)


def between_section(predictions: pd.DataFrame):
    section_scores = predictions.groupby(["model", "donor", "sample", "condition"], as_index=False).agg(
        observed_mean=("score_full_resid", "mean"), predicted_mean=("prediction", "mean"),
        n_spots=("barcode", "size"))
    assert len(section_scores) == len(MODELS) * 13
    rows = []
    for model in MODELS:
        frame = section_scores[section_scores.model == model]
        for scope, current in [("All", frame), ("Disease_only", frame[frame.condition == "Disease"])]:
            x = current.observed_mean.to_numpy(float)
            y = current.predicted_mean.to_numpy(float)
            lo, hi, valid = bootstrap_spearman(x, y)
            rows.append(dict(model=model, model_label=MODEL_LABEL[model], scope=scope,
                             n_donors=len(current), n_disease=int((current.condition == "Disease").sum()),
                             n_control=int((current.condition == "Control").sum()),
                             spearman=float(stats.spearmanr(x, y).statistic),
                             bootstrap_ci_lo=lo, bootstrap_ci_hi=hi, n_bootstrap_valid=valid,
                             endpoint_status="secondary_exploratory_E1"))
    return section_scores, pd.DataFrame(rows)


def section_audit(predictions, tiles, geometry, composition, reliability, qc):
    m104a = importlib.import_module("104a_cohort_feasibility")
    within = []
    for (model, sample), group in predictions.groupby(["model", "sample"]):
        within.append(dict(model=model, sample=sample,
                           within_section_spearman=float(stats.spearmanr(
                               group.score_full_resid, group.prediction).statistic)))
    within = pd.DataFrame(within).pivot(index="sample", columns="model", values="within_section_spearman")
    moran = []
    for sample, group in tiles.groupby("sample"):
        moran.append(dict(sample=sample, moran_i=m104a.morans_i(
            group.score_full_resid.to_numpy(float), group[["pxl_row", "pxl_col"]].to_numpy(float))))
    base = predictions[predictions.model == "dan_fixed_d256_lam1"].groupby(
        ["sample", "donor", "condition"], as_index=False).agg(
            observed_mean=("score_full_resid", "mean"), n_spots=("barcode", "size"))
    audit = base.merge(pd.DataFrame(moran), on="sample", validate="one_to_one")
    audit = audit.merge(within.reset_index(), on="sample", validate="one_to_one")
    audit = audit.merge(geometry, left_on="sample", right_on="accession", suffixes=("", "_geometry"),
                        validate="one_to_one")
    audit = audit.merge(composition, on="sample", validate="one_to_one")
    audit = audit.merge(reliability[["section", "split_half_r"]], left_on="sample", right_on="section",
                        validate="one_to_one").drop(columns="section")
    qc_columns = ["section", "score_sd_resid", "score_iqr_resid", "depth_rho",
                  "median_total_counts", "median_n_genes", "programme_coverage"]
    audit = audit.merge(qc[qc_columns], left_on="sample", right_on="section",
                        validate="one_to_one").drop(columns="section")
    assert len(audit) == 13 and audit.donor.nunique() == 13
    assert audit.condition.value_counts().to_dict() == {"Disease": 11, "Control": 2}
    assert audit.transform_max_abs_error.max() < 0.2
    assert audit.field_um.nunique() == 1
    return audit


def covariate_associations(audit: pd.DataFrame) -> pd.DataFrame:
    covariates = ["on_tissue_frac", "transform_max_abs_error", "crop_px", "moran_i",
                  "score_sd_resid", "score_iqr_resid", "depth_rho", "split_half_r",
                  "median_total_counts", "median_n_genes", "programme_coverage", "n_celltypes",
                  "composition_entropy", "effective_celltypes", "dominant_celltype_fraction"]
    rows = []
    for outcome in ["dan_fixed_d256_lam1", "within_LODO"]:
        for covariate in covariates:
            current = audit[[outcome, covariate]].dropna()
            rho = (float(stats.spearmanr(current[covariate], current[outcome]).statistic)
                   if len(current) >= 4 and current[covariate].nunique() > 1 else np.nan)
            rows.append(dict(outcome=outcome, outcome_label=MODEL_LABEL[outcome], covariate=covariate,
                             n_donors=len(current), spearman=rho,
                             analysis_status="exploratory_covariate_scan_no_exclusion"))
    return pd.DataFrame(rows)


def write_manifest():
    rows = []
    for path in sorted(INPUTS):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        try:
            display = str(path.relative_to(PROJECT))
        except ValueError:
            display = str(path)
        rows.append(dict(path=display, size_bytes=path.stat().st_size, sha256=digest.hexdigest()))
    pd.DataFrame(rows).to_csv(OUT_T / "105a_input_manifest.csv", index=False)


def make_figure(audit, between_summary, composition_counts):
    FC.journal_style(base=6.3)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    colours = [FC.M_ZERO, FC.M_POOL, FC.M_FIX, FC.M_SEED, FC.M_CEIL]

    ax = axes[0, 0]
    x = np.arange(len(MODELS))
    all_rows = between_summary[between_summary.scope == "All"].set_index("model").loc[MODELS]
    disease_rows = between_summary[between_summary.scope == "Disease_only"].set_index("model").loc[MODELS]
    for i, model in enumerate(MODELS):
        row = all_rows.loc[model]
        ax.errorbar(i - 0.08, row.spearman,
                    yerr=[[row.spearman - row.bootstrap_ci_lo], [row.bootstrap_ci_hi - row.spearman]],
                    fmt="o", ms=4, capsize=2, lw=0.7, color=colours[i])
        ax.scatter(i + 0.10, disease_rows.loc[model].spearman, marker="s", s=18,
                   facecolors="none", edgecolors=colours[i], linewidths=0.8)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL[m] for m in MODELS], rotation=35, ha="right",
                       rotation_mode="anchor", fontsize=5.2)
    ax.set_ylabel("between-section Spearman")
    ax.set_title("filled = all 13; open = 11 Disease", loc="right", fontsize=5.2, color="0.35")
    FC.panel(ax, "a", x=-0.20, y=1.04)

    ax = axes[0, 1]
    for condition, marker in [("Disease", "o"), ("Control", "s")]:
        current = audit[audit.condition == condition]
        scatter = ax.scatter(current.on_tissue_frac, current.dan_fixed_d256_lam1,
                             c=current.moran_i, cmap="viridis", marker=marker, s=24,
                             edgecolor="white", linewidth=0.35, label=condition, zorder=3)
    ax.set_xlabel("on-tissue fraction")
    ax.set_ylabel("fixed-DAN within-section Spearman")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.legend(frameon=False, fontsize=5.0, loc="lower left")
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02, fraction=0.05)
    colorbar.set_label("Moran's I", fontsize=5.5)
    colorbar.ax.tick_params(labelsize=4.8)
    FC.panel(ax, "b", x=-0.17, y=1.04)

    ax = axes[1, 0]
    top = (composition_counts.groupby("celltype").n_spots.sum().nlargest(6).index.tolist())
    order = audit.sort_values(["condition", "composition_entropy"], ascending=[False, True])["sample"].tolist()
    bottom = np.zeros(len(order))
    palette = list(FC.CP["jama"]) + list(FC.CP["science"])
    for j, celltype in enumerate(top + ["Other"]):
        values = []
        for sample in order:
            group = composition_counts[composition_counts["sample"] == sample]
            value = (float(group.loc[group.celltype == celltype, "fraction"].sum())
                     if celltype != "Other" else float(group.loc[~group.celltype.isin(top), "fraction"].sum()))
            values.append(value)
        ax.bar(np.arange(len(order)), values, bottom=bottom, width=0.82, color=palette[j],
               edgecolor="none", label=celltype)
        bottom += np.asarray(values)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([s.replace("_ST", "") for s in order], rotation=45, ha="right",
                       rotation_mode="anchor", fontsize=4.7)
    ax.set_ylabel("deposited cell-type fraction")
    ax.set_ylim(0, 1)
    composition_handles, composition_labels = ax.get_legend_handles_labels()
    FC.panel(ax, "c", x=-0.16, y=1.04)

    ax = axes[1, 1]
    for condition, marker in [("Disease", "o"), ("Control", "s")]:
        current = audit[audit.condition == condition]
        ax.scatter(current.composition_entropy, current.dan_fixed_d256_lam1,
                   s=18 + 45 * current.dominant_celltype_fraction, marker=marker,
                   color=FC.M_FIX if condition == "Disease" else FC.M_POOL,
                   alpha=0.8, edgecolor="white", linewidth=0.35, label=condition)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_xlabel("cell-type Shannon entropy")
    ax.set_ylabel("fixed-DAN within-section Spearman")
    ax.set_title("point size = dominant-type fraction", loc="right", fontsize=5.2, color="0.35")
    ax.legend(frameon=False, fontsize=5.0, loc="lower left")
    FC.panel(ax, "d", x=-0.17, y=1.04)

    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.20, top=0.95, wspace=0.42, hspace=0.58)
    fig.legend(composition_handles, composition_labels, frameon=False, fontsize=4.4, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.005), borderpad=0.1,
               labelspacing=0.25, handletextpad=0.35, columnspacing=0.7)
    FC.save(fig, "105a_gse211785_targeted_audit", tight=False)


def main():
    scores = read_table("98a_gse211785_spot_scores.csv")
    predictions = read_table("98d_gse211785_predictions.csv")
    tiles = read_table("98b_gse211785_tile_index.csv")
    geometry = read_table("98b_gse211785_tile_geometry.csv")
    reliability = read_table("104b_label_reliability_per_section.csv")
    qc = read_table("104a_section_molecular_qc.csv")
    assert set(predictions.model) == set(MODELS)
    composition_counts, composition_section, celltype_scores = load_composition(scores)
    section_scores, between_summary = between_section(predictions)
    audit = section_audit(predictions, tiles, geometry, composition_section, reliability, qc)
    associations = covariate_associations(audit)
    composition_counts.to_csv(OUT_T / "105a_gse211785_celltype_composition.csv", index=False)
    celltype_scores.to_csv(OUT_T / "105a_gse211785_celltype_score_summary.csv", index=False)
    section_scores.to_csv(OUT_T / "105a_gse211785_between_section_scores.csv", index=False)
    between_summary.to_csv(OUT_T / "105a_gse211785_between_section_summary.csv", index=False)
    audit.to_csv(OUT_T / "105a_gse211785_section_audit.csv", index=False)
    associations.to_csv(OUT_T / "105a_gse211785_covariate_association.csv", index=False)
    write_manifest()
    make_figure(audit, between_summary, composition_counts)
    print("\n" + between_summary.round(5).to_string(index=False), flush=True)
    print("\nStrongest absolute exploratory covariate associations:")
    print(associations.assign(abs_rho=lambda x: x.spearman.abs()).sort_values(
        ["outcome", "abs_rho"], ascending=[True, False]).groupby("outcome").head(6).round(4).to_string(index=False),
        flush=True)


if __name__ == "__main__":
    main()
