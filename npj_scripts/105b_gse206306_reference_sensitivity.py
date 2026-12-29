#!/usr/bin/env python3
"""
105b_gse206306_reference_sensitivity.py — exploratory capture-unit reference sensitivities.

Fits only within-GSE206306 RidgeCV references using frozen Phikon features. Compares the existing
90b donor-fold reference with (1) leave-one-capture-unit-out over all 10 units and (2) donor-disjoint
unit evaluation over units with complete donor maps. DAN and all published predictions are unchanged.

Outputs (prefix 105b_): fold status, per-unit/summary reference metrics, predictions, QC associations,
input manifest, and npj_plots/105b_gse206306_reference_sensitivity.{pdf,jpeg}.
Env: /home/meng/envs/spatial/bin/python. Alphas=np.logspace(-1,4,11), seed=0, N_BOOT=5000.
Parallelism: three fold threads with single-threaded BLAS; no nested parallelism.
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

import fig_common as FC
from config import NPJ, NPJ_OBJ, NPJ_TABLES, SEED

OUT_T = Path(NPJ_TABLES)
PROJECT = Path(NPJ)
ALPHAS = np.logspace(-1, 4, 11)
N_BOOT = 5000
N_JOBS = 3
MODELS = ["existing_donor_fold", "leave_one_capture_unit_out", "donor_disjoint_capture_unit"]
INPUTS: set[Path] = set()


def read_table(name: str) -> pd.DataFrame:
    path = OUT_T / name
    INPUTS.add(path)
    return pd.read_csv(path)


def unit_map(index: pd.DataFrame):
    units = sorted(index.accession.unique())
    labels = {unit: f"U{i + 1:02d}" for i, unit in enumerate(units)}
    donors, missing, complete = {}, {}, {}
    for unit, group in index.groupby("accession"):
        values = group.donor.fillna("NA").astype(str).str.strip()
        unknown = values.str.upper().isin(["", "NA", "NAN", "<NA>"])
        missing[unit] = int(unknown.sum())
        donors[unit] = set(values[~unknown]) - {"NA", "nan", "<NA>"}
        complete[unit] = not unknown.any() and bool(donors[unit])
    return labels, donors, missing, complete


def fit_fold(mode, test_unit, index, E, labels, donors, missing, complete):
    unit = index.accession.to_numpy()
    test = unit == test_unit
    if mode == "leave_one_capture_unit_out":
        train = ~test
        train_units = sorted(set(unit[train]))
        reason = ""
    else:
        if not complete[test_unit]:
            return None, dict(model=mode, unit=test_unit, unit_label=labels[test_unit],
                              eligible=False, n_train_units=0, n_train_spots=0,
                              n_test_spots=int(test.sum()), n_test_unknown_donor=missing[test_unit],
                              exclusion_reason="incomplete_donor_map_in_test_unit")
        eligible_units = [u for u in sorted(set(unit)) if u != test_unit and complete[u] and
                          donors[u].isdisjoint(donors[test_unit])]
        train = np.isin(unit, eligible_units)
        train_units = eligible_units
        reason = "" if len(eligible_units) >= 2 and train.sum() >= 100 else "insufficient_verified_training_units"
    if reason or len(train_units) < 2 or train.sum() < 100:
        return None, dict(model=mode, unit=test_unit, unit_label=labels[test_unit], eligible=False,
                          n_train_units=len(train_units), n_train_spots=int(train.sum()),
                          n_test_spots=int(test.sum()), n_test_unknown_donor=missing[test_unit],
                          exclusion_reason=reason or "insufficient_verified_training_units")
    scaler = StandardScaler().fit(E[train])
    model = RidgeCV(alphas=ALPHAS).fit(scaler.transform(E[train]),
                                       index.score_full_resid.to_numpy(float)[train])
    prediction = model.predict(scaler.transform(E[test]))
    current = index.loc[test, ["accession", "barcode", "score_full_resid"]].copy()
    current.insert(0, "model", mode)
    current["prediction"] = prediction
    current["n_train_units"] = len(train_units)
    current["n_train_spots"] = int(train.sum())
    status = dict(model=mode, unit=test_unit, unit_label=labels[test_unit], eligible=True,
                  n_train_units=len(train_units), n_train_spots=int(train.sum()),
                  n_test_spots=int(test.sum()), n_test_unknown_donor=missing[test_unit],
                  exclusion_reason="")
    return current, status


def bootstrap_median(values: np.ndarray):
    values = np.asarray(values, float)
    rng = np.random.default_rng(SEED)
    samples = np.median(rng.choice(values, size=(N_BOOT, len(values)), replace=True), axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def per_unit_metrics(predictions, existing, index, labels, qc, reliability):
    rows = []
    for model in ["leave_one_capture_unit_out", "donor_disjoint_capture_unit"]:
        for unit in sorted(index.accession.unique()):
            current = predictions[(predictions.model == model) & (predictions.accession == unit)]
            rho = (float(stats.spearmanr(current.score_full_resid, current.prediction).statistic)
                   if len(current) else np.nan)
            rows.append(dict(model=model, unit=unit, unit_label=labels[unit],
                             n_spots=int((index.accession == unit).sum()),
                             n_evaluable_spots=(len(current) if len(current) else np.nan),
                             spearman=rho))
    for unit in sorted(index.accession.unique()):
        current = existing[existing["sample"] == unit]
        assert len(current) == 1
        rows.append(dict(model="existing_donor_fold", unit=unit, unit_label=labels[unit],
                         n_spots=int((index.accession == unit).sum()), n_evaluable_spots=np.nan,
                         spearman=float(current.spearman.iloc[0])))
    per_unit = pd.DataFrame(rows)
    qc_columns = qc[["section", "n_spots", "score_sd_resid", "score_iqr_resid", "depth_rho",
                     "moran_i", "median_total_counts", "median_n_genes"]].rename(
                         columns={"section": "unit", "n_spots": "n_spots_qc"})
    per_unit = per_unit.merge(qc_columns, on="unit", validate="many_to_one")
    assert (per_unit.n_spots == per_unit.n_spots_qc).all()
    per_unit = per_unit.drop(columns="n_spots_qc")
    per_unit = per_unit.merge(reliability[["section", "split_half_r"]].rename(columns={"section": "unit"}),
                              on="unit", validate="many_to_one")
    existing_values = existing.set_index("sample").spearman
    per_unit["existing_reference_spearman"] = per_unit.unit.map(existing_values)
    per_unit["delta_vs_existing"] = per_unit.spearman - per_unit.existing_reference_spearman
    return per_unit


def summarise(per_unit):
    rows = []
    for model in MODELS:
        current = per_unit[per_unit.model == model]
        values = current.spearman.dropna().to_numpy(float)
        lo, hi = bootstrap_median(values)
        delta = current.delta_vs_existing.dropna().to_numpy(float)
        rows.append(dict(model=model, n_units_total=len(current), n_units_evaluable=len(values),
                         n_units_missing=int(current.spearman.isna().sum()),
                         median_spearman=float(np.median(values)), bootstrap_ci_lo=lo,
                         bootstrap_ci_hi=hi, median_delta_vs_existing=float(np.median(delta)),
                         n_delta_positive=int((delta > 0).sum()),
                         analysis_status="exploratory_reference_sensitivity_E1"))
    return pd.DataFrame(rows)


def qc_associations(per_unit):
    covariates = ["split_half_r", "score_sd_resid", "score_iqr_resid", "depth_rho", "moran_i",
                  "n_spots", "median_total_counts", "median_n_genes"]
    rows = []
    for model in MODELS:
        current = per_unit[per_unit.model == model]
        for covariate in covariates:
            frame = current[["spearman", covariate]].dropna()
            rho = (float(stats.spearmanr(frame[covariate], frame.spearman).statistic)
                   if len(frame) >= 4 and frame[covariate].nunique() > 1 else np.nan)
            rows.append(dict(model=model, covariate=covariate, n_units=len(frame), spearman=rho,
                             analysis_status="exploratory_no_unit_exclusion"))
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
    pd.DataFrame(rows).to_csv(OUT_T / "105b_input_manifest.csv", index=False)


def make_figure(per_unit, summary):
    FC.journal_style(base=6.2)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.55, 1, 1]))
    colours = {"existing_donor_fold": FC.M_ZERO, "leave_one_capture_unit_out": FC.M_FIX,
               "donor_disjoint_capture_unit": FC.M_POOL}
    labels = {"existing_donor_fold": "existing donor-fold",
              "leave_one_capture_unit_out": "leave-unit-out",
              "donor_disjoint_capture_unit": "donor-disjoint unit"}
    unit_order = sorted(per_unit.unit.unique())
    unit_labels = per_unit.drop_duplicates("unit").set_index("unit").unit_label

    ax = axes[0]
    FC.bar_line(ax)
    ax.axhline(0, color="0.8", lw=0.5)
    for i, unit in enumerate(unit_order):
        current = per_unit[per_unit.unit == unit]
        values = current.spearman.dropna()
        if len(values) > 1:
            ax.plot([i] * len(values), values, color="0.85", lw=0.5, zorder=0)
        for model in MODELS:
            value = current.loc[current.model == model, "spearman"].iloc[0]
            if np.isfinite(value):
                ax.scatter(i, value, s=17, color=colours[model], linewidth=0, zorder=3)
    for model in MODELS:
        ax.scatter([], [], s=17, color=colours[model], label=labels[model])
    ax.set_xticks(range(len(unit_order)))
    ax.set_xticklabels([unit_labels[u] for u in unit_order], rotation=45, ha="right",
                       rotation_mode="anchor", fontsize=5.0)
    ax.set_ylabel("within-cohort reference Spearman")
    ax.legend(frameon=False, fontsize=4.5, loc="lower left", borderpad=0.1, labelspacing=0.25)
    FC.panel(ax, "a", x=-0.17, y=1.05)

    current = per_unit[per_unit.model == "leave_one_capture_unit_out"]
    for ax, covariate, xlabel in [(axes[1], "split_half_r", "split-half correlation"),
                                  (axes[2], "depth_rho", "Spearman(score, log counts)")]:
        scatter = ax.scatter(current[covariate], current.spearman, c=current.score_sd_resid,
                             cmap="viridis", s=25, edgecolor="white", linewidth=0.35, zorder=3)
        for row in current.itertuples():
            offset = (-24, 3) if covariate == "depth_rho" and row.unit_label == "U10" else (3, 3)
            ax.annotate(row.unit_label, (getattr(row, covariate), row.spearman),
                        xytext=offset, textcoords="offset points", fontsize=4.4)
        ax.axhline(0, color="0.8", lw=0.5)
        x_values = current[covariate].to_numpy(float)
        x_pad = 0.14 * (x_values.max() - x_values.min())
        ax.set_xlim(x_values.min() - x_pad, x_values.max() + x_pad)
        ax.margins(y=0.13)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("leave-unit-out Spearman")
        rho = stats.spearmanr(current[covariate], current.spearman).statistic
        ax.set_title(f"unit Spearman = {rho:.3f} (exploratory)", loc="right", fontsize=5.0, color="0.35")
    FC.panel(axes[1], "b", x=-0.24, y=1.05)
    FC.panel(axes[2], "c", x=-0.24, y=1.05)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.23, top=0.90, wspace=0.48)
    FC.save(fig, "105b_gse206306_reference_sensitivity", tight=False)


def main():
    index_all = read_table("89a_new_cohorts_tile_index.csv")
    index = index_all[index_all.cohort == "GSE206306"].reset_index(drop=True)
    feature_path = Path(NPJ_OBJ) / "GSE206306" / "feats" / "phikon_raw.npy"
    INPUTS.add(feature_path)
    E = np.load(feature_path).astype(np.float32)
    assert len(index) == len(E) == 11695 and np.isfinite(E).all()
    scores = read_table("88c_gse206306_spot_scores.csv")
    key_check = index[["accession", "barcode", "score_full_resid"]].merge(
        scores[["accession", "barcode", "score_full_resid"]],
        on=["accession", "barcode"], suffixes=("_index", "_scores"), validate="one_to_one")
    assert len(key_check) == len(index) == len(scores)
    np.testing.assert_allclose(key_check.score_full_resid_index, key_check.score_full_resid_scores,
                               rtol=0, atol=0)
    labels, donors, missing, complete = unit_map(index)
    assert sorted(labels) == sorted(index.accession.unique()) and len(labels) == 10
    assert sum(complete.values()) == 8

    from joblib import Parallel, delayed
    jobs = [(mode, unit) for mode in ["leave_one_capture_unit_out", "donor_disjoint_capture_unit"]
            for unit in sorted(index.accession.unique())]
    results = Parallel(n_jobs=N_JOBS, backend="threading")(
        delayed(fit_fold)(mode, unit, index, E, labels, donors, missing, complete)
        for mode, unit in jobs)
    predictions = pd.concat([r[0] for r in results if r[0] is not None], ignore_index=True)
    status = pd.DataFrame([r[1] for r in results])
    assert len(status) == 20 and status.eligible.sum() == 18
    assert len(predictions[predictions.model == "leave_one_capture_unit_out"]) == 11695

    existing_frame = read_table("90b_new_cohort_validation_persample.csv")
    existing = existing_frame[(existing_frame.cohort == "GSE206306") &
                              (existing_frame.model == "within_LODO")]
    qc = read_table("104a_section_molecular_qc.csv")
    qc = qc[qc.cohort == "GSE206306"]
    reliability = read_table("104b_label_reliability_per_section.csv")
    reliability = reliability[reliability.cohort == "GSE206306"]
    per_unit = per_unit_metrics(predictions, existing, index, labels, qc, reliability)
    summary = summarise(per_unit)
    associations = qc_associations(per_unit)
    assert len(per_unit) == 30 and per_unit[per_unit.model == "existing_donor_fold"].spearman.notna().all()
    assert abs(per_unit[per_unit.model == "existing_donor_fold"].spearman.median() - 0.2526) < 0.00011
    status.to_csv(OUT_T / "105b_gse206306_fold_status.csv", index=False)
    predictions.to_csv(OUT_T / "105b_gse206306_reference_predictions.csv", index=False)
    per_unit.to_csv(OUT_T / "105b_gse206306_reference_per_unit.csv", index=False)
    summary.to_csv(OUT_T / "105b_gse206306_reference_summary.csv", index=False)
    associations.to_csv(OUT_T / "105b_gse206306_qc_association.csv", index=False)
    write_manifest()
    make_figure(per_unit, summary)
    print("\n" + status.to_string(index=False), flush=True)
    print("\n" + summary.round(5).to_string(index=False), flush=True)
    print("\n" + associations.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
