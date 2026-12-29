#!/usr/bin/env python3
"""
109e_gse333529_external_evaluation.py — unblind labels only after 109d prediction-hash verification.

Computes evaluation-only within-LODO ridge, per-donor Spearman, paired fixed-DAN-minus-pooled-ridge
primary inference (exact one-sided sign; 5000 donor bootstraps) and secondary between-section means.
Outputs validation summary/predictions/paired table and PDF/JPEG. Env: spatial Python; CPU evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import fig_common as FC
from config import NPJ_OBJ, NPJ_TABLES, SEED

OUT_T = Path(NPJ_TABLES)
ALPHAS = np.logspace(-1, 4, 11)
N_BOOT = 5000
MODELS = ["zero_shot_kpmp", "zero_shot_pooled", "dan_fixed_d256_lam1", "within_LODO"]
LABELS = {"zero_shot_kpmp": "KPMP ridge", "zero_shot_pooled": "pooled ridge",
          "dan_fixed_d256_lam1": "fixed DAN", "within_LODO": "within reference"}


def paired_stats(delta):
    rng = np.random.default_rng(SEED)
    boot = np.median(rng.choice(delta, size=(N_BOOT, len(delta)), replace=True), axis=1)
    return dict(n_donors=len(delta), median_delta=float(np.median(delta)),
                n_positive=int((delta > 0).sum()),
                exact_one_sided_sign_p=float(stats.binomtest(int((delta > 0).sum()), len(delta), 0.5,
                                                             alternative="greater").pvalue),
                boot_ci_lo=float(np.quantile(boot, 0.025)), boot_ci_hi=float(np.quantile(boot, 0.975)))


def metrics(frame):
    per_donor = []
    aucs = []
    for donor, group in frame.groupby("donor"):
        per_donor.append(dict(donor=donor, sample=group["sample"].iloc[0],
                              condition=group.condition.iloc[0],
                              spearman=float(stats.spearmanr(group.score_full_resid,
                                                             group.prediction).statistic)))
        threshold = np.quantile(group.score_full_resid, 0.75)
        if (group.score_full_resid > threshold).sum() > 3:
            aucs.append(roc_auc_score(group.score_full_resid > threshold, group.prediction))
    per = pd.DataFrame(per_donor)
    means = frame.groupby(["donor", "sample", "condition"], as_index=False).agg(
        observed_mean=("score_full_resid", "mean"), predicted_mean=("prediction", "mean"))
    return dict(n_samples=len(per), n_donors=len(per),
                spearman_pooled=float(stats.spearmanr(frame.score_full_resid, frame.prediction).statistic),
                spearman_per_sample_median=float(per.spearman.median()),
                spearman_per_donor_median=float(per.spearman.median()),
                auc_topquartile_median=float(np.median(aucs)),
                between_sample=float(stats.spearmanr(means.observed_mean, means.predicted_mean).statistic)), per, means


def make_figure(per_tables, summary, paired, means_tables):
    FC.journal_style(base=6.4)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.0]))
    colours = {"zero_shot_kpmp": FC.M_ZERO, "zero_shot_pooled": FC.M_POOL,
               "dan_fixed_d256_lam1": FC.M_FIX, "within_LODO": FC.M_CEIL}
    donors = sorted(per_tables["dan_fixed_d256_lam1"].donor)
    ax = axes[0]
    FC.bar_line(ax)
    ax.axhline(0, color="0.8", lw=0.5)
    for model in MODELS:
        per = per_tables[model].set_index("donor").loc[donors]
        ax.plot(range(len(donors)), per.spearman, "o-", ms=3.5, lw=0.8,
                color=colours[model], label=LABELS[model])
    ax.set_xticks(range(len(donors)))
    ax.set_xticklabels(donors)
    ax.set_ylabel("within-section Spearman")
    ax.legend(frameon=True, fontsize=5.2, loc="best", borderpad=0.1, labelspacing=0.25,
              edgecolor="none", facecolor="white")
    FC.panel(ax, "a", x=-0.20, y=1.05)

    ax = axes[1]
    deltas = paired.set_index("donor").loc[donors, "delta"]
    ax.bar(range(len(donors)), deltas, color=[FC.M_FIX if x > 0 else FC.M_POOL for x in deltas], width=0.65)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xticks(range(len(donors)))
    ax.set_xticklabels(donors)
    ax.set_ylabel("fixed DAN − pooled ridge")
    headline = paired[paired.donor.isna()].iloc[0]
    ax.set_title(f"median Δ={headline.median_delta:.3f}; sign p={headline.exact_one_sided_sign_p:.4f}",
                 loc="right", fontsize=5.2, color="0.35")
    FC.panel(ax, "b", x=-0.22, y=1.05)

    ax = axes[2]
    for model in ["zero_shot_pooled", "dan_fixed_d256_lam1", "within_LODO"]:
        means = means_tables[model]
        for condition, marker in [("active_CLE", "o"), ("no_rash", "s")]:
            current = means[means.condition == condition]
            ax.scatter(current.observed_mean, current.predicted_mean, s=22, marker=marker,
                       color=colours[model], alpha=0.8, edgecolor="white", linewidth=0.3,
                       label=f"{LABELS[model]} · {condition}" if model == "zero_shot_pooled" else None)
    ax.set_xlabel("observed section mean")
    ax.set_ylabel("predicted section mean")
    ax.set_title("circles=active CLE; squares=no rash", loc="right", fontsize=5.0, color="0.35")
    FC.panel(ax, "c", x=-0.22, y=1.05)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.17, top=0.89, wspace=0.42)
    FC.save(fig, "109e_gse333529_external_validation", tight=False)


def main():
    freeze = json.loads((OUT_T / "109d_gse333529_prediction_freeze.json").read_text())
    prediction_path = OUT_T / freeze["prediction_file"]
    assert hashlib.sha256(prediction_path.read_bytes()).hexdigest() == freeze["sha256"]
    predictions = pd.read_csv(prediction_path)
    assert "score_full_resid" not in predictions
    index = pd.read_csv(OUT_T / "109b_gse333529_tile_index.csv")
    labels = index[["accession", "sample", "donor", "barcode", "condition", "score_full_resid"]]
    predictions = predictions.merge(labels, on=["accession", "sample", "donor", "barcode"],
                                    how="left", validate="many_to_one")
    assert not predictions.score_full_resid.isna().any()
    y = index.score_full_resid.to_numpy(float)
    donors = index.donor.to_numpy()
    E = np.load(Path(NPJ_OBJ) / "GSE333529" / "feats" / "phikon_raw.npy").astype(np.float32)
    reference = np.empty(len(index))
    for donor in np.unique(donors):
        train, test = donors != donor, donors == donor
        scaler = StandardScaler().fit(E[train])
        model = RidgeCV(alphas=ALPHAS).fit(scaler.transform(E[train]), y[train])
        reference[test] = model.predict(scaler.transform(E[test]))
    within = index[["accession", "sample", "donor", "barcode", "tile_row", "condition", "score_full_resid"]].copy()
    within.insert(0, "model", "within_LODO")
    within["prediction"] = reference
    predictions = pd.concat([predictions, within[predictions.columns]], ignore_index=True)
    summaries, per_tables, means_tables = [], {}, {}
    for model in MODELS:
        met, per, means = metrics(predictions[predictions.model == model])
        met.update(model=model, model_label=LABELS[model], endpoint_status="frozen_external_exploratory_small_n")
        summaries.append(met)
        per_tables[model] = per
        means_tables[model] = means
    fixed = per_tables["dan_fixed_d256_lam1"].set_index("donor").spearman
    ridge = per_tables["zero_shot_pooled"].set_index("donor").spearman
    delta = (fixed - ridge).dropna()
    stats_row = paired_stats(delta.to_numpy())
    paired_rows = [dict(comparison="dan_fixed_d256_lam1 vs zero_shot_pooled", donor=None, delta=np.nan,
                        **stats_row)]
    for donor, value in delta.items():
        paired_rows.append(dict(comparison="dan_fixed_d256_lam1 vs zero_shot_pooled", donor=donor,
                                delta=float(value)))
    paired = pd.DataFrame(paired_rows)
    summary = pd.DataFrame(summaries)
    predictions.to_csv(OUT_T / "109e_gse333529_predictions.csv", index=False)
    summary.to_csv(OUT_T / "109e_gse333529_validation_summary.csv", index=False)
    paired.to_csv(OUT_T / "109e_gse333529_donor_paired.csv", index=False)
    make_figure(per_tables, summary, paired, means_tables)
    print(summary.round(5).to_string(index=False))
    print(paired[paired.donor.isna()].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
