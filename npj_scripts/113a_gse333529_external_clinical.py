#!/usr/bin/env python3
"""
113a_gse333529_external_clinical.py — frozen external clinical/pathology associations for P1–P4.

Reads the protocol before joining Supplementary Table 4 clinical values to the already frozen 109d
predictions. No model fitting or selection. UPCR/fixed-DAN is the single primary test; NIH activity and
prespecified comparators are secondary. Env: spatial Python; CPU only; parallelism not needed for n=4.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy import stats

import fig_common as FC
from config import NPJ_DOCS, NPJ_OBJ, NPJ_PLOTS, NPJ_TABLES

OUT_T = Path(NPJ_TABLES)
OUT_P = Path(NPJ_PLOTS)
PROTOCOL = Path(NPJ_DOCS) / "GSE333529_CLINICAL_ASSOCIATION_PROTOCOL_2026-12-28.md"
WORKBOOK = (Path(NPJ_OBJ) / "candidate_publications" / "GSE333529_supplement" /
            "GSE333529_nested" / "SupplementaryTables_JI_Final_updated_042826.xlsx")
FREEZE = OUT_T / "109d_gse333529_prediction_freeze.json"
PREDICTIONS = OUT_T / "109d_gse333529_frozen_predictions.csv"
TILE_INDEX = OUT_T / "109b_gse333529_tile_index.csv"
DONORS = ["P1", "P2", "P3", "P4"]
PREDICTORS = {
    "dan_fixed_d256_lam1": "fixed DAN",
    "zero_shot_pooled": "pooled ridge",
    "molecular": "molecular score",
}
ENDPOINTS = {"upcr": "UPCR (reported scale)", "nih_activity": "NIH activity index"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_clinical() -> pd.DataFrame:
    sheet = load_workbook(WORKBOOK, read_only=True, data_only=True)["Supp Table 4"]
    assert sheet["C4"].value == "Sample #"
    assert sheet["M4"].value == "NIH AI Index"
    assert sheet["S4"].value == "UPCR"
    rows = []
    for row in range(6, 10):
        donor = sheet.cell(row, 3).value
        assert donor in DONORS
        rows.append({
            "donor": donor,
            "nih_activity": float(sheet.cell(row, 13).value),
            "nih_chronicity": float(sheet.cell(row, 14).value),
            "upcr": float(sheet.cell(row, 19).value),
            "creatinine": float(sheet.cell(row, 20).value),
            "pmns_per_glomerulus": float(sheet.cell(row, 4).value),
            "age_at_biopsy": float(sheet.cell(row, 6).value),
            "sex": str(sheet.cell(row, 7).value),
            "ln_class_first": str(sheet.cell(row, 2).value),
            "ln_class_second": str(sheet.cell(row, 12).value),
        })
    clinical = pd.DataFrame(rows).sort_values("donor").reset_index(drop=True)
    assert clinical.donor.tolist() == DONORS
    assert clinical[["upcr", "nih_activity"]].notna().all().all()
    return clinical


def exact_permutation_spearman(x, y) -> tuple[float, float]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    observed = float(stats.spearmanr(x, y).statistic)
    null = np.array([stats.spearmanr(x, perm).statistic for perm in itertools.permutations(y)])
    p = float(np.mean(null >= observed - 1e-12))
    assert len(null) == 24
    return observed, p


def loo_range(x, y) -> tuple[float, float]:
    values = []
    for drop in range(len(x)):
        keep = np.arange(len(x)) != drop
        values.append(float(stats.spearmanr(np.asarray(x)[keep], np.asarray(y)[keep]).statistic))
    return min(values), max(values)


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    p = pvalues.to_numpy(float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(ranked, 1.0)
    return pd.Series(out, index=pvalues.index)


def make_figure(donor_table: pd.DataFrame, associations: pd.DataFrame):
    FC.journal_style(base=6.4)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    colours = {"dan_fixed_d256_lam1": FC.M_FIX, "zero_shot_pooled": FC.M_POOL,
               "molecular": FC.M_CEIL}
    for row, (endpoint, endpoint_label) in enumerate(ENDPOINTS.items()):
        for col, (predictor, predictor_label) in enumerate(PREDICTORS.items()):
            ax = axes[row, col]
            x = donor_table[predictor].to_numpy(float)
            y = donor_table[endpoint].to_numpy(float)
            ax.scatter(x, y, s=25, color=colours[predictor], edgecolor="white", linewidth=0.4, zorder=3)
            for donor, xv, yv in zip(donor_table.donor, x, y):
                ax.annotate(donor, (xv, yv), xytext=(3, 3), textcoords="offset points", fontsize=5.0)
            result = associations[(associations.endpoint == endpoint) &
                                  (associations.predictor == predictor)].iloc[0]
            ax.set_title(f"{predictor_label}\n$\\rho$={result.spearman:+.3f}; p={result.exact_one_sided_p:.4f}",
                         fontsize=5.8, loc="right", color="0.25")
            ax.set_ylabel(endpoint_label if col == 0 else "")
            if row == 1:
                ax.set_xlabel(f"donor mean {predictor_label}")
            ax.margins(x=0.22, y=0.22)
            FC.panel(ax, "abcdef"[row * 3 + col], x=-0.20, y=1.08)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.10, top=0.90, wspace=0.35, hspace=0.58)
    FC.save(fig, "113a_gse333529_external_clinical", tight=False)


def main():
    assert PROTOCOL.exists()
    freeze = json.loads(FREEZE.read_text())
    assert sha256(PREDICTIONS) == freeze["sha256"]
    predictions = pd.read_csv(PREDICTIONS)
    assert "score_full_resid" not in predictions
    assert set(predictions.model) == {"zero_shot_kpmp", "zero_shot_pooled", "dan_fixed_d256_lam1"}

    clinical = read_clinical()
    selected = predictions[predictions.model.isin(["dan_fixed_d256_lam1", "zero_shot_pooled"])]
    donor_means = (selected.groupby(["donor", "model"], as_index=False).prediction.mean()
                   .pivot(index="donor", columns="model", values="prediction").reset_index())
    labels = pd.read_csv(TILE_INDEX)
    molecular = labels.groupby("donor", as_index=False).score_full_resid.mean().rename(
        columns={"score_full_resid": "molecular"})
    donor_table = clinical.merge(donor_means, on="donor", how="left", validate="one_to_one")
    donor_table = donor_table.merge(molecular, on="donor", how="left", validate="one_to_one")
    assert len(donor_table) == 4 and donor_table[list(PREDICTORS)].notna().all().all()
    donor_table.to_csv(OUT_T / "113a_gse333529_clinical_donor_table.csv", index=False)

    rows = []
    for endpoint in ENDPOINTS:
        for predictor in PREDICTORS:
            rho, p = exact_permutation_spearman(donor_table[predictor], donor_table[endpoint])
            lo, hi = loo_range(donor_table[predictor], donor_table[endpoint])
            rows.append({
                "endpoint": endpoint,
                "predictor": predictor,
                "predictor_label": PREDICTORS[predictor],
                "test_role": "primary" if endpoint == "upcr" and predictor == "dan_fixed_d256_lam1"
                             else "secondary",
                "n_donors": 4,
                "spearman": rho,
                "exact_one_sided_p": p,
                "null": "no positive monotone association; all 24 donor-label permutations",
                "loo_spearman_min": lo,
                "loo_spearman_max": hi,
                "evidence_grade": "E1_external_descriptive",
            })
    associations = pd.DataFrame(rows)
    associations["bh_q_secondary"] = np.nan
    secondary = associations.test_role == "secondary"
    associations.loc[secondary, "bh_q_secondary"] = bh_adjust(
        associations.loc[secondary, "exact_one_sided_p"])
    associations["interpretation"] = "n=4 external exploratory association; no clinical-utility claim"
    associations.to_csv(OUT_T / "113a_gse333529_clinical_associations.csv", index=False)
    make_figure(donor_table, associations)

    manifest = {
        "completed_at": datetime.now().astimezone().isoformat(),
        "protocol": str(PROTOCOL.name),
        "protocol_sha256": sha256(PROTOCOL),
        "prediction_file": PREDICTIONS.name,
        "prediction_sha256": sha256(PREDICTIONS),
        "expected_prediction_sha256": freeze["sha256"],
        "tile_index_sha256": sha256(TILE_INDEX),
        "clinical_workbook_sha256": sha256(WORKBOOK),
        "clinical_workbook": str(WORKBOOK),
        "n_donors": 4,
        "n_association_rows": len(associations),
        "model_fitting": False,
        "upcr_unit": "not stated in extracted workbook header; reported numeric scale used",
        "ln_class_used": False,
        "ln_class_discrepancy": donor_table.loc[donor_table.ln_class_first != donor_table.ln_class_second,
            ["donor", "ln_class_first", "ln_class_second"]].to_dict("records"),
        "donor_table_sha256": sha256(OUT_T / "113a_gse333529_clinical_donor_table.csv"),
        "association_table_sha256": sha256(OUT_T / "113a_gse333529_clinical_associations.csv"),
        "figure_pdf_sha256": sha256(OUT_P / "113a_gse333529_external_clinical.pdf"),
        "figure_jpeg_sha256": sha256(OUT_P / "113a_gse333529_external_clinical.jpeg"),
    }
    (OUT_T / "113a_gse333529_clinical_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(donor_table[["donor", "upcr", "nih_activity", "dan_fixed_d256_lam1",
                       "zero_shot_pooled", "molecular"]].round(6).to_string(index=False))
    print(associations.round(6).to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
