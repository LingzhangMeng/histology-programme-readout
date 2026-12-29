#!/usr/bin/env python3
"""
115b_zenodo_lupus_annotation.py — publication-backed sample annotation and donor gate.

Reads Supplementary Table S1 without predictions or programme outcomes. Selects six new 10x Visium donors;
keeps external prior Visium Ctrl8 outside pending overlap verification. Env: spatial Python; 25 metadata
rows; parallelism not needed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, OUT_T

WORKBOOK = Path(NPJ_OBJ) / "Zenodo15868389" / "publication_supplement" / "mmc1.xlsx"
SELECTED = ["LN2", "LN3", "LN7", "LN8", "Ctrl1", "Ctrl2"]
EXTERNAL_PRIOR = ["Ctrl8"]
OUT_T = Path(OUT_T)


def main():
    raw = pd.read_excel(WORKBOOK, header=2)
    assert raw.shape == (23, 18), raw.shape
    raw.columns = [" ".join(str(x).split()) for x in raw.columns]
    expected = ["Sample name", "Sex", "Age", "Group", "Tissue type", "SLEDAI score", "WHO classification",
                "Disease duration of SLE (months)", "Treatment", "Previous medication",
                "Kidney biopsy activity index", "Kidney biopsy chronicity index", "24hr Urinary protein (mg/g)",
                "Serum creatinine (µmol/L)", "Estimated GFR (ml/min/1.73m²)", "Source", "Assay_1", "Assay_2"]
    assert list(raw.columns) == expected, list(raw.columns)
    visium = raw["Assay_1"].eq("10X Visium") | raw["Assay_2"].eq("10X Visium")
    visium_ids = raw.loc[visium, "Sample name"].tolist()
    assert set(visium_ids) == set(SELECTED + EXTERNAL_PRIOR), visium_ids

    annotation = raw.copy()
    annotation.insert(0, "biological_sample_id", annotation["Sample name"])
    annotation.insert(1, "donor_id", annotation["Sample name"])
    annotation["visium_evidence"] = visium
    annotation["selected_new_donor"] = annotation["Sample name"].isin(SELECTED)
    annotation["gate_status"] = "excluded_not_visium"
    annotation.loc[annotation.selected_new_donor, "gate_status"] = "conditional_pending_h5ad_technical_audit"
    annotation.loc[annotation["Sample name"].isin(EXTERNAL_PRIOR), "gate_status"] = \
        "excluded_external_prior_visium_unresolved_development_overlap"
    annotation["identity_evidence"] = "Wang et al. DOI 10.1016/j.ard.2025.08.015; Supplementary Table S1"
    annotation["clinical_values_joined_to_predictions"] = False
    annotation.to_csv(OUT_T / "115b_zenodo15868389_sample_annotation.csv", index=False)
    gate = annotation[annotation.visium_evidence].copy()
    gate.to_csv(OUT_T / "115b_zenodo15868389_visium_donor_gate.csv", index=False)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "publication_doi": "10.1016/j.ard.2025.08.015",
        "pmid": "40973516",
        "zenodo_license": "CC-BY-4.0",
        "workbook": str(WORKBOOK),
        "workbook_sha256": hashlib.sha256(WORKBOOK.read_bytes()).hexdigest(),
        "n_publication_samples": len(annotation),
        "n_visium_donor_labels": len(gate),
        "selected_new_donors": SELECTED,
        "external_prior_visium_excluded": EXTERNAL_PRIOR,
        "selected_groups": gate.groupby("Group")["selected_new_donor"].sum().astype(int).to_dict(),
        "programme_scores_computed": False,
        "model_outcomes_inspected": False,
    }
    (OUT_T / "115b_zenodo15868389_annotation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(gate[["Sample name", "Group", "Source", "Assay_1", "Assay_2", "gate_status",
                "Kidney biopsy activity index", "24hr Urinary protein (mg/g)"]].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
