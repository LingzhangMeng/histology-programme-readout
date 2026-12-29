#!/usr/bin/env python3
"""
117a_gse307817_publication_donors.py — subject-map correction using publication Table S1.

Twelve distinct FFPE subjects on five physical slides replace the conservative GEO-only donor map for a new
subject-level analysis. Frozen 77d outcomes are joined without refitting; previous five-block inference is a
positive control and cluster sensitivity. Clinical tests are omitted when protocol coverage gates fail.
Env: spatial Python (openpyxl); CPU only; 12 subjects, no parallel workers needed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy import stats

from config import NPJ_DOCS, NPJ_OBJ, NPJ_TABLES, SEED

OUT_T = Path(NPJ_TABLES)
WORKBOOK = Path(NPJ_OBJ) / "clinical_publication_audit_20261228" / "GSE307817_supplement" / "mmc1.xlsx"
PROTOCOL = Path(NPJ_DOCS) / "GSE307817_PUBLICATION_DONOR_PROTOCOL_2026-12-28.md"
PERSAMPLE = OUT_T / "77d_gse307817_validation_persample.csv"
PREVIOUS_BLOCK = OUT_T / "84a_donor_level_paired_gse307817.csv"
N_BOOT = 10_000
ALIASES = {
    "IU-21-015F": "21-015",
    "IU-21-019F": "21-019",
    "IU-21-016F": "21-016",
    "IU-21-020F": "21-020",
}
EXPECTED = {"IU92", "IU94", "IU98", "IU103", "21-015", "21-016", "21-019", "21-020",
            "F44", "3723", "3775", "3781"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subject_string(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def read_subjects() -> pd.DataFrame:
    sheet = load_workbook(WORKBOOK, read_only=True, data_only=True)["Table S1- Samples"]
    rows = list(sheet.iter_rows(values_only=True))
    frame = pd.DataFrame(rows[1:-1], columns=rows[0])
    frame["Subject"] = frame.Subject.map(subject_string)
    frame = frame.set_index("Subject", drop=False)
    assert frame.index.is_unique
    return frame


def main():
    assert PROTOCOL.exists()
    subjects = read_subjects()
    per = pd.read_csv(PERSAMPLE)
    required = {"zero_shot_kpmp", "zero_shot_pooled", "dan_d256"}
    assert required.issubset(set(per.model))
    base = per[per.model == "dan_d256"][["sample"]].copy()
    assert len(base) == 12 and base["sample"].nunique() == 12
    parts = base["sample"].str.split("_")
    base["block"] = parts.str[1]
    base["capture_area"] = parts.str[2]
    base["title_subject_key"] = parts.str[3]
    base["donor"] = base.title_subject_key.map(lambda value: ALIASES.get(value, value))
    assert set(base.donor) == EXPECTED and base.donor.nunique() == 12
    assert base.block.nunique() == 5
    clinical_columns = {
        "Condition": "condition",
        "Age": "age_bin",
        "Sex": "sex",
        "Tissue Source": "tissue_source",
        "Tissue Type": "tissue_type",
        "Clinical Diagnosis": "clinical_diagnosis",
        "Pathological diagnosis": "pathological_diagnosis",
        "Pathology": "pathology",
        "Serum Creatinine at biopsy (mg /dl)": "serum_creatinine_mg_dl",
        "eGFR at biopsy (ml / min / 1.73 m2)": "egfr_ml_min_1_73m2",
        "UPCR at biopsy (mg / g)": "upcr_mg_g",
        "FFPE samples": "ffpe_samples",
    }
    selected = subjects.loc[base.donor, list(clinical_columns)].rename(columns=clinical_columns)
    selected.index.name = "donor"
    annotation = base.merge(selected, left_on="donor", right_index=True, how="left", validate="one_to_one")
    assert annotation.ffpe_samples.eq(1).all()
    annotation["identity_evidence"] = "GEO title + publication Table S1 Samples; one FFPE sample per subject"
    annotation.to_csv(OUT_T / "117a_gse307817_subject_annotation.csv", index=False)

    pivot = per.pivot(index="sample", columns="model", values="spearman")
    paired = annotation.merge(pivot, left_on="sample", right_index=True, how="left", validate="one_to_one")
    paired["delta_dan_minus_pooled"] = paired.dan_d256 - paired.zero_shot_pooled
    paired["delta_dan_minus_kpmp"] = paired.dan_d256 - paired.zero_shot_kpmp
    keep = ["sample", "block", "capture_area", "donor", "condition", "dan_d256", "zero_shot_pooled",
            "zero_shot_kpmp", "delta_dan_minus_pooled", "delta_dan_minus_kpmp"]
    paired[keep].to_csv(OUT_T / "117a_gse307817_subject_paired.csv", index=False)
    delta = paired.delta_dan_minus_pooled.to_numpy(float)
    n_positive = int((delta > 0).sum())
    sign_p = float(stats.binomtest(n_positive, len(delta), 0.5, alternative="greater").pvalue)
    rng = np.random.default_rng(SEED)
    donor_boot = np.median(rng.choice(delta, size=(N_BOOT, len(delta)), replace=True), axis=1)

    blocks = (paired.groupby("block", as_index=False)
              .agg(n_subjects=("donor", "size"), dan_d256=("dan_d256", "mean"),
                   zero_shot_pooled=("zero_shot_pooled", "mean"),
                   delta=("delta_dan_minus_pooled", "mean")))
    previous = pd.read_csv(PREVIOUS_BLOCK).set_index("donor")
    current = blocks.set_index("block")
    assert set(current.index) == set(previous.index)
    for column_old, column_new in [("dan_d256", "dan_d256"),
                                   ("zero_shot_pooled", "zero_shot_pooled"),
                                   ("delta_pooled", "delta")]:
        np.testing.assert_allclose(current[column_new], previous.loc[current.index, column_old], atol=0.000051)
    block_delta = current.delta.to_numpy(float)
    block_sign_p = float(stats.binomtest(int((block_delta > 0).sum()), len(block_delta), 0.5,
                                         alternative="greater").pvalue)
    block_values = [group.delta_dan_minus_pooled.to_numpy(float) for _, group in paired.groupby("block")]
    rng_block = np.random.default_rng(SEED + 1)
    block_boot = np.empty(N_BOOT)
    for index in range(N_BOOT):
        pick = rng_block.integers(0, len(block_values), len(block_values))
        block_boot[index] = np.median(np.concatenate([block_values[value] for value in pick]))
    blocks["block_sign_p"] = block_sign_p
    blocks.to_csv(OUT_T / "117a_gse307817_block_sensitivity.csv", index=False)

    coverage_rows = []
    for field in ["egfr_ml_min_1_73m2", "upcr_mg_g", "serum_creatinine_mg_dl", "pathology"]:
        numeric = pd.to_numeric(annotation[field], errors="coerce") if field != "pathology" else None
        available = numeric.notna() if numeric is not None else annotation[field].notna()
        for condition in ["All", "DKD", "Ref"]:
            subset = available if condition == "All" else available & annotation.condition.eq(condition)
            coverage_rows.append({"field": field, "condition": condition, "n_available": int(subset.sum()),
                                  "donors": ";".join(annotation.loc[subset, "donor"])})
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(OUT_T / "117a_gse307817_clinical_coverage.csv", index=False)
    n_egfr = int(coverage[(coverage.field == "egfr_ml_min_1_73m2") &
                          (coverage.condition == "All")].n_available.iloc[0])
    n_upcr = int(coverage[(coverage.field == "upcr_mg_g") &
                          (coverage.condition == "All")].n_available.iloc[0])
    confounded = (annotation.groupby("condition").tissue_type.nunique() == 1).all() and \
                 annotation.groupby("tissue_type").condition.nunique().eq(1).all()
    assert n_egfr < 5 and n_upcr < 5 and confounded

    summary = {
        "completed_at": datetime.now().astimezone().isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "workbook_sha256": sha256(WORKBOOK),
        "persample_sha256": sha256(PERSAMPLE),
        "previous_block_sha256": sha256(PREVIOUS_BLOCK),
        "n_subjects": len(paired),
        "n_physical_slide_blocks": len(blocks),
        "fixed_dan_median_spearman": float(paired.dan_d256.median()),
        "pooled_ridge_median_spearman": float(paired.zero_shot_pooled.median()),
        "subject_median_delta": float(np.median(delta)),
        "subject_n_positive": n_positive,
        "subject_exact_one_sided_sign_p": sign_p,
        "subject_boot_ci_lo": float(np.quantile(donor_boot, 0.025)),
        "subject_boot_ci_hi": float(np.quantile(donor_boot, 0.975)),
        "block_median_delta": float(np.median(block_delta)),
        "block_n_positive": int((block_delta > 0).sum()),
        "block_exact_one_sided_sign_p": block_sign_p,
        "block_cluster_boot_ci_lo": float(np.quantile(block_boot, 0.025)),
        "block_cluster_boot_ci_hi": float(np.quantile(block_boot, 0.975)),
        "previous_block_values_reproduced": True,
        "n_egfr": n_egfr,
        "n_upcr": n_upcr,
        "diagnosis_tissue_type_fully_confounded": bool(confounded),
        "clinical_association_performed": False,
        "clinical_test_omission": "eGFR n=3 and UPCR n=1; diagnosis and tissue type fully confounded",
        "model_fitting": False,
        "new_prospective_cohort_increment": 0,
        "n_boot": N_BOOT,
        "seed": SEED,
    }
    (OUT_T / "117a_gse307817_inference_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(paired[keep].round(6).to_string(index=False))
    print(blocks.round(6).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
