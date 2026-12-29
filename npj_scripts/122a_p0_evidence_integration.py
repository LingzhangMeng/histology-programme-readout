#!/usr/bin/env python3
"""
122a_p0_evidence_integration.py — derive verified cohort totals and prospective integration tables.

Combines frozen source tables without model fitting. Corrects GSE307817 biological subject counts using
117a, adds GSE333529/GSE226533, and preserves the 112e feasibility outcomes. Output tables support the
manuscript and figures; every input is checksummed. Env: /home/meng/envs/sidish_env/bin/python.
Parallelism: not needed; small sequential table joins only.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import OUT_T

OUT_T = Path(OUT_T)
INPUTS = [
    "56a_kpmp_spot_summary.csv", "57a_gse250138_sample_summary.csv",
    "61a_gse304669_sample_summary.csv", "77a_gse307817_sample_summary.csv",
    "83b_gse317226_sample_summary.csv", "88c_gse206306_sample_summary.csv",
    "88d_gse300895_sample_summary.csv", "98a_gse211785_sample_summary.csv",
    "109a_gse333529_sample_summary.csv", "112b_gse226533_sample_summary.csv",
    "84a_donor_level_inference.csv", "84a_new_cohort_donor_structure.csv",
    "117a_gse307817_inference_summary.json", "117a_gse307817_subject_annotation.csv",
    "109e_gse333529_validation_summary.csv", "109e_gse333529_donor_paired.csv",
    "110a_gse333529_reliability.csv", "112d_gse226533_validation_summary.csv",
    "112d_gse226533_donor_paired.csv", "112d_gse226533_reliability.csv",
    "112e_prospective_feasibility_cohorts.csv", "112e_prospective_feasibility_association.csv",
]


def rd(name: str):
    return pd.read_csv(OUT_T / name)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    human = [
        ("56a_kpmp_spot_summary.csv", "n_spots"),
        ("57a_gse250138_sample_summary.csv", "n_spots"),
        ("61a_gse304669_sample_summary.csv", "n_spots"),
        ("77a_gse307817_sample_summary.csv", "n_spots"),
        ("83b_gse317226_sample_summary.csv", "n_pseudospots"),
        ("88c_gse206306_sample_summary.csv", "n_spots"),
        ("88d_gse300895_sample_summary.csv", "n_pseudospots"),
        ("98a_gse211785_sample_summary.csv", "n_spots"),
        ("109a_gse333529_sample_summary.csv", "n_spots"),
        ("112b_gse226533_sample_summary.csv", "n_spots"),
    ]
    n_units = sum(len(rd(name)) for name, _ in human)
    n_spots = sum(int(rd(name)[column].sum()) for name, column in human)
    a84 = rd("84a_donor_level_inference.csv")
    nested = ["KPMP", "GSE250138", "GSE304669", "GSE317226", "GSE300895"]
    base_donors = int(a84.loc[a84.cohort.isin(nested), "n_donors"].sum())
    gse307817 = json.loads((OUT_T / "117a_gse307817_inference_summary.json").read_text())
    structure = rd("84a_new_cohort_donor_structure.csv").set_index("cohort")
    n_donors = (base_donors + gse307817["n_subjects"]
                + int(structure.loc["GSE206306", "n_donors"])
                + int(rd("98a_gse211785_sample_summary.csv").donor.nunique())
                + int(rd("109a_gse333529_sample_summary.csv").donor.nunique())
                + int(rd("112b_gse226533_sample_summary.csv").donor.nunique()))
    totals = {
        "derived_at": datetime.now().astimezone().isoformat(),
        "n_human_cohorts": len(human),
        "n_capture_units": n_units,
        "n_donors_or_subjects": n_donors,
        "n_spots_pseudospots": n_spots,
        "gse307817_subjects": gse307817["n_subjects"],
        "gse307817_physical_slide_blocks": gse307817["n_physical_slide_blocks"],
        "prospective_cohorts_complete": 2,
        "prospective_cohorts_required_for_confirmatory_feasibility": 5,
        "model_fitting": False,
        "donor_calculation": "Previous eight-cohort total replaces five GSE307817 blocks with 12 subjects, then adds four GSE333529 and two GSE226533 donors.",
    }
    assert (len(human), n_units, n_donors, n_spots) == (10, 99, 83, 143963)
    (OUT_T / "122a_cohort_totals.json").write_text(json.dumps(totals, indent=2) + "\n")

    feasibility = rd("112e_prospective_feasibility_cohorts.csv")
    row = feasibility.cohort == "GSE307817"
    assert row.sum() == 1
    feasibility.loc[row, "n_model_donors"] = gse307817["n_subjects"]
    feasibility.loc[row, "caveat"] = (
        "Twelve sections represent 12 publication-verified subjects on five physical slides; "
        "117a subject inference and five-slide dependence sensitivity are retained."
    )
    feasibility["gse307817_subject_map"] = "117a publication Table S1"
    feasibility.to_csv(OUT_T / "122a_feasibility_cohorts_subject_corrected.csv", index=False)

    rows = []
    for cohort, summary_name, paired_name, reliability_name, disease in [
        ("GSE333529", "109e_gse333529_validation_summary.csv", "109e_gse333529_donor_paired.csv",
         "110a_gse333529_reliability.csv", "LN"),
        ("GSE226533", "112d_gse226533_validation_summary.csv", "112d_gse226533_donor_paired.csv",
         "112d_gse226533_reliability.csv", "AKI"),
    ]:
        summary = rd(summary_name).set_index("model")
        paired = rd(paired_name)
        paired = paired[paired.donor.isna()].iloc[0]
        reliability = rd(reliability_name)
        current = feasibility[feasibility.cohort == cohort].iloc[0]
        sample_name = "109a_gse333529_sample_summary.csv" if cohort == "GSE333529" else "112b_gse226533_sample_summary.csv"
        samples = rd(sample_name)
        rows.append({
            "cohort": cohort,
            "disease": disease,
            "n_sections": len(samples),
            "n_donors": samples.donor.nunique(),
            "n_spots": int(samples.n_spots.sum()),
            "fixed_dan_median": summary.loc["dan_fixed_d256_lam1", "spearman_per_sample_median"],
            "pooled_ridge_median": summary.loc["zero_shot_pooled", "spearman_per_sample_median"],
            "within_reference_median": summary.loc["within_LODO", "spearman_per_sample_median"],
            "dan_minus_ridge_median": paired.median_delta,
            "n_positive": int(paired.n_positive),
            "exact_one_sided_sign_p": paired.exact_one_sided_sign_p,
            "bootstrap_ci_lo": paired.boot_ci_lo,
            "bootstrap_ci_hi": paired.boot_ci_hi,
            "split_half_r_median": reliability.split_half_r.median(),
            "feasibility_quadrant": current.feasibility_quadrant,
            "evidence_status": current.evidence_status,
        })
    prospective = pd.DataFrame(rows)
    prospective.to_csv(OUT_T / "122a_prospective_cohort_summary.csv", index=False)

    manifest = pd.DataFrame([
        {"input": name, "bytes": (OUT_T / name).stat().st_size, "sha256": digest(OUT_T / name)}
        for name in INPUTS
    ])
    manifest.to_csv(OUT_T / "122a_input_manifest.csv", index=False)
    print(json.dumps(totals, indent=2))
    print(prospective.to_string(index=False))


if __name__ == "__main__":
    main()
