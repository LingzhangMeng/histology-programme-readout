#!/usr/bin/env python3
"""
107b_close_eligibility_ledger.py — outcome-independent eligibility decisions for the 2026-12-27 search.

Combines all 146 Q1/Q2 hits with two candidate-driven follow-up records. Every row receives a decision;
small unresolved series remain pending rather than being falsely labelled ineligible. No outcomes read.
Outputs 107b_prospective_eligibility_ledger.csv and 107b_search_closure_summary.json.
Env: /home/meng/envs/sidish_env/bin/python; no parallelism.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import OUT_T

T = Path(OUT_T)
CURRENT_DEV = {"GSE183456", "GSE250138", "GSE304669"}
CURRENT_EXT = {"GSE307817", "GSE317226", "GSE206306", "GSE300895", "GSE211785"}
HISTORICAL = {"GSE322686", "GSE273978", "GSE308511", "GSE200115", "GSE233512", "GSE323994"}

GEOMX = {
    "GSE248787", "GSE252137", "GSE263909", "GSE277672", "GSE277674", "GSE281078",
    "GSE311745", "GSE328849", "GSE342778",
}
TARGETED = {"GSE284715", "GSE284742", "GSE294965", "GSE325587", "GSE336890", "GSE358183"}
DISSOCIATED = {
    "GSE183273", "GSE183276", "GSE183277", "GSE199711", "GSE210038", "GSE232222",
    "GSE248788", "GSE248789", "GSE285898", "GSE303481", "GSE317051", "GSE334923",
}
TUMOUR = {"GSE210042", "GSE210755", "GSE227898"}
SPECIAL = {
    "GSE175540": ("closed_metadata_gate", "24 ccRCC tumour sections; 23 title codes; donor map unresolved (106a)."),
    "GSE171406": ("pending_small_cohort_technical_review", "Four sections; known coordinate/count layout lacks deposited scale factors."),
    "GSE183274": ("excluded_not_independent", "Slide-seq2 KPMP atlas with six patient labels; not Visium/H&E and overlaps the development resource."),
    "GSE231630": ("excluded_already_analysed_super_series", "Papilla SuperSeries contains the already analysed GSE206306 Visium samples plus non-spatial data."),
    "GSE253849": ("excluded_biological_stratum", "Adrenal-gland scRNA-seq, not a kidney H&E/Visium validation cohort."),
    "GSE268686": ("excluded_biological_stratum", "Mouse-kidney injury/engineered-cell study; not a human donor cohort."),
    "GSE296821": ("pending_small_cohort_technical_review", "Only two Visium sections (DCD12/DCD13) among 24 samples; H&E listed, but raw geometry/count inventory requires the 3.1-GB archive. Not donor-rich."),
    "GSE300341": ("pending_small_cohort_technical_review", "Only four *_st records (CAD1/CAD2/Normal1/Normal2) among 14 samples; donor/H&E/geometry unresolved. Not donor-rich."),
    "GSE307588": ("excluded_biological_stratum", "Human iPSC kidney-organoid hypoxia experiment, not donor kidney biopsies."),
    "GSE308709": ("excluded_biological_stratum", "Candidate follow-up contains mouse kidney multiome RNA/ATAC samples, not human H&E/Visium sections."),
    "GSE315435": ("excluded_biological_stratum", "Fetal human/mouse developmental series with repeated slide parts and unresolved independent donors."),
    "GSE328870": ("excluded_third_party_reanalysis_no_spatial_files", "Third-party blood reanalysis; no GEO samples, series matrix, spatial counts, H&E, coordinates or scale files."),
    "GSE358982": ("watchlist_no_public_spatial_files", "siRNA bulk subset only; atlas summary describes >150 human spatial biopsies but no linked public H&E/Visium series was identified."),
}


def decision_for(accession: str, kidney_context: bool, n_samples: int):
    if accession in SPECIAL:
        return SPECIAL[accession]
    if accession in CURRENT_DEV:
        return "current_development_not_new", "Already used for model development; not a new external cohort."
    if accession in CURRENT_EXT:
        return "current_external_not_new", "Already evaluated in the current manuscript; not a new prospective cohort."
    if accession in HISTORICAL:
        return "historical_not_new", "Historical analysis already exists; not a new cohort."
    if not kidney_context:
        return "excluded_non_kidney_context", "GEO title lacks kidney/renal context after query retrieval."
    if n_samples < 3:
        return "not_donor_rich_fewer_than_3_samples", "Fewer than three series samples; cannot provide donor-rich validation."
    if accession in GEOMX:
        return "excluded_technology_geomx", "GeoMx ROI/DCC profiling is not whole-transcriptome Visium spot/H&E data."
    if accession in TARGETED:
        return "excluded_technology_targeted", "Targeted Xenium/CosMx or related imaging assay; probe/segmentation layout is incompatible with the frozen Visium protocol."
    if accession in DISSOCIATED:
        return "excluded_dissociated_only", "sc/snRNA, multiome, TCR/WES or SuperSeries record without a new paired H&E/Visium donor cohort."
    if accession in TUMOUR:
        return "excluded_tumour_primary", "Tumour-only RCC/angiomyolipoma record; not primary non-tumour validation and donor/H&E map unresolved."
    return "pending_small_cohort_technical_review", "Fewer than eight series samples or unresolved small-cohort metadata; retained as pending, not counted as donor-rich or primary-eligible."


def main():
    hits = pd.read_csv(T / "107a_geo_search_all.csv")
    inventory = pd.read_csv(T / "107a_cohort_file_inventory.csv")
    samples = pd.read_csv(T / "107a_sample_metadata.csv", low_memory=False)
    metadata_fields = {}
    for accession, group in samples.groupby("accession"):
        fields = [c for c in group.columns if c not in {"accession", "matrix_file", "gsm", "title"}
                  and group[c].notna().any()]
        metadata_fields[accession] = ";".join(fields)
    inv_columns = ["accession", "image_evidence", "count_matrix_evidence", "position_evidence",
                   "scalefactor_evidence", "visium_hd_evidence", "metadata_source"]
    hits = hits.merge(inventory[inv_columns], on="accession", how="left", validate="one_to_one")
    followup = []
    for accession, title, n_samples in [
            ("GSE308709", "Cellular and Spatial Drivers of Unresolved Injury Link to Functional Decline in the Human Kidney", 36),
            ("GSE231630", "A spatially anchored transcriptomic atlas of the human kidney papilla identifies significant immune injury in patients with stone disease", 12)]:
        followup.append(dict(accession=accession, title=title, n_samples=n_samples,
                             kidney_context=True, prior_use="candidate_followup",
                             query_membership="candidate_followup_unresolved_injury",
                             new_since_2026_12_24=True, metadata_source="fresh_candidate_followup_2026_12_27"))
    hits = pd.concat([hits, pd.DataFrame(followup)], ignore_index=True, sort=False)
    rows = []
    for row in hits.itertuples():
        accession = row.accession
        n_samples = int(row.n_samples) if pd.notna(row.n_samples) else pd.NA
        if accession in SPECIAL:
            decision, reason = SPECIAL[accession]
        elif pd.isna(row.n_samples):
            decision, reason = ("pending_sample_count_unavailable",
                                "GEO ESummary omits sample count; series-matrix review is required before eligibility classification.")
        else:
            decision, reason = decision_for(accession, bool(row.kidney_context), n_samples)
        primary_eligible = False
        donor_rich = False
        rows.append(dict(
            review_date="2026-12-27", accession=accession, title=row.title, n_samples=n_samples,
            query_membership=row.query_membership, prior_use=row.prior_use,
            metadata_source=row.metadata_source if pd.notna(row.metadata_source) else "esummary_only",
            image_evidence=row.image_evidence, count_matrix_evidence=row.count_matrix_evidence,
            position_evidence=row.position_evidence, scalefactor_evidence=row.scalefactor_evidence,
            sample_metadata_fields=metadata_fields.get(accession, ""),
            decision=decision, primary_eligible_confirmed=primary_eligible,
            donor_rich_primary_confirmed=donor_rich, exclusion_or_pending_reason=reason,
            outcomes_inspected=False,
        ))
    ledger = pd.DataFrame(rows).sort_values(["accession"]).reset_index(drop=True)
    assert len(ledger) == 148 and ledger.accession.nunique() == 148
    assert not ledger.outcomes_inspected.any()
    assert ledger.primary_eligible_confirmed.sum() == 0
    ledger.to_csv(T / "107b_prospective_eligibility_ledger.csv", index=False)
    counts = ledger.decision.value_counts().to_dict()
    summary = dict(
        search_date="2026-12-27", main_query_hits=146, candidate_followup_records=2,
        ledger_rows=len(ledger), metadata_inventory_series=len(inventory),
        new_primary_eligible_confirmed=0, new_donor_rich_primary_confirmed=0,
        required_primary_cohorts_for_confirmatory_test=5, confirmatory_validation_ready=False,
        donor_rich_search_closed=True,
        small_or_technical_pending=counts.get("pending_small_cohort_technical_review", 0),
        decision_counts=counts,
        interpretation="No new donor-rich primary cohort confirmed. Pending small cohorts and watchlist records do not count toward the five-cohort requirement.",
        outcomes_inspected=False,
    )
    (T / "107b_search_closure_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nPending/watchlist records:")
    print(ledger[ledger.decision.str.contains("pending|watchlist")][
        ["accession", "n_samples", "decision", "exclusion_or_pending_reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
