#!/usr/bin/env python3
"""
119b_close_alternative_spatial_search.py — close the 119a metadata-only cohort search.

Records tissue/assay exclusions for new 119a records and freshly verifies the one-spatial-sample
GSE334924/GSE334980 follow-up using GEO file lists and series matrices. No expression matrix, H&E
image or model outcome is read. Env: /home/meng/envs/sidish_env/bin/python; sequential NCBI requests.
Parallelism: not needed; sequential requests respect the public NCBI rate limit.
"""
from __future__ import annotations

import gzip
import importlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, OUT_T

m107a = importlib.import_module("107a_prospective_cohort_search")
OUT_T = Path(OUT_T)
OUT = Path(NPJ_OBJ) / "alternative_spatial_search_20261228"
m107a.OUT = OUT
FOLLOWUPS = ["GSE334924", "GSE334980"]
NEW_EXCLUSIONS = {
    "GSE341398": "Two placenta Visium samples; no human kidney tissue.",
    "GSE326968": "Human lung allograft GeoMx DCC ROIs; no kidney Visium cohort.",
    "GSE316390": "Human coronary-artery/cardiac-allograft Visium samples; no kidney tissue.",
    "GSE296626": "Human pancreas and pancreatic draining lymph-node Visium samples; no kidney tissue.",
    "GSE295206": "Human dorsal-root-ganglion Visium samples; no kidney tissue.",
    "GSE264331": "Human pancreas Visium samples; no kidney tissue.",
    "GSE197317": "Developing human pancreas spatial transcriptomics; no kidney tissue.",
    "GSE192874": "Glioblastoma/cell-line study; no human kidney spatial cohort.",
    "GSE249311": "Placental bulk/single-cell/spatial study; no human kidney spatial cohort.",
}


def relations(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        return [line.strip() for line in handle if line.startswith("!Series_relation")]


def main():
    search = pd.read_csv(OUT_T / "119a_alternative_spatial_search.csv")
    new = search[search.new_since_114a]
    assert set(new.accession) == set(NEW_EXCLUSIONS)
    rows = []
    for item in new.itertuples():
        rows.append({
            "source": "GEO_119a_new",
            "identifier": item.accession,
            "title": item.title,
            "status": "EXCLUDED_NON_KIDNEY",
            "verified_new_donors": 0,
            "reason": NEW_EXCLUSIONS[item.accession],
            "outcomes_inspected": False,
        })

    inventory = []
    sample_frames = []
    relation_map = {}
    for accession in FOLLOWUPS:
        source = search[search.accession == accession].iloc[0].to_dict()
        current, frames = m107a.retrieve_new(accession, source)
        current["metadata_source"] = "fresh_2026_12_28_119b"
        inventory.append(current)
        sample_frames.extend(frames)
        matrix_path = OUT / accession / current["matrix_files"].split(";")[0]
        relation_map[accession] = relations(matrix_path)
        print(f"{accession}: {current['matrix_status']}, {current['filelist_status']}, "
              f"{current['n_supplementary_rows']} supplementary rows", flush=True)
    samples = pd.concat(sample_frames, ignore_index=True, sort=False)
    samples.to_csv(OUT_T / "119b_followup_sample_metadata.csv", index=False)
    pd.DataFrame(inventory).to_csv(OUT_T / "119b_followup_inventory.csv", index=False)

    sub = samples[samples.accession == "GSE334924"]
    sub_spatial = sub[sub.title.str.contains("Spatial", case=False, na=False)]
    assert len(sub) == 2 and len(sub_spatial) == 1
    assert sub_spatial.iloc[0].gsm == "GSM9802211"
    assert sub.clinical_sample_id.nunique() == 1 and sub.iloc[0].clinical_sample_id == "CAMR-ZLD"
    parent = samples[samples.accession == "GSE334980"]
    parent_spatial = parent[parent.title.str.contains("Spatial", case=False, na=False)]
    assert len(parent_spatial) == 1 and parent_spatial.iloc[0].gsm == "GSM9802211"
    assert any("GSE334924" in value for value in relation_map["GSE334980"])

    rows.extend([
        {
            "source": "GEO_119a_followup",
            "identifier": "GSE334924",
            "title": search.loc[search.accession == "GSE334924", "title"].iloc[0],
            "status": "EXCLUDED_SINGLE_SPATIAL_SAMPLE",
            "verified_new_donors": 0,
            "reason": "Fresh series matrix verifies two total samples: one scRNA and one spatial sample "
                      "(GSM9802211) from a single CAMR kidney graft; no within-cohort donor reference "
                      "or donor-paired effect is estimable.",
            "outcomes_inspected": False,
        },
        {
            "source": "GEO_119a_followup",
            "identifier": "GSE334980",
            "title": search.loc[search.accession == "GSE334980", "title"].iloc[0],
            "status": "EXCLUDED_SUPERSERIES_NO_ADDITIONAL_SPATIAL_SAMPLE",
            "verified_new_donors": 0,
            "reason": "Official relation identifies GSE334924 as a subseries; its 62-sample matrix contains "
                      "only the same GSM9802211 spatial sample and adds no independent spatial donor.",
            "outcomes_inspected": False,
        },
    ])
    ledger = pd.DataFrame(rows)
    ledger.to_csv(OUT_T / "119b_gate_ledger.csv", index=False)
    summary = {
        "search_date": "2026-12-28",
        "closed_at": datetime.now().astimezone().isoformat(),
        "n_119a_union_hits": len(search),
        "n_new_since_114a": len(new),
        "n_followup_series": len(FOLLOWUPS),
        "n_ledger_rows": len(ledger),
        "n_active_candidates": 0,
        "active_candidate": None,
        "completed_prospective_cohorts": 2,
        "remaining_prospective_cohorts": 3,
        "gse334924_spatial_samples": sub_spatial.iloc[0].gsm,
        "gse334924_clinical_sample_id": sub.iloc[0].clinical_sample_id,
        "gse334980_spatial_samples": parent_spatial.iloc[0].gsm,
        "series_relations": relation_map,
        "outcomes_inspected": False,
        "search_status": "CLOSED_NO_ACTIVE_ELIGIBLE_CANDIDATE",
    }
    (OUT_T / "119b_gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(ledger[["identifier", "status", "reason"]].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
