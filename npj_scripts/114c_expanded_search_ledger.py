#!/usr/bin/env python3
"""
114c_expanded_search_ledger.py — accession-specific closure of the 2026-12-28 expanded search.

Combines manually verified technical/biological decisions from GEO, CELLxGENE and Zenodo metadata reviews.
No expression outcome or model performance is used. The lupus candidate remains pending its H5AD gate until
this ledger is explicitly updated before any unblinding. Env: sidish Python; metadata rows only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import OUT_T

OUT_T = Path(OUT_T)
GEO = {
    "GSE354742": ("EXCLUDED", "GeoMx DCC areas of interest; tumour-only RCC, not Visium H&E primary validation."),
    "GSE294519": ("EXCLUDED", "Digital spatial profiling of proximal tubules; normalized matrix only, no H&E/positions/scale."),
    "GSE281542": ("EXCLUDED", "CITE-seq RDS plus targeted NanoString GeoMx RNA/protein; no whole-transcriptome Visium H&E cohort."),
    "GSE255265": ("EXCLUDED", "GeoMx DCC glomerular/tubular ROIs, not Visium spot/H&E data."),
    "GSE235841": ("EXCLUDED", "GeoMx DCC anatomical ROIs, not Visium spot/H&E data."),
    "GSE190088": ("EXCLUDED", "NanoString Digital Spatial Profiling WTA DCC ROIs, not Visium H&E data."),
    "GSE192995": ("EXCLUDED", "GeoMx protein-target data, not whole-transcriptome Visium H&E data."),
    "GSE192994": ("EXCLUDED", "GeoMx RNA ROI normalized matrix only; no Visium H&E/coordinates/scale."),
    "GSE192996": ("EXCLUDED", "SuperSeries of GSE192994/GSE192995 GeoMx substudies; no new Visium cohort."),
}
EXTERNAL = [
    ("GEO_followup", "GSE253633", "ANCA-GN single-cell immune profiling", "EXCLUDED", "0",
     "CD3+ blood/kidney single-cell GEX/ADT/HTO matrices; no spatial H&E files."),
    ("CELLxGENE", "f7cecffa-00b4-4560-a29a-8ad626b8ee08", "Mapping single-cell transcriptomes in kidney cancer",
     "EXCLUDED_TUMOUR_SECONDARY", "0", "18 human kidney Visium datasets, all nonpapillary RCC; not primary non-tumour validation."),
    ("Zenodo", "15868389", "VCAM1+ proximal tubule cells in lupus nephritis", "BLOCKED_MISSING_H&E_SCALEFACTORS_MOLECULAR_COMPLETE", "6",
     "Six donors/11 units and 6,410 raw-count spots verified; 757-gene scoring/reliability complete, but public H5AD lacks H&E and physical scale; no model outcome."),
    ("Zenodo", "18225353", "ICI-associated acute interstitial nephritis", "EXCLUDED", "8",
     "Xenium Prime 5K targeted assay, incompatible with frozen whole-transcriptome Visium protocol."),
    ("Zenodo", "12737086", "Kidney regeneration and disease", "EXCLUDED_MOUSE", "0",
     "Mouse ischaemia-reperfusion single-cell spatial data; not a new human cohort."),
    ("Zenodo", "17650322", "Polycystic kidney disease Visium", "EXCLUDED_MOUSE", "0",
     "Publication verifies one wild-type and three Pkd1-deficient mouse kidneys; not human validation."),
    ("Zenodo", "14570188", "visium data", "BLOCKED_METADATA", "0",
     "Twelve RDS files without sample, species, donor, H&E or geometry metadata; no outcome authorised."),
    ("Zenodo", "15044424", "Kidney - 10x Visium data", "BLOCKED_ACCESS", "0",
     "Restricted record with no public files; requires owner-approved access and metadata."),
    ("Zenodo", "24837852", "Cellular and Molecular Determinants of Human Kidney Disease", "BLOCKED_EMBARGO", "0",
     "Embargoed record with no public files; cannot enter analysis."),
    ("Zenodo", "14620362", "Kidney and lung cancer with tertiary lymphoid structures", "EXCLUDED_TUMOUR_SECONDARY", "3",
     "Kidney tumour sections only; possible secondary domain extension, not primary non-tumour validation."),
    ("Zenodo", "14008377", "Regulatory T-cell kidney transplant spatial dataset", "EXCLUDED", "0",
     "NanoString GeoMx targeted spatial outputs, not Visium whole-transcriptome spot/H&E data."),
]


def main():
    inventory = pd.read_csv(OUT_T / "114a_new_candidate_inventory.csv")
    assert set(inventory.accession) == set(GEO)
    rows = []
    for item in inventory.itertuples():
        status, reason = GEO[item.accession]
        rows.append(dict(source="GEO", identifier=item.accession, title=item.title, status=status,
                         verified_new_donors="0", reason=reason, outcomes_inspected=False))
    for source, identifier, title, status, donors, reason in EXTERNAL:
        rows.append(dict(source=source, identifier=identifier, title=title, status=status,
                         verified_new_donors=donors, reason=reason, outcomes_inspected=False))
    ledger = pd.DataFrame(rows)
    ledger.to_csv(OUT_T / "114c_expanded_search_ledger.csv", index=False)
    summary = {
        "search_date": "2026-12-28",
        "n_ledger_rows": len(ledger),
        "n_active_candidates": int(ledger.status.str.startswith("ACTIVE_").sum()),
        "active_candidate": None,
        "active_candidate_verified_new_donors": 0,
        "blocked_molecular_only_candidate": "Zenodo_15868389",
        "blocked_molecular_only_donors": 6,
        "search_status": "CLOSED_NO_ACTIVE_ELIGIBLE_CANDIDATE; ZENODO15868389_BLOCKED_MISSING_H&E_SCALEFACTORS",
        "outcomes_inspected": False,
    }
    (OUT_T / "114c_expanded_search_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(ledger.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
