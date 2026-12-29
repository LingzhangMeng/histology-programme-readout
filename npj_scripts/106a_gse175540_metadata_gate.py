#!/usr/bin/env python3
"""
106a_gse175540_metadata_gate.py — metadata-only eligibility ledger; never runs model outcomes.

Verifies the GEO biological stratum and preserves unresolved sample-to-donor ambiguity. Title codes
are parsed as labels only and are never interpreted as donor IDs. Outputs 106a_gse175540_metadata_gate.csv
and 106a_gse175540_gate_summary.json. Env: /home/meng/envs/sidish_env/bin/python; no parallelism.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, NPJ_TABLES
from geo_meta import read_series_matrix

MATRIX = Path(NPJ_OBJ) / "GSE175540" / "GSE175540_series_matrix.txt.gz"
OUT_T = Path(NPJ_TABLES)


def main():
    series, annotation = read_series_matrix(MATRIX)
    assert series["geo_accession"] == "GSE175540" and series["pubmed_id"] == "35231421"
    assert len(annotation) == 24
    assert set(annotation.tissue) == {"ccRCC tumor"}
    rows = []
    for gsm, row in annotation.iterrows():
        title = row.title
        match = re.search(r"(ffpe|frozen)_([a-z])_(\d+)", title)
        assert match, title
        assay, group, number = match.groups()
        code = f"{group}_{int(number)}"
        rows.append(dict(gsm=gsm, title=title, assay=assay, title_code=code,
                         disease_state=row.disease_state, tissue=row.tissue,
                         biological_stratum="ccRCC_tumour",
                         primary_non_tumour_validation_eligible=False,
                         donor_id_verified=False, donor_id=None,
                         modelling_gate_pass=False,
                         gate_reason="donor_map_unverified; tumour_only_secondary_domain_stratum"))
    out = pd.DataFrame(rows)
    out["title_code_repeated"] = out.title_code.duplicated(keep=False)
    assert out.gsm.nunique() == 24 and out.title_code.nunique() == 23
    assert out.loc[out.title_code_repeated, "title_code"].unique().tolist() == ["c_2"]
    out.to_csv(OUT_T / "106a_gse175540_metadata_gate.csv", index=False)
    digest = hashlib.sha256(MATRIX.read_bytes()).hexdigest()
    summary = dict(
        accession="GSE175540", pmid="35231421", doi="10.1016/j.immuni.2022.02.001",
        n_sections=24, n_unique_title_codes=23, repeated_title_codes=["c_2"],
        biological_stratum="ccRCC_tumour_only", verified_donor_count=None,
        donor_map_verified=False, primary_non_tumour_validation_eligible=False,
        secondary_tumour_domain_extension_eligible=False,
        modelling_gate="CLOSED_pending_donor_map_and_biological_stratum_verification",
        series_matrix=str(MATRIX), series_matrix_sha256=digest,
        sources=["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175540",
                 "https://pubmed.ncbi.nlm.nih.gov/35231421/",
                 "https://doi.org/10.1016/j.immuni.2022.02.001"],
    )
    (OUT_T / "106a_gse175540_gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(out[["gsm", "title", "title_code", "title_code_repeated", "tissue", "gate_reason"]].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
