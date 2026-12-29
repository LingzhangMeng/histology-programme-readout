#!/usr/bin/env python3
"""
126a_podocyte_atlas_supplement_gate.py — metadata-only audit of the podocyte-atlas supplement.

Parses only Table S1 from the open-access Data S1 workbook. No expression scoring, prediction,
clinical association or model outcome is run. Raw source values and discrepancies are preserved.
Env: /home/meng/envs/sidish_env/bin/python; sequential stdlib XML parsing only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

from config import NPJ, OUT_T

NPJ = Path(NPJ)
OUT_T = Path(OUT_T)
SRC = NPJ / "npj_obj" / "candidate_publications"
WORKBOOK = SRC / "adw9707_data_s1.xlsx"
FULLTEXT = SRC / "PMC13398481_fulltext.xml"
EXISTING = OUT_T / "88d_gse300895_sample_summary.csv"
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def column(ref: str) -> str:
    return re.match(r"[A-Z]+", ref).group(0)


def table_s1() -> tuple[list[str], list[dict]]:
    from zipfile import ZipFile
    with ZipFile(WORKBOOK) as archive:
        shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in si.iter(M + "t")) for si in shared_root.findall(M + "si")]
        root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in root.iter(M + "row"):
        values = {}
        for cell in row.findall(M + "c"):
            ref, typ = cell.get("r"), cell.get("t")
            value_node = cell.find(M + "v")
            if typ == "inlineStr":
                value = "".join(t.text or "" for t in cell.iter(M + "t"))
            elif value_node is None:
                value = ""
            elif typ == "s":
                value = shared[int(value_node.text)]
            else:
                value = value_node.text or ""
            values[column(ref)] = value
        rows.append({"excel_row": int(row.get("r")), "values": values})
    header = rows[1]["values"]
    return [header.get(chr(65 + i), "") for i in range(17)], rows[2:]


def main():
    header, rows = table_s1()
    assert header[:3] == ["Group", "Names in sn-data", "Names in st-Data"]
    participants = []
    group = None
    for row in rows:
        v = row["values"]
        if v.get("A"):
            group = v["A"]
        participants.append({
            "source_row": row["excel_row"], "group": group.strip() if group else group,
            "sn_id": v.get("B", "").strip(), "st_id": v.get("C", "").strip(),
            "age": v.get("D", ""), "gender": v.get("E", ""),
            "baseline_scr_umol_l_raw": v.get("F", ""), "baseline_egfr": v.get("G", ""),
            "followup_scr_umol_l_raw": v.get("H", ""), "followup_egfr": v.get("I", ""),
            "followup_days": v.get("J", ""), "followup_years": v.get("K", ""),
            "egfr_decline": v.get("L", ""), "egfr_slope": v.get("M", ""),
            "tpu_g_24h_raw": v.get("N", ""), "au_g_24h_raw": v.get("O", ""),
            "sn_rna_seq": v.get("P", ""), "st_rna_seq": v.get("Q", ""),
        })
    assert len(participants) == 29
    n_sn = sum(p["sn_rna_seq"] == "YES" for p in participants)
    n_st = sum(p["st_rna_seq"] == "YES" for p in participants)
    n_both = sum(p["sn_rna_seq"] == "YES" and p["st_rna_seq"] == "YES" for p in participants)
    assert (n_sn, n_st, n_both) == (18, 15, 4)

    st_rows = [p for p in participants if p["st_rna_seq"] == "YES"]
    expected = {"Control": 1, "DN": 2, "FSGS": 3, "MCD": 3, "MN": 3, "OBN": 3}
    observed = {g: sum(p["group"] == g for p in st_rows) for g in expected}
    assert observed == expected
    fields = list(st_rows[0]) + [
        "gse300895_overlap", "raw_st_counts_in_supplement", "registered_hne_in_supplement",
        "eligibility_status", "ln_upcr_locked_cohort_eligible", "reason",
    ]
    for p in st_rows:
        p.update({
            "gse300895_overlap": "unknown",
            "raw_st_counts_in_supplement": "False",
            "registered_hne_in_supplement": "False",
            "eligibility_status": "BLOCKED_TECHNICAL_AND_G1",
            "ln_upcr_locked_cohort_eligible": "False",
            "reason": ("No donor-level raw ST/H&E in the article supplement; no explicit crosswalk to "
                       "GSE300895 Patient1-3; article/participant-total discrepancy unresolved."),
        })
    with (OUT_T / "126a_podocyte_atlas_st_annotation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(st_rows)

    anomalies = [
        {"severity": "CRITICAL_G1", "source": "Article versus Table S1", "cell_or_rows": "rows 3-31",
         "issue": "Article reports 24 PCP + 4 controls = 28 participants; Table S1 has 29 rows, with 18 snRNA + 15 ST - 4 both = 29 distinct participant keys.",
         "action": "Do not infer the missing overlap from age, sex, group, names or row order; request a participant crosswalk."},
        {"severity": "CRITICAL_G1", "source": "GEO versus Table S1", "cell_or_rows": "GSM9071194-GSM9071196",
         "issue": "Existing GSE300895 uses Patient1/Patient2/Patient3 and SSNS/FSGS/FR-SDNS; the article full text does not mention GSE300895 and Table S1 uses different ST keys.",
         "action": "Keep overlap unknown and prospective increment at zero until an explicit donor crosswalk is supplied."},
        {"severity": "TECHNICAL", "source": "Article data availability and supplement", "cell_or_rows": "15 ST rows",
         "issue": "The supplement supplies clinical metadata, not donor-level ST counts, coordinates, registered H&E or physical scale factors.",
         "action": "Obtain the 15 raw Visium HD/H&E datasets and verify donor identity before any molecular or image analysis."},
        {"severity": "CLINICAL_DESIGN", "source": "Table S1", "cell_or_rows": "15 ST rows",
         "issue": "The ST strata are Control/DN/FSGS/MCD/MN/OBN, not the locked independent LN/UPCR cohort.",
         "action": "Do not substitute eGFR slope or another disease for the locked LN/UPCR question."},
    ]
    for p in participants:
        value = p["au_g_24h_raw"]
        if value not in {"", "/"} and re.fullmatch(r"\d+(?:\.\d+)?", value) is None:
            anomalies.append({"severity": "SOURCE_VALUE", "source": "Table S1",
                              "cell_or_rows": f"O{p['source_row']}",
                              "issue": f"Malformed AU(g/24h) source value: {value}",
                              "action": "Retain verbatim; request correction and do not guess a numeric value."})
    with (OUT_T / "126a_podocyte_atlas_anomalies.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["severity", "source", "cell_or_rows", "issue", "action"])
        writer.writeheader()
        writer.writerows(anomalies)

    fulltext = " ".join(ET.parse(FULLTEXT).getroot().itertext())
    assert "24 patients" in fulltext and "GSE300895" not in fulltext
    with EXISTING.open(encoding="utf-8") as handle:
        existing = list(csv.DictReader(handle))
    assert [(r["donor"], r["condition"]) for r in existing] == [
        ("Patient1", "SSNS"), ("Patient2", "FSGS"), ("Patient3", "FR/SDNS")]
    result = {
        "audited_at": datetime.now().astimezone().isoformat(),
        "article_doi": "10.1126/sciadv.adw9707", "pmid": "42497253", "pmcid": "PMC13398481",
        "workbook": str(WORKBOOK), "workbook_sha256": sha256(WORKBOOK),
        "fulltext_sha256": sha256(FULLTEXT),
        "article_participants": {"PCP": 24, "controls": 4, "total": 28},
        "table_s1_participant_rows": len(participants),
        "table_s1_sn_yes": n_sn, "table_s1_st_yes": n_st, "table_s1_both_yes": n_both,
        "table_s1_distinct_participant_keys": n_sn + n_st - n_both,
        "participant_count_discrepancy": n_sn + n_st - n_both - 28,
        "st_donor_counts": observed,
        "st_ids": [p["st_id"] for p in st_rows],
        "existing_gse300895_donors": [{"donor": r["donor"], "condition": r["condition"],
                                       "gsm": r["gsm"]} for r in existing],
        "gse300895_explicit_crosswalk": False,
        "raw_st_counts_or_hne_in_supplement": False,
        "eligible_new_donors": 0, "prospective_cohort_increment": 0,
        "completed_prospective_cohorts": 2, "remaining_prospective_cohorts": 3,
        "ln_upcr_locked_cohort_eligible": False,
        "expression_scoring_computed": False, "predictions_computed": False,
        "clinical_outcomes_computed": False, "model_outcomes_inspected": False,
        "status": "BLOCKED_TECHNICAL_AND_G1_NO_NEW_COHORT",
    }
    (OUT_T / "126a_podocyte_atlas_gate_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("""GATE G1 — BLOCKED
Blocking issue:      The 15 ST participant keys cannot be reconciled to the article total or to existing GSE300895 Patient1-3.
Evidence:            article reports 24 PCP + 4 controls = 28 | Table S1 yields 29 distinct participant keys | GEO uses unrelated Patient1-3/SSNS/FSGS/FR-SDNS labels without a crosswalk
Samples affected:    15 ST rows plus 3 existing GSE300895 donors
Why it matters:      An unidentified overlap would double-count a donor and invalidate independent-cohort inference.
Proposed reading (NOT applied): None; age/sex/group/name similarity is insufficient for identity assignment.
Decision needed:     Supply the explicit participant/ST/GSE300895 crosswalk and donor-level raw ST counts, coordinates, registered H&E and physical scale.""")


if __name__ == "__main__":
    main()
