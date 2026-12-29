#!/usr/bin/env python3
"""
107a_prospective_cohort_search.py — dated metadata-only donor-rich cohort discovery.

Runs frozen Q1/Q2 GEO queries on 2026-12-27, unions hits and compares with the 96a ledger. Existing
96a metadata are explicitly labelled cached; every new candidate's file list and series matrix are
retrieved anew. No expression matrices, images or model outcomes are read.

Outputs: 107a_geo_search_all.csv, 107a_cohort_file_inventory.csv, 107a_sample_metadata.csv,
107a_search_provenance.json and npj_obj/prospective_cohort_search_20261227/ metadata.
Env: /home/meng/envs/sidish_env/bin/python. Sequential NCBI requests with 0.4-s delay.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, OUT_T
from geo_meta import read_series_matrix

Q1 = ('((kidney[All Fields] OR renal[All Fields]) AND '
      '(Visium[All Fields] OR "spatial transcriptomics"[All Fields])) '
      'AND "Homo sapiens"[Organism] AND gse[Filter]')
Q2 = ('((kidney[All Fields] OR renal[All Fields]) AND '
      '(Visium[All Fields] OR "spatial transcriptomic"[All Fields])) '
      'AND "Homo sapiens"[Organism] AND gse[Filter]')
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
OUT = Path(NPJ_OBJ) / "prospective_cohort_search_20261227"
CACHE = Path(NPJ_OBJ) / "cohort_discovery"
CONTEXT = re.compile(r"kidney|renal|nephro|nephrit|glomerul|allograft|atmr|tcmr|angiomyolipoma|wilms", re.I)
DEVELOPMENT = {"GSE183456", "GSE250138", "GSE304669"}
CURRENT_EXTERNAL = {"GSE307817", "GSE317226", "GSE206306", "GSE300895", "GSE211785"}
HISTORICAL = {"GSE322686", "GSE273978", "GSE308511", "GSE200115", "GSE233512", "GSE323994"}
CLOSED = {"GSE175540"}
FIELDS = ["accession", "title", "n_samples", "pdat", "taxon", "gpl", "suppfile", "bioproject",
          "pubmedids", "summary", "sample_titles", "kidney_context", "prior_use"]
INVENTORY_EXTRA = ["matrix_status", "matrix_files", "filelist_status", "n_supplementary_rows",
                   "filelist_sha256", "image_evidence", "count_matrix_evidence", "position_evidence",
                   "scalefactor_evidence", "visium_hd_evidence", "supplementary_files"]


def get(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "prospective-histology-cohort-search/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    time.sleep(0.4)
    return data


def bucket(accession: str) -> str:
    return re.sub(r"\d{3}$", "nnn", accession)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prior_use(accession: str) -> str:
    if accession in DEVELOPMENT:
        return "current_development"
    if accession in CURRENT_EXTERNAL:
        return "current_external_not_new"
    if accession in HISTORICAL:
        return "historical_analysis_not_submission"
    if accession in CLOSED:
        return "metadata_gate_closed_106a"
    return "not_analysed"


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def search(query: str):
    url = EUTILS + "/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "term": query, "retmax": 500, "retmode": "json"})
    result = json.loads(get(url))["esearchresult"]
    return result["idlist"], int(result["count"])


def retrieve_new(accession: str, row: dict):
    directory = OUT / accession
    directory.mkdir(parents=True, exist_ok=True)
    base = f"{GEO}/{bucket(accession)}/{accession}"
    try:
        path = directory / "filelist.txt"
        filelist_bytes = path.read_bytes() if path.exists() else get(f"{base}/suppl/filelist.txt")
        path.write_bytes(filelist_bytes)
        filelist_text = filelist_bytes.decode("utf-8", errors="replace")
        filelist_status = "ok"
    except Exception as exc:
        filelist_bytes = b""
        filelist_text = ""
        filelist_status = f"{type(exc).__name__}: {exc}"
        try:
            listing_bytes = get(f"{base}/suppl/")
            listing = listing_bytes.decode("utf-8", errors="replace")
            (directory / "suppl_index.html").write_bytes(listing_bytes)
            names = [name for name in re.findall(r'href="([^"?/]+)"', html.unescape(listing))
                     if name not in ("../", "filelist.txt")]
            filelist_text = "\n".join(f"File\t{name}" for name in names)
            filelist_bytes = filelist_text.encode()
            filelist_status = "ok_from_listing"
        except Exception:
            pass
    matrix_files = [f"{accession}_series_matrix.txt.gz"]
    try:
        path = directory / matrix_files[0]
        if not path.exists():
            path.write_bytes(get(f"{base}/matrix/{matrix_files[0]}"))
        matrix_status = "ok"
    except Exception as exc:
        matrix_files = []
        matrix_status = f"{type(exc).__name__}: {exc}"
        try:
            listing = get(f"{base}/matrix/").decode("utf-8", errors="replace")
            matrix_files = sorted(set(re.findall(
                rf'href="({accession}[^"/]*series_matrix\.txt\.gz)"', html.unescape(listing))))
            for filename in matrix_files:
                path = directory / filename
                if not path.exists():
                    path.write_bytes(get(f"{base}/matrix/{filename}"))
            matrix_status = "ok_from_listing" if matrix_files else matrix_status
        except Exception:
            pass
    lines = [line for line in filelist_text.splitlines() if line.strip() and not line.startswith("#")]
    names = [line.split("\t")[1] for line in lines if len(line.split("\t")) >= 2]
    low = "\n".join(names).lower()
    inventory = {**row, "matrix_status": matrix_status, "matrix_files": ";".join(matrix_files),
                 "filelist_status": filelist_status, "n_supplementary_rows": len(lines),
                 "filelist_sha256": sha256(filelist_bytes) if filelist_bytes else "",
                 "image_evidence": any(re.search(r"\.(tif|tiff|png|jpe?g)(\.gz)?$", x, re.I)
                                       or "hires_image" in x.lower() for x in names),
                 "count_matrix_evidence": any(k in low for k in (
                     "filtered_feature_bc_matrix", "raw_feature_bc_matrix", "counts", "matrix.mtx",
                     "expression", "visium")),
                 "position_evidence": any(k in low for k in ("tissue_positions", "tissue_position")),
                 "scalefactor_evidence": "scalefactor" in low,
                 "visium_hd_evidence": any(k in low for k in ("binned_outputs", "square_0", "008um")),
                 "supplementary_files": " | ".join(names)}
    frames = []
    for matrix_file in matrix_files:
        _, samples = read_series_matrix(directory / matrix_file)
        samples = samples.copy()
        samples.insert(0, "accession", accession)
        samples.insert(1, "matrix_file", matrix_file)
        samples.insert(2, "gsm", samples.index)
        frames.append(samples.reset_index(drop=True))
    return inventory, frames


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q1_ids, q1_count = search(Q1)
    q2_ids, q2_count = search(Q2)
    ids = list(dict.fromkeys(q1_ids + q2_ids))
    summary_url = EUTILS + "/esummary.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "id": ",".join(ids), "retmode": "json"})
    summaries = json.loads(get(summary_url))["result"]
    old = pd.read_csv(Path(OUT_T) / "96a_geo_search_all.csv")
    old_accessions = set(old.accession)
    old_inventory = pd.read_csv(Path(OUT_T) / "96a_cohort_file_inventory.csv").set_index("accession")
    old_samples = pd.read_csv(Path(OUT_T) / "96a_sample_metadata.csv", low_memory=False)
    all_rows, candidates, query_by_accession = [], [], {}
    for uid in ids:
        item = summaries[uid]
        accession = item["accession"]
        query_by_accession[accession] = ";".join(
            q for q, qids in [("Q1", q1_ids), ("Q2", q2_ids)] if uid in qids)
        row = {**{key: item.get(key, "") for key in FIELDS},
               "pubmedids": ";".join(map(str, item.get("pubmedids", []))),
               "sample_titles": " | ".join(x["accession"] + ":" + x["title"]
                                            for x in item.get("samples", [])),
               "kidney_context": bool(CONTEXT.search(item.get("title", ""))),
               "prior_use": prior_use(accession),
               "query_membership": query_by_accession[accession],
               "new_since_2026_12_24": accession not in old_accessions}
        all_rows.append(row)
        if row["kidney_context"] and int(item.get("n_samples") or 0) >= 3:
            candidates.append(accession)
    fields = FIELDS + ["query_membership", "new_since_2026_12_24"]
    write_csv(Path(OUT_T) / "107a_geo_search_all.csv", all_rows, fields)

    inventory, sample_frames = [], []
    for index, accession in enumerate(candidates, 1):
        row = next(x for x in all_rows if x["accession"] == accession)
        if accession in old_inventory.index:
            cached = old_inventory.loc[accession].to_dict()
            current = {**cached, **row, "metadata_source": "96a_cache_2026_12_24"}
            inventory.append(current)
            subset = old_samples[old_samples.accession == accession]
            if len(subset):
                sample_frames.append(subset)
        else:
            print(f"NEW METADATA [{index}/{len(candidates)}] {accession}", flush=True)
            current, frames = retrieve_new(accession, row)
            current["metadata_source"] = "fresh_2026_12_27"
            inventory.append(current)
            sample_frames.extend(frames)
    inventory_fields = fields + INVENTORY_EXTRA + ["metadata_source"]
    write_csv(Path(OUT_T) / "107a_cohort_file_inventory.csv", inventory, inventory_fields)
    samples = pd.concat(sample_frames, ignore_index=True, sort=False)
    samples.to_csv(Path(OUT_T) / "107a_sample_metadata.csv", index=False)
    new_accessions = sorted(set(accession for accession in candidates if accession not in old_accessions))
    provenance = dict(search_date="2026-12-27", retrieved_at=datetime.now().astimezone().isoformat(),
                      queries={"Q1": Q1, "Q2": Q2}, q1_count=q1_count, q2_count=q2_count,
                      union_hit_count=len(ids), metadata_candidate_count=len(candidates),
                      previous_2026_12_24_hit_count=len(old), new_metadata_accessions=new_accessions,
                      expression_or_image_outcomes_inspected=False,
                      cache="96a metadata only; fresh retrieval for every new accession")
    (Path(OUT_T) / "107a_search_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)
    print(f"Wrote {len(all_rows)} hits, {len(inventory)} inventory rows, {len(samples)} sample rows")


if __name__ == "__main__":
    main()
