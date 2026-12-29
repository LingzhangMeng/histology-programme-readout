#!/usr/bin/env python3
"""
96a_discover_human_kidney_spatial.py — outcome-independent GEO cohort discovery.

Searches human kidney/renal GEO series mentioning Visium or spatial transcriptomics, stores every
ESummary record, then retrieves series matrices and supplementary-file lists for kidney-context
series with at least three samples. No expression matrices, images, model outputs or performance
results are read. Donor counts remain unknown unless an explicit metadata field supports them.

Outputs: npj_tables/96a_geo_search_all.csv, 96a_cohort_file_inventory.csv,
         96a_sample_metadata.csv; npj_obj/cohort_discovery/<GSE>/ metadata files.
Env: /home/meng/envs/sidish_env/bin/python
Parallelism: not needed; sequential requests with a 0.4 s interval respect NCBI rate limits.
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
from pathlib import Path

import pandas as pd

from config import NPJ_DOCS, NPJ_OBJ, OUT_T
from geo_meta import read_series_matrix

QUERY = ('((kidney[All Fields] OR renal[All Fields]) AND '
         '(Visium[All Fields] OR "spatial transcriptomics"[All Fields])) '
         'AND "Homo sapiens"[Organism] AND gse[Filter]')
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
OUT = Path(NPJ_OBJ) / "cohort_discovery"
CONTEXT = re.compile(
    r"kidney|renal|nephro|nephrit|glomerul|allograft|atmr|tcmr|angiomyolipoma|wilms", re.I)
EXISTING = {
    "GSE183456", "GSE250138", "GSE304669", "GSE307817", "GSE317226", "GSE322686",
    "GSE273978", "GSE308511", "GSE206306", "GSE300895", "GSE200115",
}
FIELDS = [
    "accession", "title", "n_samples", "pdat", "taxon", "gpl", "suppfile", "bioproject",
    "pubmedids", "summary", "sample_titles", "kidney_context", "prior_use",
]


def get(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "histology-cohort-discovery/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    time.sleep(0.4)
    return data


def bucket(accession: str) -> str:
    return re.sub(r"\d{3}$", "nnn", accession)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    search_url = EUTILS + "/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "term": QUERY, "retmax": 500, "retmode": "json"})
    search = json.loads(get(search_url))
    ids = search["esearchresult"]["idlist"]
    summary_url = EUTILS + "/esummary.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "id": ",".join(ids), "retmode": "json"})
    summaries = json.loads(get(summary_url))["result"]

    all_rows = []
    candidates = []
    for uid in ids:
        item = summaries[uid]
        context = bool(CONTEXT.search(item.get("title", "")))
        row = {
            **{key: item.get(key, "") for key in FIELDS},
            "pubmedids": ";".join(map(str, item.get("pubmedids", []))),
            "sample_titles": " | ".join(x["accession"] + ":" + x["title"]
                                         for x in item.get("samples", [])),
            "kidney_context": context,
            "prior_use": "already_analysed" if item["accession"] in EXISTING else "not_analysed",
        }
        all_rows.append(row)
        if context and int(item.get("n_samples") or 0) >= 3:
            candidates.append(item["accession"])
    write_csv(Path(OUT_T) / "96a_geo_search_all.csv", all_rows, FIELDS)

    inventory = []
    sample_frames = []
    for index, accession in enumerate(candidates, 1):
        print(f"[{index}/{len(candidates)}] {accession}", flush=True)
        directory = OUT / accession
        directory.mkdir(exist_ok=True)
        base = f"{GEO}/{bucket(accession)}/{accession}"
        filelist_url = f"{base}/suppl/filelist.txt"
        try:
            if (directory / "filelist.txt").exists():
                filelist_bytes = (directory / "filelist.txt").read_bytes()
            else:
                filelist_bytes = get(filelist_url)
                (directory / "filelist.txt").write_bytes(filelist_bytes)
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

        matrix_url = f"{base}/matrix/{accession}_series_matrix.txt.gz"
        try:
            matrix_files = [f"{accession}_series_matrix.txt.gz"]
            if not (directory / matrix_files[0]).exists():
                matrix_bytes = get(matrix_url)
                (directory / matrix_files[0]).write_bytes(matrix_bytes)
            matrix_status = "ok"
        except Exception as exc:
            matrix_files = []
            matrix_status = f"{type(exc).__name__}: {exc}"
            try:
                listing = get(f"{base}/matrix/").decode("utf-8", errors="replace")
                matrix_files = sorted(set(re.findall(
                    rf'href="({accession}[^"/]*series_matrix\.txt\.gz)"', html.unescape(listing))))
                for filename in matrix_files:
                    if not (directory / filename).exists():
                        content = get(f"{base}/matrix/{filename}")
                        (directory / filename).write_bytes(content)
                matrix_status = "ok_from_listing" if matrix_files else matrix_status
            except Exception:
                pass

        lines = [line for line in filelist_text.splitlines()
                 if line.strip() and not line.startswith("#")]
        file_names = [line.split("\t")[1] for line in lines if len(line.split("\t")) >= 2]
        low = "\n".join(file_names).lower()
        row = next(x for x in all_rows if x["accession"] == accession)
        inventory.append({
            **row,
            "matrix_status": matrix_status,
            "matrix_files": ";".join(matrix_files),
            "filelist_status": filelist_status,
            "n_supplementary_rows": len(lines),
            "filelist_sha256": sha256(filelist_bytes) if filelist_bytes else "",
            "image_evidence": any(re.search(r"\.(tif|tiff|png|jpe?g)(\.gz)?$", x, re.I)
                                  or "hires_image" in x.lower() for x in file_names),
            "count_matrix_evidence": any(k in low for k in (
                "filtered_feature_bc_matrix", "raw_feature_bc_matrix", "counts", "matrix.mtx",
                "expression", "visium")),
            "position_evidence": any(k in low for k in ("tissue_positions", "tissue_position")),
            "scalefactor_evidence": "scalefactor" in low,
            "visium_hd_evidence": any(k in low for k in ("binned_outputs", "square_0", "008um")),
            "supplementary_files": " | ".join(file_names),
        })

        for matrix_file in matrix_files:
            _, samples = read_series_matrix(directory / matrix_file)
            samples = samples.copy()
            samples.insert(0, "accession", accession)
            samples.insert(1, "matrix_file", matrix_file)
            samples.insert(2, "gsm", samples.index)
            sample_frames.append(samples.reset_index(drop=True))

    inventory_fields = FIELDS + [
        "matrix_status", "matrix_files", "filelist_status", "n_supplementary_rows",
        "filelist_sha256", "image_evidence", "count_matrix_evidence", "position_evidence",
        "scalefactor_evidence", "visium_hd_evidence", "supplementary_files",
    ]
    write_csv(Path(OUT_T) / "96a_cohort_file_inventory.csv", inventory, inventory_fields)
    if sample_frames:
        samples = pd.concat(sample_frames, ignore_index=True, sort=False)
        samples.to_csv(Path(OUT_T) / "96a_sample_metadata.csv", index=False)

    report = f"""# Human kidney spatial-cohort discovery — 2026-12-24

## S0 question and analysis boundary

The objective is independent external evaluation of a fixed histology-to-programme readout and its
paired improvement over source-matched pooled ridge. The primary response is per-section Spearman
correlation, summarised at donor/block level. New cohorts are confirmatory external evaluations;
any model tuning is restricted to KPMP, GSE250138 and GSE304669. Every eligible new cohort must be
reported, including negative results. Cohort selection uses metadata and technical compatibility,
never adaptation performance.

## Search provenance

- Repository: NCBI GEO DataSets, E-utilities, accessed 2026-12-24.
- Query: `{QUERY}`
- Hits: {len(ids)} human GSE records; complete ledger: `npj_tables/96a_geo_search_all.csv`.
- Metadata retrieval: {len(candidates)} kidney-context series with at least three samples.
- No expression data, histology images or model results were used during candidate selection.
- Downloaded metadata and SHA-256-recorded file lists: `npj_obj/cohort_discovery/`.

## Required G1/G2 checks before modelling

For every candidate, verify biological donor identity, repeated sections, tissue and disease,
platform/chemistry, raw integer counts, H&E availability and image-to-spot scale factors. Sample
count is not donor count. Donor-like field names require manual cross-checking against the GEO
record and primary publication. Samples lacking verified donor structure can support unit-level
descriptive analysis only. No modelling is authorised by file-name evidence alone.

## Selection status

This is an inventory, not a completed eligibility decision. Review
`96a_cohort_file_inventory.csv` and `96a_sample_metadata.csv`; record every exclusion and its
reason before downloading full deposits. Public GEO terms apply; individual series licences and
publication-specific data-use statements remain to be checked.
"""
    report_dir = Path(NPJ_DOCS) if Path(NPJ_DOCS).is_dir() else Path(NPJ_DOCS).parent / "docs"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "COHORT_EXTENSION_ANALYSIS_PLAN.md"
    if not report_path.exists():
        report_path.write_text(report, encoding="utf-8")
    print(f"Search hits: {len(ids)}; metadata candidates: {len(candidates)}")
    print(f"Wrote {len(inventory)} inventory rows and {sum(len(x) for x in sample_frames)} sample rows")


if __name__ == "__main__":
    main()
