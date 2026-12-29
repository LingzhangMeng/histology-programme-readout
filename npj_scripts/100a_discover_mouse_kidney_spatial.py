#!/usr/bin/env python3
"""
100a_discover_mouse_kidney_spatial.py — metadata-only mouse kidney spatial-cohort search.

Searches GEO for Mus musculus kidney/renal Visium or spatial transcriptomics and retrieves small
series-matrix/file-list metadata for kidney-context series with at least two samples. Already
analysed GSE322686/GSE273978/GSE308511/GSE200115 are labelled, not proposed as new downloads.
No expression matrices or images are downloaded and no model outcome is inspected.

Outputs: npj_tables/100a_mouse_geo_search_all.csv, 100a_mouse_cohort_file_inventory.csv,
         100a_mouse_sample_metadata.csv; npj_obj/mouse_cohort_discovery/.
Env: /home/meng/envs/sidish_env/bin/python. Sequential requests with 0.4 s intervals.
"""
from __future__ import annotations

import importlib.util
import json
import re
import urllib.parse
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, OUT_T
from geo_meta import read_series_matrix

QUERY = ('((kidney[All Fields] OR renal[All Fields]) AND '
         '(Visium[All Fields] OR "spatial transcriptomics"[All Fields])) '
         'AND "Mus musculus"[Organism] AND gse[Filter]')
CONTEXT = re.compile(
    r"kidney|renal|nephro|nephrit|glomerul|allograft|atmr|tcmr|angiomyolipoma|wilms", re.I)
EXISTING = {"GSE322686", "GSE273978", "GSE308511", "GSE200115"}
EXTRA = {"GSE283283"}


def helpers():
    path = Path(__file__).with_name("96a_discover_human_kidney_spatial.py")
    spec = importlib.util.spec_from_file_location("discovery_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    h = helpers()
    ids = json.loads(h.get(h.EUTILS + "/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "term": QUERY, "retmax": 500, "retmode": "json"})))["esearchresult"]["idlist"]
    summaries = json.loads(h.get(h.EUTILS + "/esummary.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "id": ",".join(ids), "retmode": "json"})))["result"]
    rows = []
    for uid in ids:
        item = summaries[uid]
        title = item.get("title", "")
        rows.append({
            "accession": item["accession"], "title": title, "n_samples": item.get("n_samples", 0),
            "pdat": item.get("pdat", ""), "taxon": item.get("taxon", ""),
            "gpl": item.get("gpl", ""), "suppfile": item.get("suppfile", ""),
            "pubmedids": ";".join(map(str, item.get("pubmedids", []))),
            "summary": item.get("summary", ""),
            "sample_titles": " | ".join(x["accession"] + ":" + x["title"]
                                         for x in item.get("samples", [])),
            "kidney_context": bool(CONTEXT.search(title)) or item["accession"] in EXTRA,
            "prior_use": "already_analysed" if item["accession"] in EXISTING else "not_analysed",
        })
    h.write_csv(Path(OUT_T) / "100a_mouse_geo_search_all.csv", rows, list(rows[0]))
    candidates = [r["accession"] for r in rows if r["kidney_context"] and int(r["n_samples"]) >= 2]
    out = Path(NPJ_OBJ) / "mouse_cohort_discovery"
    out.mkdir(parents=True, exist_ok=True)

    inventory, sample_frames = [], []
    for index, accession in enumerate(candidates, 1):
        print(f"[{index}/{len(candidates)}] {accession}", flush=True)
        directory = out / accession
        directory.mkdir(exist_ok=True)
        base = f"{h.GEO}/{h.bucket(accession)}/{accession}"
        try:
            if (directory / "filelist.txt").exists():
                filelist_bytes = (directory / "filelist.txt").read_bytes()
            else:
                filelist_bytes = h.get(f"{base}/suppl/filelist.txt")
                (directory / "filelist.txt").write_bytes(filelist_bytes)
            text = filelist_bytes.decode("utf-8", errors="replace")
            status = "ok"
        except Exception as exc:
            status = f"{type(exc).__name__}: {exc}"
            try:
                listing_bytes = h.get(f"{base}/suppl/")
                listing = listing_bytes.decode("utf-8", errors="replace")
                names = re.findall(r'href="([^"?/]+)"', listing)
                names = [n for n in names if n not in ("../", "filelist.txt")]
                text = "\n".join(f"File\t{n}" for n in names)
                filelist_bytes = text.encode()
                status = "ok_from_listing"
            except Exception:
                filelist_bytes = b""
                text = ""
        lines = [line for line in text.splitlines() if line and not line.startswith("#")]
        files = [line.split("\t")[1] for line in lines if len(line.split("\t")) >= 2]
        low = "\n".join(files).lower()
        archives = []
        for line in lines:
            fields = line.split("\t")
            if fields[0] == "Archive" and len(fields) >= 4:
                archives.append((fields[1], int(fields[3])))
        row = next(r for r in rows if r["accession"] == accession)
        inventory.append({
            **row, "filelist_status": status, "n_supplementary_rows": len(lines),
            "image_evidence": any(re.search(r"\.(tif|tiff|png|jpe?g)(\.gz)?$", f, re.I)
                                  or "hires_image" in f.lower() for f in files),
            "count_matrix_evidence": any(k in low for k in (
                "filtered_feature_bc_matrix", "raw_feature_bc_matrix", "counts", "matrix.mtx",
                "expression", "visium")),
            "position_evidence": any(k in low for k in ("tissue_positions", "tissue_position")),
            "scalefactor_evidence": "scalefactor" in low or any(f.endswith(".json.gz") for f in files),
            "archive_files": " | ".join(f"{n}:{s}" for n, s in archives),
            "archive_bytes": sum(s for _, s in archives),
            "supplementary_files": " | ".join(files),
        })
        matrix_file = directory / f"{accession}_series_matrix.txt.gz"
        try:
            if not matrix_file.exists():
                matrix_file.write_bytes(h.get(f"{base}/matrix/{matrix_file.name}"))
            _, samples = read_series_matrix(matrix_file)
            samples = samples.copy()
            samples.insert(0, "accession", accession)
            samples.insert(1, "gsm", samples.index)
            sample_frames.append(samples.reset_index(drop=True))
        except Exception as exc:
            inventory[-1]["matrix_status"] = f"{type(exc).__name__}: {exc}"
    fields = list(rows[0]) + ["filelist_status", "n_supplementary_rows", "image_evidence",
                              "count_matrix_evidence", "position_evidence", "scalefactor_evidence",
                              "archive_files", "archive_bytes", "supplementary_files", "matrix_status"]
    h.write_csv(Path(OUT_T) / "100a_mouse_cohort_file_inventory.csv", inventory, fields)
    if sample_frames:
        pd.concat(sample_frames, ignore_index=True, sort=False).to_csv(
            Path(OUT_T) / "100a_mouse_sample_metadata.csv", index=False)
    print(f"Complete: {len(ids)} search hits, {len(inventory)} metadata candidates")


if __name__ == "__main__":
    main()
