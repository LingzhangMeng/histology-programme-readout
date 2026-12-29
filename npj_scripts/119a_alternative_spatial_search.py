#!/usr/bin/env python3
"""
119a_alternative_spatial_search.py — metadata-only search for spatial platforms and clinical terms.

Preserves all prior ledgers, searches human kidney-context GEO series with alternative whole-transcriptome
spatial terminology and clinical outcome terms, and compares accessions with the frozen 114a union.
Only E-utilities metadata are retrieved; no expression, image or model outcome is inspected.
Env: /home/meng/envs/sidish_env/bin/python. Sequential NCBI requests through 107a (0.4-s delay).
Parallelism: not needed; sequential requests respect the public NCBI rate limit.
"""
from __future__ import annotations

import importlib
import json
import urllib.parse
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import OUT_T

m107a = importlib.import_module("107a_prospective_cohort_search")
OUT_T = Path(OUT_T)
CONTEXT = (
    '(kidney[All Fields] OR renal[All Fields] OR nephritis[All Fields] OR '
    'nephropathy[All Fields] OR glomerulonephritis[All Fields] OR allograft[All Fields])'
)
QUERIES = {
    "Q6_alternative_platforms": (
        f'({CONTEXT} AND ("Slide-seq"[All Fields] OR "Slide-seqV2"[All Fields] OR '
        '"Seq-Scope"[All Fields] OR "Stereo-seq"[All Fields] OR "DBiT-seq"[All Fields] OR '
        '"Curio Seeker"[All Fields] OR "PIXEL-seq"[All Fields])) '
        'AND "Homo sapiens"[Organism] AND gse[Filter]'
    ),
    "Q7_other_spatial_terms": (
        f'({CONTEXT} AND ("spatial gene expression"[All Fields] OR '
        '"spatial RNA sequencing"[All Fields] OR "spatially resolved transcriptomics"[All Fields] OR '
        '"spatial transcriptome sequencing"[All Fields])) '
        'AND "Homo sapiens"[Organism] AND gse[Filter]'
    ),
    "Q8_clinical_terms": (
        f'({CONTEXT} AND (Visium[All Fields] OR "spatial transcriptomics"[All Fields] OR '
        '"spatial transcriptomic"[All Fields]) AND (eGFR[All Fields] OR '
        '"estimated glomerular filtration rate"[All Fields] OR proteinuria[All Fields] OR '
        'albuminuria[All Fields] OR creatinine[All Fields])) '
        'AND "Homo sapiens"[Organism] AND gse[Filter]'
    ),
    "Q9_high_definition": (
        f'({CONTEXT} AND ("Visium HD"[All Fields] OR '
        '"high-definition spatial transcriptomics"[All Fields] OR '
        '"high definition spatial transcriptomics"[All Fields])) '
        'AND "Homo sapiens"[Organism] AND gse[Filter]'
    ),
}
FIELDS = [
    "accession", "title", "n_samples", "pdat", "taxon", "gpl", "suppfile", "bioproject",
    "pubmedids", "summary", "sample_titles", "prior_use", "query_membership", "new_since_114a",
]


def main():
    hits = {}
    counts = {}
    for name, query in QUERIES.items():
        ids, count = m107a.search(query)
        hits[name] = ids
        counts[name] = count
        print(f"{name}: {count} hits", flush=True)
    ids = list(dict.fromkeys(uid for values in hits.values() for uid in values))
    summaries = {}
    for start in range(0, len(ids), 150):
        chunk = ids[start:start + 150]
        url = m107a.EUTILS + "/esummary.fcgi?" + urllib.parse.urlencode(
            {"db": "gds", "id": ",".join(chunk), "retmode": "json"})
        result = json.loads(m107a.get(url))["result"]
        summaries.update({uid: result[uid] for uid in chunk})
    previous = pd.read_csv(OUT_T / "114a_geo_search_all.csv")
    previous_accessions = set(previous.accession)
    rows = []
    for uid in ids:
        item = summaries[uid]
        accession = item["accession"]
        rows.append({
            "accession": accession,
            "title": item.get("title", ""),
            "n_samples": item.get("n_samples", ""),
            "pdat": item.get("pdat", ""),
            "taxon": item.get("taxon", ""),
            "gpl": item.get("gpl", ""),
            "suppfile": item.get("suppfile", ""),
            "bioproject": item.get("bioproject", ""),
            "pubmedids": ";".join(map(str, item.get("pubmedids", []))),
            "summary": item.get("summary", ""),
            "sample_titles": " | ".join(
                x["accession"] + ":" + x["title"] for x in item.get("samples", [])),
            "prior_use": m107a.prior_use(accession),
            "query_membership": ";".join(
                name for name, values in hits.items() if uid in values),
            "new_since_114a": accession not in previous_accessions,
        })
    table = pd.DataFrame(rows, columns=FIELDS)
    table.to_csv(OUT_T / "119a_alternative_spatial_search.csv", index=False)
    new = table[table.new_since_114a].copy()
    new.to_csv(OUT_T / "119a_new_since_114a.csv", index=False)
    provenance = {
        "search_date": "2026-12-28",
        "retrieved_at": datetime.now().astimezone().isoformat(),
        "queries": QUERIES,
        "query_counts": counts,
        "union_hit_count": len(table),
        "new_since_114a_count": len(new),
        "new_accessions": sorted(new.accession),
        "previous_114a_union_count": len(previous),
        "expression_or_image_outcomes_inspected": False,
        "previous_searches_preserved": True,
        "metadata_retrieval": "NCBI E-utilities esearch/esummary only",
    }
    (OUT_T / "119a_search_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)
    if len(new):
        print(new[["accession", "title", "n_samples", "query_membership"]].to_string(index=False))


if __name__ == "__main__":
    main()
