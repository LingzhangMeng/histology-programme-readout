#!/usr/bin/env python3
"""
114a_prospective_cohort_refresh.py — dated broader metadata-only cohort search.

Preserves 107a outputs, repeats its Q1/Q2 and adds spatial-transcriptome, spatial-profiling and atlas-title
queries. Only new kidney-context accessions receive fresh file-list/series-matrix retrieval. No expression,
image or model outcome is inspected. Env: sidish Python; sequential NCBI requests with 0.4-s delay.
"""
from __future__ import annotations

import importlib
import json
import urllib.parse
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, OUT_T

m107a = importlib.import_module("107a_prospective_cohort_search")
OUT = Path(NPJ_OBJ) / "prospective_cohort_refresh_20261228"
m107a.OUT = OUT
Q3 = ('((nephritis[All Fields] OR glomerulonephritis[All Fields] OR kidney[All Fields] OR renal[All Fields]) '
      'AND (Visium[All Fields] OR "spatial transcriptome"[All Fields])) '
      'AND "Homo sapiens"[Organism] AND gse[Filter]')
Q4 = ('((kidney[All Fields] OR renal[All Fields]) AND '
      '("spatially resolved"[All Fields] OR "spatial profiling"[All Fields])) '
      'AND "Homo sapiens"[Organism] AND gse[Filter]')
Q5 = '"Cellular and spatial drivers of unresolved injury"[Title] AND gse[Filter]'
QUERIES = {"Q1": m107a.Q1, "Q2": m107a.Q2, "Q3": Q3, "Q4": Q4, "Q5": Q5}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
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
    previous = pd.read_csv(Path(OUT_T) / "107a_geo_search_all.csv")
    previous_accessions = set(previous.accession)
    rows = []
    for uid in ids:
        item = summaries[uid]
        accession = item["accession"]
        membership = ";".join(name for name, values in hits.items() if uid in values)
        row = {**{key: item.get(key, "") for key in m107a.FIELDS},
               "pubmedids": ";".join(map(str, item.get("pubmedids", []))),
               "sample_titles": " | ".join(x["accession"] + ":" + x["title"]
                                            for x in item.get("samples", [])),
               "kidney_context": bool(m107a.CONTEXT.search(item.get("title", ""))),
               "prior_use": m107a.prior_use(accession),
               "query_membership": membership,
               "new_since_2026_12_27": accession not in previous_accessions}
        rows.append(row)
    fields = m107a.FIELDS + ["query_membership", "new_since_2026_12_27"]
    m107a.write_csv(Path(OUT_T) / "114a_geo_search_all.csv", rows, fields)
    candidates = [row for row in rows if row["new_since_2026_12_27"] and row["kidney_context"]
                  and int(row["n_samples"] or 0) >= 2]
    inventory, sample_frames = [], []
    for index, row in enumerate(candidates, 1):
        print(f"NEW METADATA [{index}/{len(candidates)}] {row['accession']}: {row['title']}", flush=True)
        current, frames = m107a.retrieve_new(row["accession"], row)
        current["metadata_source"] = "fresh_2026_12_28"
        current["manual_review_required"] = True
        inventory.append(current)
        sample_frames.extend(frames)
    inventory_fields = fields + m107a.INVENTORY_EXTRA + ["metadata_source", "manual_review_required"]
    m107a.write_csv(Path(OUT_T) / "114a_new_candidate_inventory.csv", inventory, inventory_fields)
    if sample_frames:
        samples = pd.concat(sample_frames, ignore_index=True, sort=False)
    else:
        samples = pd.DataFrame(columns=["accession"])
    samples.to_csv(Path(OUT_T) / "114a_new_sample_metadata.csv", index=False)
    provenance = {
        "search_date": "2026-12-28",
        "retrieved_at": datetime.now().astimezone().isoformat(),
        "queries": QUERIES,
        "query_counts": counts,
        "union_hit_count": len(ids),
        "previous_union_hit_count": len(previous),
        "new_accessions": sorted(row["accession"] for row in rows if row["new_since_2026_12_27"]),
        "new_kidney_context_candidates": [row["accession"] for row in candidates],
        "expression_or_image_outcomes_inspected": False,
        "previous_search_preserved": True,
    }
    (Path(OUT_T) / "114a_search_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)
    print(f"Wrote {len(rows)} hits and {len(inventory)} new candidate inventories", flush=True)


if __name__ == "__main__":
    main()
