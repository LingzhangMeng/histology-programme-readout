#!/usr/bin/env python3
"""
114b_cellxgene_spatial_search.py — public CELLxGENE Discover kidney-Visium metadata inventory.

Joins public collection and dataset-index metadata without downloading H5AD assets or inspecting outcomes.
Donor count and disease labels are screening fields only; H&E, raw counts, geometry and independence require
source-level verification. Env: sidish Python; sequential public API requests; metadata only.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import NPJ_OBJ, OUT_T

OUT = Path(NPJ_OBJ) / "prospective_cohort_refresh_20261228"
URLS = {
    "collections": "https://api.cellxgene.cziscience.com/curation/v1/collections?visibility=PUBLIC",
    "dataset_index": "https://api.cellxgene.cziscience.com/dp/v1/datasets/index",
}


def get(name: str) -> tuple[bytes, object]:
    path = OUT / f"cellxgene_{name}.json"
    if path.exists():
        data = path.read_bytes()
    else:
        request = urllib.request.Request(URLS[name], headers={"User-Agent": "kidney-histology-cohort-search/1.0"})
        with urllib.request.urlopen(request, timeout=180) as response:
            data = response.read()
        path.write_bytes(data)
        time.sleep(0.4)
    return data, json.loads(data)


def labels(value) -> list[str]:
    return [x.get("label", "") for x in value or [] if isinstance(x, dict)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = {}
    objects = {}
    for name in URLS:
        raw[name], objects[name] = get(name)
    collections = objects["collections"]
    index_obj = objects["dataset_index"]
    if isinstance(index_obj, list):
        index_items = index_obj
    else:
        index_items = next((index_obj[k] for k in ["datasets", "dataset_index"] if k in index_obj), [])
    index = {x.get("dataset_id"): x for x in index_items if isinstance(x, dict)}
    rows = []
    for collection in collections:
        if not isinstance(collection, dict):
            continue
        for dataset in collection.get("datasets", []):
            assays = labels(dataset.get("assay"))
            tissues = labels(dataset.get("tissue"))
            organisms = labels(dataset.get("organism"))
            if not any("Visium" in x for x in assays):
                continue
            if not any(re.search(r"kidney|renal", x, re.I) for x in tissues):
                continue
            if not any(x == "Homo sapiens" for x in organisms):
                continue
            dataset_id = dataset.get("dataset_id")
            extra = index.get(dataset_id, {})
            diseases = labels(extra.get("disease", dataset.get("disease")))
            donors = extra.get("donor_id", []) or []
            assets = extra.get("assets", []) or []
            rows.append({
                "collection_id": collection.get("collection_id"),
                "collection_name": collection.get("name"),
                "collection_doi": collection.get("doi"),
                "collection_url": collection.get("collection_url"),
                "dataset_id": dataset_id,
                "dataset_title": extra.get("title"),
                "assay": ";".join(labels(extra.get("assay", dataset.get("assay")))),
                "tissue": ";".join(labels(extra.get("tissue", dataset.get("tissue")))),
                "disease": ";".join(diseases),
                "n_donor_labels": len(set(donors)),
                "donor_ids": ";".join(map(str, donors)),
                "primary_cell_count": extra.get("primary_cell_count"),
                "h5ad_bytes": next((x.get("filesize") for x in assets if x.get("filetype") == "H5AD"), None),
                "h5ad_url": next((x.get("url") for x in assets if x.get("filetype") == "H5AD"), None),
                "source_metadata_only": True,
                "manual_gate_required": True,
            })
    table = pd.DataFrame(rows).drop_duplicates("dataset_id").sort_values(
        ["collection_name", "dataset_title", "dataset_id"], na_position="last")
    table.to_csv(Path(OUT_T) / "114b_cellxgene_kidney_visium_datasets.csv", index=False)
    collections_summary = (table.groupby(["collection_id", "collection_name", "collection_doi"], dropna=False)
                           .agg(n_datasets=("dataset_id", "nunique"),
                                n_donor_labels_sum=("n_donor_labels", "sum"),
                                diseases=("disease", lambda x: " | ".join(sorted(set(x)))))
                           .reset_index())
    collections_summary.to_csv(Path(OUT_T) / "114b_cellxgene_kidney_visium_collections.csv", index=False)
    provenance = {
        "retrieved_at": datetime.now().astimezone().isoformat(),
        "urls": URLS,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()},
        "n_public_collections": len(collections),
        "n_index_datasets": len(index_items),
        "n_human_kidney_visium_datasets": len(table),
        "n_human_kidney_visium_collections": len(collections_summary),
        "h5ad_downloaded": False,
        "expression_or_image_outcomes_inspected": False,
    }
    (Path(OUT_T) / "114b_cellxgene_search_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(collections_summary.to_string(index=False))
    print("\nNon-tumour or mixed-disease dataset rows:")
    subset = table[~table.disease.str.contains("carcinoma|cancer|tumou?r|neoplasm|angiomyolipoma", case=False,
                                                regex=True, na=False)]
    print(subset[["collection_name", "dataset_title", "disease", "n_donor_labels", "dataset_id"]].to_string(index=False))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
