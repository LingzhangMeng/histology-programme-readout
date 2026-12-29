#!/usr/bin/env python3
"""
118a_anca_annotation_geometry.py — pinned expert-polygon download and H&E alignment QC.

Uses ANCA-GN repository commit 5429bd2 and the source convention axis-0=row, axis-1=column. Maps exact
polygons to frozen full-resolution spot coordinates and renders representative overlays. No pathology
fraction, clinical association or model outcome is computed. Env: spatial Python; metadata download + CPU QC.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from PIL import Image

import fig_common as FC
from config import DATASET, NPJ_OBJ, NPJ_TABLES, P1_TABLES

COMMIT = "5429bd2279d87c35e68047e3e5590e4d8d4d8365"
REPO = "https://api.github.com/repos/imsb-uke/ANCA-GN_transcriptomics"
RAW = f"https://raw.githubusercontent.com/imsb-uke/ANCA-GN_transcriptomics/{COMMIT}/"
OBJ = Path(NPJ_OBJ) / "ANCA_pathology_annotations"
ROOT = Path(DATASET) / "GSE250138"
OUT_T = Path(NPJ_TABLES)
QA_SAMPLES = ["V1_A", "V3_A", "V5_B", "V6_D"]


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "kidney-histology-pathology-qc/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    time.sleep(0.2)
    return data


def polygons(sample: str, category: str):
    path = OBJ / "annotations_visium" / sample / f"{category}.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    result = []
    for _, group in frame[frame["shape-type"] == "polygon"].groupby("index"):
        points = group[["axis-1", "axis-0"]].to_numpy(float)
        if len(points) >= 3:
            result.append(points)
    return result


def main():
    spots = pd.read_csv(OUT_T / "57a_gse250138_spot_scores.csv")
    disease = sorted(sample for sample in spots["sample"].unique() if sample.startswith("V"))
    assert len(disease) == 20
    tree_path = OBJ / "repository_tree.json"
    OBJ.mkdir(parents=True, exist_ok=True)
    if not tree_path.exists():
        tree_path.write_bytes(get(f"{REPO}/git/trees/{COMMIT}?recursive=1"))
    tree = json.loads(tree_path.read_text())
    wanted = {f"annotations_visium/{sample}/{category}.csv"
              for sample in disease for category in ["cresent", "normal", "scarred"]}
    entries = [entry for entry in tree["tree"] if entry.get("path") in wanted]
    manifest = []
    for entry in entries:
        relative = entry["path"]
        path = OBJ / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(get(RAW + relative))
        assert path.stat().st_size == entry["size"]
        manifest.append({"path": relative, "blob_sha": entry["sha"], "bytes": entry["size"],
                         "download_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame(manifest).to_csv(OUT_T / "118a_anca_annotation_download_manifest.csv", index=False)

    rows = []
    cache = {}
    for sample in disease:
        group = spots[spots["sample"] == sample]
        prefix = group.accession.iloc[0]
        scale = json.loads(gzip.open(ROOT / f"{prefix}_scalefactors_json.json.gz", "rt").read())
        factor = scale["tissue_hires_scalef"]
        image = Image.open(io.BytesIO(gzip.open(ROOT / f"{prefix}_tissue_hires_image.png.gz", "rb").read())).convert("RGB")
        coordinates = group[["pxl_col", "pxl_row"]].to_numpy(float)
        labels = np.full(len(group), "", dtype=object)
        overlap = np.zeros(len(group), bool)
        row = {"sample": sample, "accession": prefix, "tissue_hires_scalef": factor,
               "image_height": image.height, "image_width": image.width, "n_spots": len(group)}
        for category in ["normal", "cresent", "scarred"]:
            shapes = polygons(sample, category)
            inside = np.zeros(len(group), bool)
            for points in shapes:
                inside |= MplPath(points).contains_points(coordinates)
            overlap |= inside & (labels != "")
            labels[inside] = category
            row[f"n_{category}_polygons"] = len(shapes)
            row[f"n_{category}_spots"] = int(inside.sum())
        row["n_overlap_spots"] = int(overlap.sum())
        row["n_uniquely_annotated_spots"] = int(((labels != "") & ~overlap).sum())
        rows.append(row)
        if sample in QA_SAMPLES:
            cache[sample] = (image, factor, coordinates, labels)
    geometry = pd.DataFrame(rows)
    geometry.to_csv(OUT_T / "118a_anca_annotation_geometry.csv", index=False)

    FC.journal_style(base=6.4)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.8))
    colours = {"normal": "#2C7FB8", "cresent": "#D7301F", "scarred": "#7A0177"}
    for ax, sample in zip(axes.ravel(), QA_SAMPLES):
        image, factor, coordinates, labels = cache[sample]
        ax.imshow(image)
        for category, colour in colours.items():
            for points in polygons(sample, category):
                scaled = points * factor
                closed = np.vstack([scaled, scaled[0]])
                ax.plot(closed[:, 0], closed[:, 1], color=colour, lw=0.7, alpha=0.85)
        ax.scatter(coordinates[:, 0] * factor, coordinates[:, 1] * factor, s=0.3,
                   color="black", alpha=0.25, linewidths=0)
        ax.set_title(f"{sample}; blue=normal, red=crescent, purple=scar", fontsize=5.6)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.96, wspace=0.04, hspace=0.10)
    FC.save(fig, "118a_anca_annotation_geometry_qa", tight=False)
    print(geometry.to_string(index=False))
    print(f"Downloaded {len(manifest)} pinned annotation files; no clinical association computed")


if __name__ == "__main__":
    main()
