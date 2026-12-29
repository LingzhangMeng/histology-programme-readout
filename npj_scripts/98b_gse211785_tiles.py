#!/usr/bin/env python3
"""
98b_gse211785_tiles.py — resumable full-resolution H&E tiles for GSE211785.

The deposit's JSON `oligo` records provide all 4,992 array coordinates, full-resolution x/y centres
and spot diameter. Barcode mapping uses the standard Visium map in GSE307817/GSM9231917, which
covers every scored GSE211785 barcode. TIFF and JSON files are paired by normalised Visium serial
number + capture area; HK donor identity comes from the TIFF filename and verified ST metadata.
TIFF-native imageX/imageY centres are used; the supplied transform scales raw spot diameter into
TIFF pixels. Crop size is scaled spot diameter * 143.6/55, edge-padded and resized to 224 px. Samples
without a TIFF are logged, never silently dropped. Existing per-sample tiles are reused.

Outputs: npj_obj/GSE211785/tiles/, npj_tables/98b_gse211785_tile_index.csv,
         98b_gse211785_tile_geometry.csv, 98b_gse211785_missing_images.csv.
Env: /home/meng/envs/sidish_env/bin/python (tifffile, PIL).
Parallelism: two image workers; each worker processes one full-resolution image at a time.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from config import DATASET, NPJ_OBJ, OUT_T

GSE = Path(DATASET) / "GSE211785"
OBJ = Path(NPJ_OBJ) / "GSE211785"
TILES = OBJ / "tiles"
REFERENCE = Path(DATASET) / "GSE307817/extracted/GSM9231917_V10S15-103_XY01_IU-21-015F_tissue_positions.csv.gz"
T = 224
FIELD_UM = 224 * (55.0 / 85.8079376458751)


def serial(value):
    match = re.search(r"(V\d+[A-Z]\d+)[-_](\d+)", value)
    if not match:
        raise ValueError(value)
    return f"{match.group(1)}-{int(match.group(2)):03d}"


def area(value):
    match = re.search(r"[_-]([A-D]1)(?:[_-])", value)
    if not match:
        raise ValueError(value)
    return match.group(1)


def read_json(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def reference_map():
    ref = pd.read_csv(REFERENCE)
    if "barcode" not in ref.columns:
        ref.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    assert len(ref) == 4992
    assert not ref.duplicated(["array_row", "array_col"]).any()
    assert not ref.barcode.duplicated().any()
    return ref[["barcode", "array_row", "array_col"]]


def process(sample, spots, image, coordinates, ref):
    output = TILES / f"tiles224_{sample}.npy"
    geometry_file = TILES / f"geometry_{sample}.json"
    if output.exists() and geometry_file.exists():
        return json.loads(geometry_file.read_text())
    oligo = pd.DataFrame(coordinates["oligo"])
    assert len(oligo) == 4992 and oligo["dia"].nunique() == 1
    oligo = oligo.rename(columns={"row": "array_row", "col": "array_col",
                                  "imageX": "pxl_col", "imageY": "pxl_row"})
    merged = spots.merge(ref, on="barcode", how="left", validate="one_to_one")
    assert not merged.array_row.isna().any()
    merged = merged.merge(oligo[["array_row", "array_col", "pxl_row", "pxl_col", "dia"]],
                          on=["array_row", "array_col"], how="left", validate="one_to_one")
    assert len(merged) == len(spots) and not merged.pxl_row.isna().any()
    transform = np.asarray(coordinates["transform"], dtype=float)
    transform_scale = float(np.sqrt(abs(np.linalg.det(transform[:2, :2]))))
    mapped = oligo[["x", "y"]].to_numpy() @ transform[:2, :2].T + transform[:2, 2]
    mapping_error = np.abs(mapped - oligo[["pxl_col", "pxl_row"]].to_numpy()).max()
    assert mapping_error < 0.2
    raw_diameter = float(oligo.dia.iloc[0])
    image_diameter = raw_diameter * transform_scale
    crop = image_diameter * FIELD_UM / 55.0
    side = int(round(crop))
    with gzip.open(image, "rb") as handle:
        array = tifffile.imread(io.BytesIO(handle.read()))
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    array = array[:, :, :3]
    height, width = array.shape[:2]
    tiles = np.empty((len(merged), T, T, 3), np.uint8)
    on_tissue = 0
    for i, (row, col) in enumerate(merged[["pxl_row", "pxl_col"]].to_numpy(float)):
        r0, c0 = int(round(row)) - side // 2, int(round(col)) - side // 2
        r1, c1 = r0 + side, c0 + side
        patch = array[max(0, r0):min(height, r1), max(0, c0):min(width, c1)]
        pads = ((max(0, -r0), max(0, r1 - height)),
                (max(0, -c0), max(0, c1 - width)), (0, 0))
        if any(a or b for a, b in pads):
            patch = np.pad(patch, pads, mode="edge")
        tiles[i] = np.asarray(Image.fromarray(patch).resize((T, T), Image.BICUBIC))
        rr, cc = int(round(row)), int(round(col))
        if 0 <= rr < height and 0 <= cc < width and array[rr, cc].min() < 235:
            on_tissue += 1
    np.save(output, tiles)
    geometry = dict(accession=sample, sample=sample, donor=sample.replace("_ST", ""),
                    image=image.name, serial=serial(image.name), capture_area=area(image.name),
                    n=len(merged), image_height=height, image_width=width,
                    raw_spot_diameter=raw_diameter, transform_scale=transform_scale,
                    spot_diameter_fullres=image_diameter, transform_max_abs_error=float(mapping_error),
                    crop_px=side, field_um=FIELD_UM, on_tissue_frac=on_tissue / len(merged))
    geometry_file.write_text(json.dumps(geometry, indent=2))
    print(f"{sample}: image {height}x{width}, {len(merged)} tiles, crop {side}px, "
          f"on-tissue {on_tissue / len(merged):.3f}", flush=True)
    return geometry


def main():
    start = time.time()
    TILES.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(Path(OUT_T) / "98a_gse211785_spot_scores.csv")
    ref = reference_map()
    assert set(scores.barcode).issubset(set(ref.barcode))
    json_records = {}
    for path in GSE.glob("*.json.gz"):
        record = read_json(path)
        key = serial(record["serialNumber"]), record["area"]
        assert key not in json_records
        json_records[key] = record
    jobs = []
    for image in sorted(GSE.glob("*.tif.gz")):
        donor = re.search(r"HK\d+", image.name).group(0)
        sample = donor + "_ST"
        key = serial(image.name), area(image.name)
        assert key in json_records, f"No JSON for {image.name}"
        selected = scores[scores["sample"] == sample].reset_index(drop=True)
        assert len(selected) >= 100, f"No sufficient scores for {sample}"
        jobs.append((sample, selected, image, json_records[key], ref))
    missing = sorted(set(scores["sample"]) - {job[0] for job in jobs})
    pd.DataFrame({"sample": missing, "donor": [x.replace("_ST", "") for x in missing],
                  "reason": "No matching full-resolution H&E TIFF currently present in the deposit"}
                 ).to_csv(Path(OUT_T) / "98b_gse211785_missing_images.csv", index=False)
    print(f"Available image jobs: {len(jobs)}; missing: {missing}", flush=True)

    from joblib import Parallel, delayed
    geometry = Parallel(n_jobs=2)(delayed(process)(*job) for job in jobs)
    index_parts = []
    for sample, _, image, _, _ in jobs:
        part = scores[scores["sample"] == sample].copy().reset_index(drop=True)
        oligo = pd.DataFrame(json_records[(serial(image.name), area(image.name))]["oligo"])
        oligo = oligo.rename(columns={"row": "array_row", "col": "array_col",
                                      "imageX": "pxl_col", "imageY": "pxl_row"})
        part = part.merge(ref, on="barcode", validate="one_to_one").merge(
            oligo[["array_row", "array_col", "pxl_row", "pxl_col"]],
            on=["array_row", "array_col"], validate="one_to_one")
        part["tile_row"] = np.arange(len(part))
        part["tile_file"] = f"tiles224_{sample}.npy"
        index_parts.append(part)
    pd.concat(index_parts, ignore_index=True).to_csv(
        Path(OUT_T) / "98b_gse211785_tile_index.csv", index=False)
    pd.DataFrame(geometry).to_csv(Path(OUT_T) / "98b_gse211785_tile_geometry.csv", index=False)
    print(f"Done: {len(geometry)} image-paired samples in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
