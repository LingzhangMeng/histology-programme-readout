#!/usr/bin/env python3
"""
109b_gse333529_tiles.py — FOV-matched 224-px H&E tiles for four LN Visium samples.

Uses full-resolution spot centres converted by tissue_hires_scalef and spot_diameter_fullres. Physical
field=143.576 um, edge padding and bicubic resizing match the frozen pipeline. Outputs tile index,
geometry, per-sample arrays and a PDF/JPEG QA sheet. Env: spatial/sidish Python; two image workers.
"""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import fig_common as FC
from config import DATASET, NPJ_OBJ, NPJ_TABLES, SEED

GSE = Path(DATASET) / "GSE333529"
OBJ = Path(NPJ_OBJ) / "GSE333529"
TILES = OBJ / "tiles"
OUT_T = Path(NPJ_TABLES)
FIELD_UM = 224 * (55.0 / 85.8079376458751)
T = 224


def process(prefix, spots):
    scale = json.loads(gzip.open(GSE / f"{prefix}_scalefactors_json.json.gz", "rt").read())
    image_path = GSE / f"{prefix}_tissue_hires_image.png.gz"
    with gzip.open(image_path, "rb") as handle:
        image = Image.open(io.BytesIO(handle.read())).convert("RGB")
    array = np.asarray(image)
    factor = scale["tissue_hires_scalef"]
    crop = scale["spot_diameter_fullres"] * FIELD_UM / 55.0 * factor
    side = max(4, int(round(crop)))
    height, width = array.shape[:2]
    tiles = np.empty((len(spots), T, T, 3), np.uint8)
    on_tissue = 0
    coords = spots[["pxl_row", "pxl_col"]].to_numpy(float) * factor
    for i, (row, col) in enumerate(coords):
        rr, cc = int(round(row)), int(round(col))
        r0, c0 = rr - side // 2, cc - side // 2
        r1, c1 = r0 + side, c0 + side
        patch = array[max(0, r0):min(height, r1), max(0, c0):min(width, c1)]
        pads = ((max(0, -r0), max(0, r1 - height)), (max(0, -c0), max(0, c1 - width)), (0, 0))
        if any(a or b for a, b in pads):
            patch = np.pad(patch, pads, mode="edge")
        tiles[i] = np.asarray(Image.fromarray(patch).resize((T, T), Image.BICUBIC))
        if 0 <= rr < height and 0 <= cc < width and array[rr, cc].min() < 235:
            on_tissue += 1
    TILES.mkdir(parents=True, exist_ok=True)
    np.save(TILES / f"tiles224_{prefix}.npy", tiles)
    sample = spots["sample"].iloc[0]
    geometry = dict(accession=prefix, sample=sample, donor=sample, n=len(spots),
                    image_height=height, image_width=width,
                    spot_diameter_fullres=scale["spot_diameter_fullres"],
                    tissue_hires_scalef=factor, crop_px=side, crop_px_unrounded=crop,
                    field_um=FIELD_UM, on_tissue_frac=on_tissue / len(spots))
    print(f"{prefix}: image={width}x{height}, tiles={len(spots)}, crop={side}px, "
          f"on-tissue={geometry['on_tissue_frac']:.3f}", flush=True)
    return geometry


def qa_sheet(index):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(4, 6, figsize=(7.2, 5.2))
    for row, (prefix, group) in enumerate(index.groupby("accession", sort=True)):
        selected = group.iloc[rng.choice(len(group), 6, replace=len(group) < 6)]
        tiles = np.load(TILES / f"tiles224_{prefix}.npy")
        for col, record in enumerate(selected.itertuples()):
            ax = axes[row, col]
            ax.imshow(tiles[record.tile_row])
            ax.set_title(f"{record.sample} · {record.barcode[:8]}", fontsize=4.5, pad=1)
            ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.96, wspace=0.04, hspace=0.16)
    FC.save(fig, "109b_gse333529_tile_qa", tight=False)


def main():
    scores = pd.read_csv(OUT_T / "109a_gse333529_spot_scores.csv")
    prefixes = sorted(scores.accession.unique())
    from joblib import Parallel, delayed
    geometry = Parallel(n_jobs=2)(delayed(process)(p, scores[scores.accession == p].reset_index(drop=True))
                                  for p in prefixes)
    parts = []
    for prefix in prefixes:
        part = scores[scores.accession == prefix].copy().reset_index(drop=True)
        part["tile_row"] = np.arange(len(part))
        part["tile_file"] = f"tiles224_{prefix}.npy"
        parts.append(part)
    index = pd.concat(parts, ignore_index=True)
    index.to_csv(OUT_T / "109b_gse333529_tile_index.csv", index=False)
    pd.DataFrame(geometry).to_csv(OUT_T / "109b_gse333529_tile_geometry.csv", index=False)
    qa_sheet(index)
    print(f"Done: {len(index)} tiles across {len(prefixes)} patients")


if __name__ == "__main__":
    main()
