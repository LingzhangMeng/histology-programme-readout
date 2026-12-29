#!/usr/bin/env python3
"""
101b_mouse_extension_tiles.py — resumable 143.6-µm H&E tiles for GSE323994/GSE233512.

Standard Visium hires PNG + scalefactors: µm/px = 55/(spot_diameter_fullres*tissue_hires_scalef),
spot coordinates are multiplied by tissue_hires_scalef, crops are edge-padded and bicubic-resized
to 224 px. The physical field matches the KPMP training tile. Existing per-sample arrays are reused.
Missing images or failed QC would be reported explicitly; all samples have deposited images.

Outputs: npj_obj/<cohort>/tiles/, npj_tables/101b_mouse_extension_tile_index.csv,
         101b_mouse_extension_tile_geometry.csv.
Env: /home/meng/envs/sidish_env/bin/python. Parallelism: two image workers.
"""
from __future__ import annotations

import gzip
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from config import DATASET, NPJ_OBJ, OUT_T

COHORTS = ["GSE323994", "GSE233512"]
T = 224
FIELD_UM = 224 * 55.0 / 85.8079376458751


def process(cohort, accession, spots):
    cohort_obj = Path(NPJ_OBJ) / cohort
    output = cohort_obj / "tiles" / f"tiles224_{accession}.npy"
    geometry_file = cohort_obj / "tiles" / f"geometry_{accession}.json"
    if output.exists() and geometry_file.exists():
        return json.loads(geometry_file.read_text())
    directory = Path(DATASET) / cohort
    with gzip.open(directory / f"{accession}_scalefactors_json.json.gz", "rt") as handle:
        scale = json.load(handle)
    with gzip.open(directory / f"{accession}_tissue_hires_image.png.gz", "rb") as handle:
        image = Image.open(io.BytesIO(handle.read())).convert("RGB")
    um_per_px = 55.0 / (scale["spot_diameter_fullres"] * scale["tissue_hires_scalef"])
    crop = FIELD_UM / um_per_px
    side = int(round(crop))
    rows = spots.pxl_row.to_numpy() * scale["tissue_hires_scalef"]
    cols = spots.pxl_col.to_numpy() * scale["tissue_hires_scalef"]
    array = np.asarray(image)
    height, width = array.shape[:2]
    tiles = np.empty((len(spots), T, T, 3), np.uint8)
    on_tissue = 0
    for i, (row, col) in enumerate(zip(rows, cols)):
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
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, tiles)
    geometry = dict(cohort=cohort, accession=accession, n=len(spots), image_height=height,
                    image_width=width, crop_px=side, um_per_px_hires=um_per_px,
                    field_um=FIELD_UM, on_tissue_frac=on_tissue / len(spots))
    geometry_file.write_text(json.dumps(geometry, indent=2))
    print(f"{cohort}/{accession}: {len(spots)} tiles, crop {side}px, "
          f"on-tissue {on_tissue / len(spots):.3f}", flush=True)
    return geometry


def main():
    start = time.time()
    jobs = []
    for cohort in COHORTS:
        scores = pd.read_csv(Path(OUT_T) / f"101a_{cohort.lower()}_spot_scores.csv")
        for accession, spots in scores.groupby("accession", sort=True):
            jobs.append((cohort, accession, spots.reset_index(drop=True)))
    from joblib import Parallel, delayed
    geometry = Parallel(n_jobs=2)(delayed(process)(*job) for job in jobs)
    index = []
    for cohort in COHORTS:
        scores = pd.read_csv(Path(OUT_T) / f"101a_{cohort.lower()}_spot_scores.csv")
        for accession, spots in scores.groupby("accession", sort=True):
            spots = spots.reset_index(drop=True)
            spots["tile_row"] = np.arange(len(spots))
            spots["tile_file"] = f"tiles224_{accession}.npy"
            index.append(spots)
    pd.concat(index, ignore_index=True).to_csv(
        Path(OUT_T) / "101b_mouse_extension_tile_index.csv", index=False)
    pd.DataFrame(geometry).to_csv(Path(OUT_T) / "101b_mouse_extension_tile_geometry.csv", index=False)
    print(f"Done: {len(geometry)} samples, {sum(g['n'] for g in geometry)} tiles, "
          f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
