#!/usr/bin/env python3
"""
83c_gse317226_tiles.py — FOV-matched 224-px tiles for the GSE317226 Visium HD pseudo-spots.

Geometry (identical rule to 57b/60b/61b/77b — match the PHYSICAL field, not the pixel count):
  * the KPMP training tile is 224 px at 0.641 um/px = 143.6 um field;
  * Visium HD ships `microns_per_pixel` (0.5037) directly, so the hires-image scale is
    `microns_per_pixel / tissue_hires_scalef` (the 77b formula 55 / (spot_diameter_fullres *
    tissue_hires_scalef) is wrong for HD because spot_diameter_fullres is an 8-um bin);
  * crop = 143.6 / um_per_px from `tissue_hires_image.png`, centred on the pseudo-spot centre
    (pxl_row/pxl_col * tissue_hires_scalef), then resized to 224 (bicubic).

Per section: tiles224_<prefix>.npy  (n_pseudospots, 224, 224, 3) uint8
Outputs (prefix 83c_):
  npj_tables/83c_gse317226_tile_index.csv
  npj_tables/83c_gse317226_tile_geometry.csv
Env : /home/meng/envs/spatial/bin/python (PIL). Seeds = 0.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE317226"
TILE_DIR = f"{OBJ}/GSE317226/tiles"
SCORES = f"{OUT_T}/83b_gse317226_pseudospot_scores.csv"

KPMP_UM_PER_PX = 55.0 / 85.8079376458751
KPMP_TILE_UM = 224 * KPMP_UM_PER_PX            # 143.6 um
T = 224


def load_png_gz(path):
    return Image.open(io.BytesIO(gzip.open(path, "rb").read())).convert("RGB")


def scalefactors(prefix):
    return json.loads(gzip.open(f"{GSE}/{prefix}_scalefactors_json.json.gz", "rt").read())


def process(prefix, df):
    sf = scalefactors(prefix)
    if "microns_per_pixel" in sf:
        um_per_px = sf["microns_per_pixel"] / sf["tissue_hires_scalef"]
    else:
        um_per_px = 55.0 / (sf["spot_diameter_fullres"] * sf["tissue_hires_scalef"])
    crop = KPMP_TILE_UM / um_per_px
    img = load_png_gz(f"{GSE}/{prefix}_tissue_hires_image.png.gz")
    arr = np.asarray(img)
    c = int(round(crop))
    A = np.pad(arr, ((c, c), (c, c), (0, 0)), mode="edge")
    rows = df.pxl_row.to_numpy(float) * sf["tissue_hires_scalef"]
    cols = df.pxl_col.to_numpy(float) * sf["tissue_hires_scalef"]
    out = np.zeros((len(df), T, T, 3), np.uint8)
    half = crop / 2.0
    on = 0
    for i in range(len(df)):
        r0 = int(round(rows[i] - half)) + c
        c0 = int(round(cols[i] - half)) + c
        patch = A[r0:r0 + c, c0:c0 + c]
        cr, cc = int(round(rows[i])) + c, int(round(cols[i])) + c
        if A[cr, cc].min() < 235:
            on += 1
        out[i] = np.asarray(Image.fromarray(patch).resize((T, T), Image.BICUBIC))
    np.save(os.path.join(TILE_DIR, f"tiles224_{prefix}.npy"), out)
    print(f"[{prefix}] hires {img.size} crop={crop:.1f}px um/px={um_per_px:.3f} n={len(df)} "
          f"on_tissue={on / len(df):.3f}", flush=True)
    return dict(accession=prefix, n=len(df), crop_px=round(crop, 2), um_per_px_hires=round(um_per_px, 3),
                fig_um=round(crop * um_per_px, 1), on_tissue_frac=round(on / len(df), 4))


def main():
    t0 = time.time()
    os.makedirs(TILE_DIR, exist_ok=True)
    sc = pd.read_csv(SCORES)
    prefixes = sorted(sc.accession.unique())
    from joblib import Parallel, delayed
    geom = Parallel(n_jobs=4)(delayed(process)(p, sc[sc.accession == p].reset_index(drop=True))
                              for p in prefixes)
    idx = sc[["accession", "gsm", "sample", "donor", "condition", "barcode", "array_row",
              "array_col", "pxl_row", "pxl_col", "total_counts", "n_genes",
              "score_full", "score_full_resid"]].copy()
    idx["tile_row"] = idx.groupby("accession").cumcount()
    idx["tile_file"] = "tiles224_" + idx.accession + ".npy"
    idx.to_csv(f"{OUT_T}/83c_gse317226_tile_index.csv", index=False)
    g = pd.DataFrame(geom)
    g.to_csv(f"{OUT_T}/83c_gse317226_tile_geometry.csv", index=False)
    print("\n" + g.to_string(index=False))
    print(f"[done] {len(idx)} tiles, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
