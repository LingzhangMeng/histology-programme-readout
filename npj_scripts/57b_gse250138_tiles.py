#!/usr/bin/env python3
"""
57b_gse250138_tiles.py — FOV-matched 224px tiles for the GSE250138 external-validation cohort.

The GSE250138 deposit ships only the *hires* histology image (1949x2000 px, ~3.57 um/px),
whereas the KPMP training tiles are 224 px at 0.641 um/px (= 143.6 um field).
To feed the same encoder, crop the SAME physical field from the GSE250138 hires image
(143.6 um / 3.57 = ~40 px) and resize to 224 (bicubic).

Per sample:  tiles224_<sample>.npy  shape (n_spots, 224, 224, 3) uint8
Index      :  Tables/57b_gse250138_tile_index.csv

Env : /home/meng/envs/sidish_env/bin/python (PIL). Seeds = 0.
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
from config import BASE, DATA  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE250138"
TILE_DIR = f"{GSE}/tiles"
SCORES = f"{OUT_T}/57a_gse250138_spot_scores.csv"

# KPMP training tile geometry (from GSE183456 scalefactors: spot_diameter_fullres 85.8079 px = 55 um)
KPMP_UM_PER_PX = 55.0 / 85.8079376458751
KPMP_TILE_UM = 224 * KPMP_UM_PER_PX            # 143.6 um
T = 224


def load_png_gz(path):
    return Image.open(io.BytesIO(gzip.open(path, "rb").read())).convert("RGB")


def load_scalefactors(prefix):
    return json.loads(gzip.open(os.path.join(GSE, prefix + "_scalefactors_json.json.gz"), "rt").read())


def process(prefix, df):
    sf = load_scalefactors(prefix)
    um_per_hires = 55.0 / (sf["spot_diameter_fullres"] * sf["tissue_hires_scalef"])
    crop = KPMP_TILE_UM / um_per_hires                       # px in the hires image
    img = load_png_gz(os.path.join(GSE, prefix + "_tissue_hires_image.png.gz"))
    W, H = img.size

    rows = (df.pxl_row.to_numpy() * sf["tissue_hires_scalef"]).astype(float)
    cols = (df.pxl_col.to_numpy() * sf["tissue_hires_scalef"]).astype(float)

    arr = np.asarray(img)
    c = int(round(crop))
    pad = c
    A = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    out = np.zeros((len(df), T, T, 3), np.uint8)
    half = crop / 2.0
    for i in range(len(df)):
        r0 = int(round(rows[i] - half)) + pad
        c0 = int(round(cols[i] - half)) + pad
        patch = A[r0:r0 + c, c0:c0 + c]
        out[i] = np.asarray(Image.fromarray(patch).resize((T, T), Image.BICUBIC))
    np.save(os.path.join(TILE_DIR, f"tiles224_{prefix}.npy"), out)
    print(f"[{prefix}] crop={crop:.1f}px  um/hires={um_per_hires:.2f}  n={len(df)}", flush=True)
    return len(df), crop, um_per_hires


def main():
    t0 = time.time()
    os.makedirs(TILE_DIR, exist_ok=True)
    sc = pd.read_csv(SCORES)
    prefixes = sorted(sc.accession.unique())

    from joblib import Parallel, delayed
    res = Parallel(n_jobs=8)(delayed(process)(p, sc[sc.accession == p].reset_index(drop=True))
                             for p in prefixes)

    idx = sc[["accession", "gsm", "sample", "barcode", "array_row", "array_col", "pxl_row", "pxl_col",
              "total_counts", "n_genes", "score_full", "score_full_resid"]].copy()
    idx["tile_row"] = idx.groupby("accession").cumcount()
    idx["tile_file"] = "tiles224_" + idx.accession + ".npy"
    idx.to_csv(f"{OUT_T}/57b_gse250138_tile_index.csv", index=False)

    df = pd.DataFrame(res, columns=["n", "crop_px", "um_per_hires"])
    print("\n[crop px] median %.1f (range %.1f-%.1f) | um/hires median %.2f" %
          (df.crop_px.median(), df.crop_px.min(), df.crop_px.max(), df.um_per_hires.median()))
    print(f"[done] {len(idx)} tiles, {len(prefixes)} samples, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
