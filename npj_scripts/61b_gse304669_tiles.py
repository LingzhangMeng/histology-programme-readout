#!/usr/bin/env python3
"""
61b_gse304669_tiles.py — FOV-matched 224px tiles for the GSE304669 cohort (second human
external cohort: Visium CytAssist FFPE kidney-transplant biopsies).

Geometry (identical rule to 57b/60b — match the PHYSICAL field, not the pixel count):
  * KPMP training tile (GSE183456 full-res, spot_diameter_fullres 85.8079 px = 55 um):
    224 px at 0.641 um/px = 143.6 um field;
  * GSE304669 ships no full-res image — the `cytassist_image.tiff` is the raw 3000x3000
    CytAssist capture (its own frame; does NOT match the spot coordinates) and
    `aligned_tissue_image.jpg` does not correlate with the hires image (r ~ 0.05).
    The coordinate-consistent image is `tissue_hires_image.png` (verified: 0.78-0.93 of the
    spot centres land on tissue vs 0.22-0.35 at random), so tiles are cropped there using
    `pxl_*_in_fullres * tissue_hires_scalef` and resized to 224 (bicubic).
  * per-sample um/px of the hires image = 55 / (spot_diameter_fullres * tissue_hires_scalef)
    (~4.1-5.1 um/px — coarser than GSE250138's 3.57; the 57d blur control showed resolution
    costs <= 0.01 rho, so this is reported, not corrected).

Per sample:  tiles224_<prefix>.npy  shape (n_spots, 224, 224, 3) uint8
Index      :  Tables/61b_gse304669_tile_index.csv
Geometry   :  Tables/61b_gse304669_tile_geometry.csv   (crop px, um/px, on-tissue check)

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
GSE = f"{DATA}/GSE304669"
TILE_DIR = f"{GSE}/tiles"
SCORES = f"{OUT_T}/61a_gse304669_spot_scores.csv"

KPMP_UM_PER_PX = 55.0 / 85.8079376458751        # GSE183456 scalefactors
KPMP_TILE_UM = 224 * KPMP_UM_PER_PX             # 143.6 um
T = 224


def load_png_gz(path):
    return Image.open(io.BytesIO(gzip.open(path, "rb").read())).convert("RGB")


def load_scalefactors(prefix):
    return json.loads(gzip.open(os.path.join(GSE, prefix + "_scalefactors_json.json.gz"), "rt").read())


def process(prefix, df):
    sf = load_scalefactors(prefix)
    um_per_px = 55.0 / (sf["spot_diameter_fullres"] * sf["tissue_hires_scalef"])
    crop = KPMP_TILE_UM / um_per_px                                 # px in the hires image
    img = load_png_gz(os.path.join(GSE, prefix + "_tissue_hires_image.png.gz"))

    rows = (df.pxl_row.to_numpy() * sf["tissue_hires_scalef"]).astype(float)
    cols = (df.pxl_col.to_numpy() * sf["tissue_hires_scalef"]).astype(float)

    arr = np.asarray(img)
    c = int(round(crop))
    pad = c
    A = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    out = np.zeros((len(df), T, T, 3), np.uint8)
    half = crop / 2.0
    on_tissue = 0
    for i in range(len(df)):
        r0 = int(round(rows[i] - half)) + pad
        c0 = int(round(cols[i] - half)) + pad
        patch = A[r0:r0 + c, c0:c0 + c]
        cr, cc = int(round(rows[i])) + pad, int(round(cols[i])) + pad
        if A[cr, cc].min() < 235:                      # spot centre pixel (mapping check, cf. probe)
            on_tissue += 1
        out[i] = np.asarray(Image.fromarray(patch).resize((T, T), Image.BICUBIC))
    np.save(os.path.join(TILE_DIR, f"tiles224_{prefix}.npy"), out)
    print(f"[{prefix}] crop={crop:.1f}px  um/hires={um_per_px:.2f}  n={len(df)}  "
          f"on_tissue={on_tissue / len(df):.3f}", flush=True)
    return dict(accession=prefix, n=len(df), crop_px=round(crop, 2),
                um_per_px_hires=round(um_per_px, 3),
                fig_um=round(crop * um_per_px, 1),
                on_tissue_frac=round(on_tissue / len(df), 4))


def main():
    t0 = time.time()
    os.makedirs(TILE_DIR, exist_ok=True)
    sc = pd.read_csv(SCORES)
    prefixes = sorted(sc.accession.unique())

    from joblib import Parallel, delayed
    res = Parallel(n_jobs=4)(delayed(process)(p, sc[sc.accession == p].reset_index(drop=True))
                             for p in prefixes)

    idx = sc[["accession", "gsm", "sample", "donor", "condition", "barcode", "array_row",
              "array_col", "pxl_row", "pxl_col", "total_counts", "n_genes",
              "score_full", "score_full_resid"]].copy()
    idx["tile_row"] = idx.groupby("accession").cumcount()
    idx["tile_file"] = "tiles224_" + idx.accession + ".npy"
    idx.to_csv(f"{OUT_T}/61b_gse304669_tile_index.csv", index=False)

    geom = pd.DataFrame(res)
    geom.to_csv(f"{OUT_T}/61b_gse304669_tile_geometry.csv", index=False)
    print("\n" + geom.to_string(index=False))
    print(f"[done] {len(idx)} tiles, {len(prefixes)} samples, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
