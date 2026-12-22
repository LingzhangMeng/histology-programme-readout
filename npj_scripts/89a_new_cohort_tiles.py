#!/usr/bin/env python3
"""
89a_new_cohort_tiles.py — FOV-matched 224 px tiles for the four new coordinate-bearing cohorts
(GSE273978, GSE308511, GSE206306, GSE300895).

Geometry rule (identical to 57b/60b/61b/77b — match the PHYSICAL field, not the pixel count):
  * the KPMP training tile is 224 px at 0.641 um/px = 143.6 um field
    (GSE183456 spot_diameter_fullres 85.8079 px = 55 um);
  * each deposit ships a hires image + `tissue_hires_scalef`, so
        um_per_px_hires = 55 / (spot_diameter_fullres * tissue_hires_scalef)
    (GSE300895 is Visium HD and states `microns_per_pixel` directly ->
     um_per_px_hires = microns_per_pixel / tissue_hires_scalef);
  * crop = 143.6 um / um_per_px_hires, centred on pxl_*_in_fullres * tissue_hires_scalef,
    edge-padded, then bicubic-resized to 224 px;
  * spot-centre pixel darkness is recorded as the on-tissue mapping check.

Cohort registry (image source + scalefactors differ per deposit — recorded, not implicit):
  GSE273978  <GSM>_<No13>_tissue_hires_image.png.gz           (mouse Visium)
  GSE308511  <GSM>_<sample>_tissue_hires_image.png.gz        (mouse Visium)
  GSE206306  extracted/<unit>/outs/spatial/tissue_hires_image.png  (human Visium, 2 layouts)
  GSE300895  <GSM>_<sample>_tissue_hires_image.png.gz        (human Visium HD, 2 um bins)

GSE200115 is NOT here: its Visium h5 ships no tissue positions (recorded in 88e) -> no tiles.

Outputs (prefix 89a_):
  npj_obj/<cohort>/tiles/tiles224_<unit>.npy      (n_spots, 224, 224, 3) uint8
  npj_tables/89a_new_cohorts_tile_index.csv
  npj_tables/89a_new_cohorts_tile_geometry.csv
Env : /home/meng/envs/sidish_env/bin/python (PIL). Seeds = 0.
Parallelism: joblib over units (4 workers).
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
KPMP_UM_PER_PX = 55.0 / 85.8079376458751          # GSE183456 scalefactors
KPMP_TILE_UM = 224 * KPMP_UM_PER_PX               # 143.6 um
T = 224

SCORES = {
    "GSE273978": f"{OUT_T}/88a_gse273978_spot_scores.csv",
    "GSE308511": f"{OUT_T}/88b_gse308511_spot_scores.csv",
    "GSE206306": f"{OUT_T}/88c_gse206306_spot_scores.csv",
    "GSE300895": f"{OUT_T}/88d_gse300895_pseudospot_scores.csv",
}


def load_png_gz(path):
    return Image.open(io.BytesIO(gzip.open(path, "rb").read())).convert("RGB")


def cohort_assets(cohort, unit):
    """-> (hires image PIL, scalefactors dict, crop um-per-px source key)."""
    if cohort == "GSE273978":
        d = f"{DATA}/GSE273978"
        sf = json.loads(gzip.open(f"{d}/{unit}_scalefactors_json.json.gz", "rt").read())
        return load_png_gz(f"{d}/{unit}_tissue_hires_image.png.gz"), sf
    if cohort == "GSE308511":
        d = f"{DATA}/GSE308511"
        sf = json.loads(gzip.open(f"{d}/{unit}_scalefactors_json.json.gz", "rt").read())
        return load_png_gz(f"{d}/{unit}_tissue_hires_image.png.gz"), sf
    if cohort == "GSE300895":
        d = f"{DATA}/GSE300895"
        sf = json.loads(gzip.open(f"{d}/{unit}_scalefactors_json.json.gz", "rt").read())
        return load_png_gz(f"{d}/{unit}_tissue_hires_image.png.gz"), sf
    if cohort == "GSE206306":
        base = None
        ext = f"{DATA}/GSE206306/extracted/{unit}"
        for cand in (os.path.join(ext, "outs"), ext):
            if os.path.isfile(os.path.join(cand, "spatial", "tissue_hires_image.png")):
                base = cand
                break
        assert base is not None, f"GSE206306/{unit}: no spatial/ dir"
        sf = json.load(open(os.path.join(base, "spatial", "scalefactors_json.json")))
        return Image.open(os.path.join(base, "spatial", "tissue_hires_image.png")).convert("RGB"), sf
    raise KeyError(cohort)


def um_per_px_hires(sf):
    if "microns_per_pixel" in sf:                       # Visium HD states the scale directly
        return sf["microns_per_pixel"] / sf["tissue_hires_scalef"]
    return 55.0 / (sf["spot_diameter_fullres"] * sf["tissue_hires_scalef"])


def process(cohort, unit, df):
    img, sf = cohort_assets(cohort, unit)
    um = um_per_px_hires(sf)
    crop = KPMP_TILE_UM / um
    sc = sf["tissue_hires_scalef"]
    rows = df.pxl_row.to_numpy() * sc
    cols = df.pxl_col.to_numpy() * sc

    arr = np.asarray(img)
    H, W = arr.shape[:2]
    c = int(min(max(int(round(crop)), 8), min(H, W)))
    pad = c
    A = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    A = np.pad(A, ((0, c), (0, c), (0, 0)), mode="edge")      # room for the clip below
    out = np.zeros((len(df), T, T, 3), np.uint8)
    half = crop / 2.0
    on_tissue = 0
    for i in range(len(df)):
        r0 = int(round(rows[i] - half)) + pad
        c0 = int(round(cols[i] - half)) + pad
        r0 = min(max(r0, 0), A.shape[0] - c)
        c0 = min(max(c0, 0), A.shape[1] - c)
        patch = A[r0:r0 + c, c0:c0 + c]
        rr = int(round(rows[i]))
        cxx = int(round(cols[i]))
        if 0 <= rr < H and 0 <= cxx < W and arr[rr, cxx].min() < 235:
            on_tissue += 1
        out[i] = np.asarray(Image.fromarray(patch).resize((T, T), Image.BICUBIC))

    tile_dir = f"{OBJ}/{cohort}/tiles"
    os.makedirs(tile_dir, exist_ok=True)
    np.save(f"{tile_dir}/tiles224_{unit}.npy", out)
    print(f"[{cohort}/{unit}] hires={img.size} crop={crop:.1f}px um/hires={um:.2f} n={len(df)} "
          f"on_tissue={on_tissue / len(df):.3f}", flush=True)
    return dict(cohort=cohort, accession=unit, n=len(df), crop_px=round(crop, 2),
                um_per_px_hires=round(um, 3), fig_um=round(crop * um, 1),
                on_tissue_frac=round(on_tissue / len(df), 4))


def main():
    t0 = time.time()
    jobs, idx_parts = [], []
    for cohort, path in SCORES.items():
        sc = pd.read_csv(path)
        for unit, df in sc.groupby("accession", sort=True):
            jobs.append((cohort, unit, df.reset_index(drop=True)))
            part = df[["accession", "gsm", "sample", "donor", "barcode",
                       "array_row", "array_col", "pxl_row", "pxl_col", "total_counts",
                       "n_genes", "score_full", "score_full_resid"]].copy()
            part.insert(0, "cohort", cohort)
            part["condition"] = df["condition"] if "condition" in df else df["disease"]
            part["tile_row"] = np.arange(len(df))
            part["tile_file"] = f"tiles224_{unit}.npy"
            idx_parts.append(part)
    print(f"[in] {len(jobs)} units across {len(SCORES)} cohorts", flush=True)

    from joblib import Parallel, delayed
    geom = pd.DataFrame(Parallel(n_jobs=4)(
        delayed(process)(c, u, d) for c, u, d in jobs))

    idx = pd.concat(idx_parts, ignore_index=True)
    idx.to_csv(f"{OUT_T}/89a_new_cohorts_tile_index.csv", index=False)
    geom.to_csv(f"{OUT_T}/89a_new_cohorts_tile_geometry.csv", index=False)
    print("\n" + geom.to_string(index=False))
    print(f"[done] {len(idx)} tiles from {len(geom)} units, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
