#!/usr/bin/env python3
"""
56b_kpmp_tiles.py — spot-centred H&E tiles for the KPMP Visium slides (GSE183456).

For each of the 23 slides (56a spot table) the full-resolution histology TIFF
(11293 x 10470 RGB, uint8; spot diameter 85.8 px) is read once and a
TILE x TILE window centred on every spot's pxl_row / pxl_col is cropped.
One .npy per slide: 0_Dataset/GSE183456/tiles/tiles224_<GSM>.npy
      shape (n_spots, 224, 224, 3) uint8, with the spot order of 56a.
A small index CSV maps npy row -> (gsm, barcode, score).

Outputs (prefix 56b_):
  Tables/56b_kpmp_tile_index.csv
  <DATA>/GSE183456/tiles/tiles224_<GSM>.npy
Env : /home/meng/envs/sidish_env/bin/python (tifffile). Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import tifffile

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
KPMP = f"{DATA}/GSE183456"
HIST = f"{KPMP}/histology"
TILE_DIR = f"{KPMP}/tiles"
SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"

T = 224                 # tile side in full-resolution pixels (spot diameter 85.8 px -> 2.6 spots)
HALF = T // 2


def crop_spot(arr, r, c, t=T):
    """Crop a t x t window centred on (r, c); pad with edge values when out of bounds."""
    H, W = arr.shape[0], arr.shape[1]
    r0, c0 = int(round(r)) - t // 2, int(round(c)) - t // 2
    r1, c1 = r0 + t, c0 + t
    pad_top = max(0, -r0)
    pad_left = max(0, -c0)
    pad_bot = max(0, r1 - H)
    pad_right = max(0, c1 - W)
    sub = arr[max(0, r0):min(H, r1), max(0, c0):min(W, c1)]
    if pad_top or pad_left or pad_bot or pad_right:
        sub = np.pad(sub, ((pad_top, pad_bot), (pad_left, pad_right), (0, 0)), mode="edge")
    return sub


def process(gsm, spots):
    tif = os.path.join(HIST, f"{gsm}.tif")
    if not os.path.exists(tif):
        cand = [f for f in os.listdir(HIST) if f.startswith(gsm) and f.endswith(".tif")]
        if not cand:
            print(f"[{gsm}] no TIFF — skip", flush=True)
            return None
        tif = os.path.join(HIST, cand[0])
    arr = tifffile.imread(tif)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    out = np.empty((len(spots), T, T, 3), np.uint8)
    for i, (r, c) in enumerate(spots[["pxl_row", "pxl_col"]].to_numpy(float)):
        out[i] = crop_spot(arr, r, c)
    np.save(os.path.join(TILE_DIR, f"tiles{T}_{gsm}.npy"), out)
    print(f"[{gsm}] {arr.shape} -> {out.shape}  mean RGB {out.mean(axis=(0,1,2)).round(1)}", flush=True)
    return gsm, len(spots)


def main():
    t0 = time.time()
    os.makedirs(TILE_DIR, exist_ok=True)

    sc = pd.read_csv(SCORES)
    print(f"[in] {len(sc)} spots, {sc.gsm.nunique()} slides", flush=True)

    # make sure the TIFF for every slide exists (gunzip -k was run before this script)
    gsms = sorted(sc.gsm.unique())
    tifs = [f for f in os.listdir(HIST) if f.endswith(".tif")]
    missing = [g for g in gsms if not any(f.startswith(g) for f in tifs)]
    if missing:
        raise SystemExit(f"missing TIFFs for {missing} — gunzip the .tif.gz first")

    from joblib import Parallel, delayed
    res = Parallel(n_jobs=min(16, len(gsms)))(
        delayed(process)(g, sc[sc.gsm == g].reset_index(drop=True)) for g in gsms)
    res = [r for r in res if r]

    # index: npy row -> spot, in the exact 56a order
    idx = sc[["gsm", "barcode", "disease", "pxl_row", "pxl_col", "total_counts",
              "n_genes", "score_full", "score_full_resid"]].copy()
    idx["tile_row"] = idx.groupby("gsm").cumcount()
    idx["tile_file"] = "tiles224_" + idx.gsm + ".npy"
    idx.to_csv(f"{OUT_T}/56b_kpmp_tile_index.csv", index=False)

    print(f"\n[done] {len(res)} slides, {len(idx)} tiles, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
