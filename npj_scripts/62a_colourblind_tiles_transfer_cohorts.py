#!/usr/bin/env python3
"""
62a_colourblind_tiles_transfer_cohorts.py — colour-blind input tiles for the TRANSFER cohorts.

The within-KPMP colour-blind probe (59a/59b) left one question open: does a colour-blind input
also make the readout TRANSFER across cohorts? Colour is the largest measured cross-cohort shift
(`61d`: per-slide |d| 0.94-2.59, AUC >= 0.97) and the KPMP model is colour-weighted (colour alone
0.384 vs Phikon 0.499, while in GSE250138 colour is only 0.202 vs 0.591).

This script builds the SAME colour-blind tile variants (59a recipe) for the three transfer cohorts
(GSE250138, GSE304669, GSE322686) so that 62b can re-run the identical zero-shot protocol on them:

  h    haematoxylin channel, rendered with the FROZEN KPMP global map (Tables/59a_h_scaling.json)
       — the primary arm: identical transform, no re-fitting, intensities comparable to KPMP
  hq   haematoxylin channel, rendered with the cohort's OWN 0.1-99.9 percentile map
       — sensitivity arm: does re-mapping the H range ("stain standardisation in H space") repair?
  g    luminance mean(RGB) of the raw tiles — control, no hue, keeps every stain intensity

Definition (identical to 59a): H = skimage `rgb2hed` channel 0 at every pixel; rendered as an
INVERTED greyscale through ONE global linear map, 255-(H-lo)/(hi-lo)*255 (nuclei dark).

Outputs (prefix 62a_):
  Tables/62a_cohort_h_percentiles.csv     per-cohort H percentiles + clip fraction vs the frozen map
  Tables/62a_h_slide_stats_transfer.csv   per-slide H / luminance QC stats
  <DATA>/<COHORT>/tiles_h/tiles224{h,hq,g}_<name>.npy   (n, 224, 224) uint8
Env : /home/meng/envs/spatial/bin/python (skimage 0.26). Seeds = 0.
Parallelism: slides in parallel (joblib, N_JOBS = 12); rgb2hed is CPU-bound.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.color import rgb2hed

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
SCALING = f"{OUT_T}/59a_h_scaling.json"

CHUNK = 256             # tiles per rgb2hed chunk (memory: 256x224x224 float32 ~ 150 MB)
N_JOBS = 12
SUB_PER_SLIDE = 40      # tiles per slide sampled for the cohort H percentile estimate

# cohort -> (dir, tile-index table)
COHORTS = {
    "GSE250138": (f"{OBJ}/GSE250138", f"{OUT_T}/57b_gse250138_tile_index.csv"),
    "GSE304669": (f"{OBJ}/GSE304669", f"{OUT_T}/61b_gse304669_tile_index.csv"),
    "GSE322686": (f"{OBJ}/GSE322686", f"{OUT_T}/60b_gse322686_tile_index.csv"),
}


def h_channel(u8):
    """uint8 (n, 224, 224, 3) -> float32 haematoxylin concentration (n, 224, 224)."""
    out = np.empty(u8.shape[:3], np.float32)
    for i in range(0, u8.shape[0], CHUNK):
        a = u8[i:i + CHUNK].astype(np.float32) / 255.0
        out[i:i + CHUNK] = rgb2hed(a)[..., 0]
    return out


def render(h, lo, hi):
    """H concentration -> inverted greyscale uint8 (nuclei dark), one global linear map."""
    g = 255.0 - (np.clip(h, lo, hi) - lo) / (hi - lo) * 255.0
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def cohort_percentiles(files):
    """Pooled H percentiles from a fixed per-slide subsample of one cohort."""
    rng = np.random.default_rng(SEED)
    vals = []
    for fp in files:
        arr = np.load(fp, mmap_mode="r")
        sel = np.sort(rng.choice(len(arr), size=min(SUB_PER_SLIDE, len(arr)), replace=False))
        h = h_channel(np.array(arr[sel]))
        vals.append(h.ravel()[::11].copy())
    v = np.concatenate(vals)
    lo, hi = np.percentile(v, [0.1, 99.9])
    return float(lo), float(hi), float(v.mean()), float(v.std())


def process_slide(fp, out_dir, frozen, own):
    """One slide: render the h / hq / g variants and return its H/luminance QC stats."""
    raw = np.load(fp, mmap_mode="r")
    n, T = raw.shape[0], raw.shape[1]
    name = os.path.basename(fp).replace("tiles224_", "")

    lo_f, hi_f = frozen
    lo_q, hi_q = own
    out = {k: np.empty((n, T, T), np.uint8) for k in ("h", "hq", "g")}

    s = ss = clip_lo = clip_hi = 0.0
    cnt = 0
    for i in range(0, n, CHUNK):
        u8 = np.array(raw[i:i + CHUNK])
        h = h_channel(u8)
        out["h"][i:i + CHUNK] = render(h, lo_f, hi_f)
        out["hq"][i:i + CHUNK] = render(h, lo_q, hi_q)
        out["g"][i:i + CHUNK] = np.rint(u8.astype(np.float32).mean(3)).astype(np.uint8)
        s += float(h.sum())
        ss += float((h ** 2).sum())
        clip_lo += float((h < lo_f).sum())
        clip_hi += float((h > hi_f).sum())
        cnt += h.size

    for k, arr in out.items():
        np.save(os.path.join(out_dir, f"tiles224{k}_{name}"), arr)

    mu_s = s / cnt
    stats = dict(name=name, n_tiles=int(n), h_mean=round(mu_s, 4),
                 h_sd=round(float(np.sqrt(max(ss / cnt - mu_s ** 2, 1e-8))), 4),
                 gray_mean=round(float(out["g"].mean()), 2),
                 h_pixel_mean=round(float(out["h"].mean()), 2),
                 hq_pixel_mean=round(float(out["hq"].mean()), 2),
                 clip_frac_frozen=round((clip_lo + clip_hi) / cnt, 4))
    print(f"[{name}] n={n} H mu={mu_s:.3f} | frozen clip {stats['clip_frac_frozen']:.3f} "
          f"| h={stats['h_pixel_mean']} hq={stats['hq_pixel_mean']}", flush=True)
    return stats


def main():
    t0 = time.time()
    frozen_st = json.load(open(SCALING))
    frozen = (frozen_st["h_lo"], frozen_st["h_hi"])
    print(f"[frozen 59a map] lo={frozen[0]:.4f} hi={frozen[1]:.4f} "
          f"(mu {frozen_st['h_mu']:.4f}, sd {frozen_st['h_sd']:.4f})", flush=True)

    pct_rows, stat_rows = [], []
    for cohort, (cdir, idx_path) in COHORTS.items():
        idx = pd.read_csv(idx_path)
        names = sorted(idx.tile_file.unique())
        files = [os.path.join(cdir, "tiles", n) for n in names]
        out_dir = os.path.join(cdir, "tiles_h")
        os.makedirs(out_dir, exist_ok=True)

        lo, hi, mu, sdx = cohort_percentiles(files)
        pct_rows.append(dict(cohort=cohort, n_slides=len(files),
                             frozen_lo=frozen[0], frozen_hi=frozen[1],
                             cohort_lo=round(lo, 4), cohort_hi=round(hi, 4),
                             cohort_mu=round(mu, 4), cohort_sd=round(sdx, 4)))
        print(f"[{cohort}] own H percentiles lo={lo:.4f} hi={hi:.4f} mu={mu:.4f} sd={sdx:.4f}",
              flush=True)

        res = Parallel(n_jobs=N_JOBS)(delayed(process_slide)(f, out_dir, frozen, (lo, hi))
                                      for f in files)
        df = pd.DataFrame(res)
        df.insert(0, "cohort", cohort)
        stat_rows.append(df)

    pct = pd.DataFrame(pct_rows)
    stats = pd.concat(stat_rows, ignore_index=True)
    pct.to_csv(f"{OUT_T}/62a_cohort_h_percentiles.csv", index=False)
    stats.to_csv(f"{OUT_T}/62a_h_slide_stats_transfer.csv", index=False)

    print("\n" + pct.to_string(index=False))
    print("\n[clip] frozen-map clip fraction by cohort:")
    print(stats.groupby("cohort").clip_frac_frozen.describe()[["mean", "min", "max"]].to_string())
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
