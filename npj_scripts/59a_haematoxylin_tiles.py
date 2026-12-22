#!/usr/bin/env python3
"""
59a_haematoxylin_tiles.py — colour-blind input tiles for the Phikon probe (P0 #1).

Question (from 56g): Phikon's gain over a 27-number colour descriptor is a colour-ORTHOGONAL
"suppressor direction" — but that could still be non-linear colour / stain texture. The direct
test is to REMOVE colour from the input and ask whether the prediction survives. This script
builds the colour-blind tile variants that 59b embeds with Phikon:

  h     haematoxylin channel only, from the RAW tiles (56b)      — no chroma; keeps stain density
  hr    haematoxylin channel from the REINHARD tiles (56e)       — no chroma, no slide-level stain
  hs    haematoxylin channel, per-slide standardised to a pooled H reference
                                                                 — pure nuclear architecture
  g     luminance mean(RGB) of the raw tiles                     — control: no hue, keeps ALL stain

Definition.  The haematoxylin image is the H concentration of skimage `rgb2hed` (Ruifrok &
Johnston colour deconvolution) at every pixel — one scalar per pixel. It is rendered as an
INVERTED greyscale (nuclei dark on a white background), i.e. the appearance of a
haematoxylin-only slide, through ONE global linear map (pooled 0.1-99.9 percentile of H over a
fixed per-slide subsample). Never a per-tile min-max: that would destroy the global density
information and make every tile look equally stained. The map constants are written to
Tables/59a_h_scaling.json so the transform is exactly reproducible.

Outputs (prefix 59a_):
  Tables/59a_h_scaling.json
  Tables/59a_h_slide_stats.csv          per-slide H / luminance distribution (stain QC)
  <DATA>/GSE183456/tiles_h/tiles224{h,hr,hs,g}_<GSM>.npy   (n_spots, 224, 224) uint8
Env : /home/meng/envs/spatial/bin/python (skimage 0.26). Seeds = 0.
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
TILE_DIR = f"{OBJ}/GSE183456/tiles"
NORM_DIR = f"{OBJ}/GSE183456/tiles_reinhard"
H_DIR = f"{OBJ}/GSE183456/tiles_h"
INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"

CHUNK = 256             # tiles per chunk (memory; rgb2hed on 256x224x224 float32 ~ 150 MB)
N_JOBS = 12             # slides in parallel (CPU-bound skimage)
SUB_PER_SLIDE = 40      # tiles per slide sampled for the global H percentile estimate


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


def global_stats(gsms):
    """Pooled H percentiles + pooled H mean/sd from a fixed per-slide subsample."""
    rng = np.random.default_rng(SEED)
    vals = []
    for gsm in gsms:
        arr = np.load(os.path.join(TILE_DIR, f"tiles224_{gsm}.npy"), mmap_mode="r")
        sel = np.sort(rng.choice(len(arr), size=min(SUB_PER_SLIDE, len(arr)), replace=False))
        h = h_channel(np.array(arr[sel]))
        vals.append(h.ravel()[::11].copy())
    v = np.concatenate(vals)
    lo, hi = np.percentile(v, [0.1, 99.9])
    return dict(h_lo=float(lo), h_hi=float(hi), h_mu=float(v.mean()), h_sd=float(v.std()),
                n_sampled=int(v.size), sub_per_slide=SUB_PER_SLIDE)


def process_slide(gsm, lo, hi, ref_mu, ref_sd):
    """Build the 4 colour-blind tile sets for one slide, plus its H/luminance QC stats."""
    raw = np.load(os.path.join(TILE_DIR, f"tiles224_{gsm}.npy"), mmap_mode="r")
    rnh = np.load(os.path.join(NORM_DIR, f"tiles224r_{gsm}.npy"), mmap_mode="r")
    n, T = raw.shape[0], raw.shape[1]

    # pass 1 — the slide's own H distribution (needed for the per-slide standardised variant)
    s = ss = 0.0
    cnt = 0
    for i in range(0, n, CHUNK):
        h = h_channel(np.array(raw[i:i + CHUNK])).astype(np.float64)
        s += h.sum()
        ss += (h ** 2).sum()
        cnt += h.size
    mu_s = s / cnt
    sd_s = float(np.sqrt(max(ss / cnt - mu_s ** 2, 1e-8)))

    out = {k: np.empty((n, T, T), np.uint8) for k in ("h", "hr", "hs", "g")}
    gmean = 0.0
    for i in range(0, n, CHUNK):
        u8 = np.array(raw[i:i + CHUNK])
        h = h_channel(u8)
        out["h"][i:i + CHUNK] = render(h, lo, hi)
        out["hs"][i:i + CHUNK] = render((h - mu_s) / sd_s * ref_sd + ref_mu, lo, hi)
        out["hr"][i:i + CHUNK] = render(h_channel(np.array(rnh[i:i + CHUNK])), lo, hi)
        grey = np.rint(u8.astype(np.float32).mean(3)).astype(np.uint8)
        out["g"][i:i + CHUNK] = grey
        gmean += float(grey.mean()) * len(grey)

    for k, arr in out.items():
        np.save(os.path.join(H_DIR, f"tiles224{k}_{gsm}.npy"), arr)

    stats = dict(gsm=gsm, n_tiles=int(n), h_mean=round(mu_s, 4), h_sd=round(sd_s, 4),
                 gray_mean=round(gmean / n, 2),
                 h_pixel_mean=round(float(out["h"].mean()), 2),
                 hr_pixel_mean=round(float(out["hr"].mean()), 2),
                 hs_pixel_mean=round(float(out["hs"].mean()), 2))
    print(f"[{gsm}] n={n} H mu={mu_s:.3f} sd={sd_s:.3f} | rendered mean h={stats['h_pixel_mean']} "
          f"hr={stats['hr_pixel_mean']} hs={stats['hs_pixel_mean']}", flush=True)
    return stats


def main():
    t0 = time.time()
    os.makedirs(H_DIR, exist_ok=True)
    idx = pd.read_csv(INDEX, usecols=["gsm", "tile_row"])
    gsms = sorted(idx.gsm.unique())
    print(f"[in] {len(idx)} tiles, {len(gsms)} slides", flush=True)

    st = global_stats(gsms)
    st["note"] = "H = skimage rgb2hed channel 0; rendered 255-(H-lo)/(hi-lo)*255 (nuclei dark)"
    with open(f"{OUT_T}/59a_h_scaling.json", "w") as fh:
        json.dump(st, fh, indent=2)
    print(f"[scale] H lo={st['h_lo']:.3f} hi={st['h_hi']:.3f} mu={st['h_mu']:.3f} "
          f"sd={st['h_sd']:.3f} (n={st['n_sampled']})", flush=True)

    res = Parallel(n_jobs=N_JOBS)(
        delayed(process_slide)(g, st["h_lo"], st["h_hi"], st["h_mu"], st["h_sd"]) for g in gsms)
    pd.DataFrame(res).sort_values("gsm").to_csv(f"{OUT_T}/59a_h_slide_stats.csv", index=False)

    print(f"[done] {len(gsms)} slides x 4 variants in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
