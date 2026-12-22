#!/usr/bin/env python3
"""
86b_phikon2_external_embeddings.py — Phikon-v2 embeddings of the two EXTERNAL cohorts.

`65a` embedded the three development cohorts (KPMP 25,851 · GSE250138 22,715 · GSE304669
4,074 tiles) with Phikon-v2 (owkin/phikon-v2, DINOv2 ViT-L, hidden 1024). The two external
cohorts never got v2 features, so the fixed recipe could not be tested with a second encoder.
This script closes that: the identical forward pass as `65a` (CLS token of the last hidden
state, ImageNet mean/std, 224x224 raw RGB tiles, no augmentation) on

  * GSE307817 — 12 sections / 21,738 tiles (`77b` tile index)
  * GSE317226 — 4 sections / 4,636 Visium-HD pseudo-spot tiles (`83c` tile index)

Outputs (prefix 86b_):
  npj_obj/GSE307817/feats/phikon2_raw.npy   (21738, 1024) float32
  npj_obj/GSE317226/feats/phikon2_raw.npy   (4636, 1024)  float32
Env : /home/meng/envs/spatial/bin/python (torch ROCm + transformers).
      Run with HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST (model is cached; the iGPU aborts
      batch 1 without MIOPEN_FIND_MODE=FAST).
Parallelism: GPU-batched embedding (BATCH = 48, as in 65a); the two cohorts are independent.
Determinism: a pure forward pass — no randomness, so the arrays are reproducible.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch
from transformers import AutoModel

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
MODEL_ID = "owkin/phikon-v2"
BATCH = 48
COHORTS = {
    "GSE307817": f"{OUT_T}/77b_gse307817_tile_index.csv",
    "GSE317226": f"{OUT_T}/83c_gse317226_tile_index.csv",
}


def forward_batch(model, x, tries=4):
    """Forward with retry: the iGPU intermittently raises miopenStatusUnknownError."""
    for t in range(tries):
        try:
            with torch.no_grad():
                return model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
        except RuntimeError as e:
            if "miopen" not in str(e).lower() or t == tries - 1:
                raise
            print(f"[retry] miopen error ({t + 1}/{tries})", flush=True)
            torch.cuda.empty_cache()
            time.sleep(2)


def embed(idx, tiles_dir, cache, model, dev, mean, std):
    """Phikon-v2 CLS embedding of the tiles listed in `idx` (cached on disk)."""
    if os.path.exists(cache):
        print(f"[cache] {cache} exists — skipped", flush=True)
        return np.load(cache)
    out = np.empty((len(idx), 1024), np.float32)
    t0 = time.time()
    for tf, g in idx.groupby("tile_file", sort=False):
        arr = np.load(os.path.join(tiles_dir, tf), mmap_mode="r")
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = np.ascontiguousarray(arr[rows[s:s + BATCH]])
            x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            out[g.index[s:s + BATCH]] = forward_batch(model, x)
        print(f"[phikon2] {tf} {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(out).all(), "non-finite embedding values"
    np.save(cache, out)
    return out


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[dev] {dev} · torch {torch.__version__}", flush=True)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    for coh, index in COHORTS.items():
        idx = pd.read_csv(index).reset_index(drop=True)
        cache = f"{OBJ}/{coh}/feats/phikon2_raw.npy"
        E = embed(idx, f"{OBJ}/{coh}/tiles", cache, model, dev, mean, std)
        print(f"[feat] {coh:10s} {E.shape}  norm = {np.linalg.norm(E, axis=1).mean():.2f}  "
              f"{len(idx.accession.unique())} sections  ({time.time() - t0:.0f}s)", flush=True)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
