#!/usr/bin/env python3
"""
90a_new_cohort_embeddings.py — Phikon (ViT-B, CLS) embeddings + the 27-number colour descriptor
for the four new cohorts' tiles (59,767 tiles from 89a).

Same model and preprocessing as 57c/61c/72a/77c:
  * `owkin/phikon`, add_pooling_layer=False, CLS token of the last hidden state;
  * ImageNet mean/std, 224x224 uint8 tiles, float / 255;
  * BATCH 16 with the miopen retry (the iGPU raises miopenStatusUnknownError at BATCH 128);
  * run with HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST (weights already in <DATA>/_hf_cache).

Outputs per cohort (row order = the 89a tile index order):
  npj_obj/<cohort>/feats/phikon_raw.npy   (n, 768) float32
  npj_obj/<cohort>/feats/colour_raw.npy   (n, 27)  float32
Env : /home/meng/envs/spatial/bin/python (torch, GPU).
Parallelism: GPU-bound (no CPU parallelism); tiles are memory-mapped per unit.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
INDEX = f"{OUT_T}/89a_new_cohorts_tile_index.csv"
MODEL_ID = "owkin/phikon"
BATCH = 16
COHORTS = ["GSE273978", "GSE308511", "GSE206306", "GSE300895"]


def colour_desc(a):
    rgb_mean = a.mean(axis=(1, 2))
    rgb_std = a.std(axis=(1, 2))
    gray = a.mean(axis=3)
    q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
    hist = hist / hist.sum(1, keepdims=True)
    return np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1).astype(np.float32)


def forward_batch(model, x, tries=4):
    """Forward with retry: the iGPU occasionally raises miopenStatusUnknownError mid-run."""
    for t in range(tries):
        try:
            with torch.no_grad():
                return model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
        except RuntimeError as e:
            if "miopen" not in str(e).lower() or t == tries - 1:
                raise
            print(f"[retry] miopen error, clearing cache ({t + 1}/{tries})", flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception as exc:
                print(f"[warn] empty_cache failed: {exc}", flush=True)
            time.sleep(2)


def main():
    t0 = time.time()
    idx = pd.read_csv(INDEX)
    print(f"[in] {len(idx)} tiles in {idx.cohort.nunique()} cohorts: "
          f"{idx.groupby('cohort').size().to_dict()}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    print(f"[model] {MODEL_ID} on {dev}", flush=True)

    for cohort in COHORTS:
        df = idx[idx.cohort == cohort]
        fdir = f"{OBJ}/{cohort}/feats"
        os.makedirs(fdir, exist_ok=True)
        E = np.empty((len(df), 768), np.float32)
        C = np.zeros((len(df), 27), np.float32)
        pos = 0
        for unit, g in df.groupby("accession", sort=True):
            arr = np.load(f"{OBJ}/{cohort}/tiles/tiles224_{unit}.npy", mmap_mode="r")
            rows = g.tile_row.to_numpy()
            C[pos:pos + len(rows)] = colour_desc(arr[rows].astype(np.float32))
            for s in range(0, len(rows), BATCH):
                b = np.asarray(arr[rows[s:s + BATCH]])
                x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
                x = (x - mean) / std
                E[pos + s:pos + s + len(b)] = forward_batch(model, x)
            pos += len(rows)
            print(f"[phikon] {cohort}/{unit} {len(rows):5d} tiles  ({time.time() - t0:.0f}s)",
                  flush=True)
        np.save(f"{fdir}/phikon_raw.npy", E)
        np.save(f"{fdir}/colour_raw.npy", C)
        print(f"[done] {cohort}: {E.shape} phikon, {C.shape} colour ({time.time() - t0:.0f}s)",
              flush=True)

    print(f"\n[all done] {len(idx)} tiles embedded in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
