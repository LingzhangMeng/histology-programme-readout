#!/usr/bin/env python3
"""
83d_gse317226_embeddings.py — Phikon embeddings of the GSE317226 pseudo-spot tiles.

Same model and preprocessing as 57c/61c/77c (Phikon ViT-B, `owkin/phikon`, CLS token of the
last hidden state, ImageNet mean/std, 224x224 tiles), plus the 27-number colour descriptor.

Outputs:
  npj_obj/GSE317226/feats/phikon_raw.npy   (4636, 768) float32
  npj_obj/GSE317226/feats/colour_raw.npy   (4636, 27)  float32
Env : /home/meng/envs/spatial/bin/python (torch, iGPU). Run with
      HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST.
Parallelism: not needed — the embeddings run on the GPU.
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
TILE_DIR = f"{OBJ}/GSE317226/tiles"
FEAT_DIR = f"{OBJ}/GSE317226/feats"
INDEX = f"{OUT_T}/83c_gse317226_tile_index.csv"
MODEL_ID = "owkin/phikon"
BATCH = 16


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


def main():
    t0 = time.time()
    os.makedirs(FEAT_DIR, exist_ok=True)
    idx = pd.read_csv(INDEX)
    print(f"[in] {len(idx)} tiles, {idx.accession.nunique()} sections", flush=True)

    col = np.zeros((len(idx), 27), np.float32)
    for acc, g in idx.groupby("accession"):
        arr = np.load(os.path.join(TILE_DIR, f"tiles224_{acc}.npy"), mmap_mode="r")
        col[g.index.to_numpy()] = colour_desc(arr[g.tile_row.to_numpy()].astype(np.float32))
    np.save(os.path.join(FEAT_DIR, "colour_raw.npy"), col)
    print(f"[colour] {col.shape} ({time.time() - t0:.0f}s)", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 768), np.float32)
    for acc, g in idx.groupby("accession"):
        arr = np.load(os.path.join(TILE_DIR, f"tiles224_{acc}.npy"))
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            out[g.index[s:s + BATCH]] = forward_batch(model, x)
        print(f"[phikon] {acc} {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(FEAT_DIR, "phikon_raw.npy"), out)
    print(f"[done] {out.shape} -> {FEAT_DIR}/phikon_raw.npy  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
