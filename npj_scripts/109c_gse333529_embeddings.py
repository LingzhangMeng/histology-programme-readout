#!/usr/bin/env python3
"""
109c_gse333529_embeddings.py — frozen Phikon ViT-B/16 CLS embeddings for 109b tiles.

Run: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python 109c...py.
Output npj_obj/GSE333529/feats/phikon_raw.npy, aligned exactly to 109b_gse333529_tile_index.csv.
Batch=16; one GPU inference stream; cached resume.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from config import NPJ_OBJ, NPJ_TABLES

OBJ = Path(NPJ_OBJ) / "GSE333529"
BATCH = 16
MODEL_ID = "owkin/phikon"


def main():
    index = pd.read_csv(Path(NPJ_TABLES) / "109b_gse333529_tile_index.csv")
    output = OBJ / "feats" / "phikon_raw.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        cached = np.load(output)
        assert cached.shape == (len(index), 768)
        print(f"Cached features {cached.shape}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    features = np.empty((len(index), 768), np.float32)
    start = time.time()
    for prefix, group in index.groupby("accession", sort=True):
        tiles = np.load(OBJ / "tiles" / f"tiles224_{prefix}.npy", mmap_mode="r")
        rows = group.tile_row.to_numpy(int)
        for begin in range(0, len(rows), BATCH):
            batch = np.ascontiguousarray(tiles[rows[begin:begin + BATCH]])
            x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                embedding = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            features[group.index.to_numpy()[begin:begin + BATCH]] = embedding
        print(f"{prefix}: {len(group)} tiles, {time.time() - start:.0f}s", flush=True)
    assert np.isfinite(features).all()
    np.save(output, features)
    print(f"Saved {features.shape} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
