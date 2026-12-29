#!/usr/bin/env python3
"""
98c_gse211785_embeddings.py — frozen Phikon CLS and 27-number colour descriptors for GSE211785.

Identical image normalisation and model to 90a: owkin/phikon, add_pooling_layer=False, final-layer
CLS, ImageNet mean/std, batch 16. Per-sample arrays allow resumes as manually retrieved TIFFs arrive.
The final row order exactly matches 98b_gse211785_tile_index.csv. Programme scores are not read.

Outputs: npj_obj/GSE211785/feats/phikon_raw.npy and colour_raw.npy plus per-sample resume arrays.
Env: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python.
Parallelism: one GPU forward stream; CPU tile loading is sequential.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from config import NPJ_OBJ, OUT_T

COHORT = "GSE211785"
MODEL_ID = "owkin/phikon"
BATCH = 16


def helpers():
    path = Path(__file__).with_name("90a_new_cohort_embeddings.py")
    spec = importlib.util.spec_from_file_location("embedding_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.colour_desc, module.forward_batch


def main():
    start = time.time()
    index = pd.read_csv(Path(OUT_T) / "98b_gse211785_tile_index.csv")
    cohort_dir = Path(NPJ_OBJ) / COHORT
    by_sample = cohort_dir / "feats" / "by_sample"
    by_sample.mkdir(parents=True, exist_ok=True)
    colour_desc, forward_batch = helpers()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    print(f"{MODEL_ID} on {device}; {len(index)} tiles", flush=True)

    for sample, frame in index.groupby("sample", sort=True):
        phikon_file = by_sample / f"phikon_{sample}.npy"
        colour_file = by_sample / f"colour_{sample}.npy"
        if phikon_file.exists() and colour_file.exists():
            continue
        rows = frame.tile_row.to_numpy(int)
        tiles = np.load(cohort_dir / "tiles" / f"tiles224_{sample}.npy", mmap_mode="r")
        E = np.empty((len(rows), 768), np.float32)
        for offset in range(0, len(rows), BATCH):
            batch = np.asarray(tiles[rows[offset:offset + BATCH]])
            x = torch.from_numpy(np.ascontiguousarray(batch)).to(device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            E[offset:offset + len(batch)] = forward_batch(model, (x - mean) / std)
        C = colour_desc(tiles[rows].astype(np.float32))
        np.save(phikon_file, E)
        np.save(colour_file, C)
        print(f"{sample}: {len(rows)} tiles ({time.time() - start:.0f}s)", flush=True)

    phikon_parts, colour_parts = [], []
    for sample, frame in index.groupby("sample", sort=True):
        E = np.load(by_sample / f"phikon_{sample}.npy")
        C = np.load(by_sample / f"colour_{sample}.npy")
        assert len(E) == len(C) == len(frame)
        phikon_parts.append(E)
        colour_parts.append(C)
    phikon = np.concatenate(phikon_parts)
    colour = np.concatenate(colour_parts)
    assert len(phikon) == len(index) and np.isfinite(phikon).all() and np.isfinite(colour).all()
    np.save(cohort_dir / "feats" / "phikon_raw.npy", phikon)
    np.save(cohort_dir / "feats" / "colour_raw.npy", colour)
    print(f"Saved {phikon.shape} Phikon and {colour.shape} colour; {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
