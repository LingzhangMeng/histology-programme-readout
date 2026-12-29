#!/usr/bin/env python3
"""
101c_mouse_extension_embeddings.py — frozen Phikon/colour features for GSE323994 and GSE233512.

Identical to 90a/98c: owkin/phikon, add_pooling_layer=False, final-layer CLS, ImageNet normalisation,
batch 16. Per-sample resume arrays are saved; programme labels are not read. Final feature rows match
101b_mouse_extension_tile_index.csv within each cohort.

Outputs: npj_obj/<cohort>/feats/phikon_raw.npy and colour_raw.npy plus per-sample resume files.
Env: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python.
Parallelism: one GPU forward stream.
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

COHORTS = ["GSE323994", "GSE233512"]
BATCH = 16


def main():
    start = time.time()
    index = pd.read_csv(Path(OUT_T) / "101b_mouse_extension_tile_index.csv")
    path = Path(__file__).with_name("90a_new_cohort_embeddings.py")
    spec = importlib.util.spec_from_file_location("embedding_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for cohort in COHORTS:
        cohort_dir = Path(NPJ_OBJ) / cohort
        resume = cohort_dir / "feats" / "by_sample"
        resume.mkdir(parents=True, exist_ok=True)
        subset = index[index.cohort == cohort]
        for accession, frame in subset.groupby("accession", sort=True):
            phikon_file = resume / f"phikon_{accession}.npy"
            colour_file = resume / f"colour_{accession}.npy"
            if phikon_file.exists() and colour_file.exists():
                continue
            tiles = np.load(cohort_dir / "tiles" / f"tiles224_{accession}.npy", mmap_mode="r")
            rows = frame.tile_row.to_numpy(int)
            E = np.empty((len(rows), 768), np.float32)
            for offset in range(0, len(rows), BATCH):
                batch = np.asarray(tiles[rows[offset:offset + BATCH]])
                x = torch.from_numpy(np.ascontiguousarray(batch)).to(device)
                x = x.permute(0, 3, 1, 2).float() / 255.0
                E[offset:offset + len(batch)] = module.forward_batch(model, (x - mean) / std)
            C = module.colour_desc(tiles[rows].astype(np.float32))
            np.save(phikon_file, E)
            np.save(colour_file, C)
            print(f"{cohort}/{accession}: {len(rows)} tiles ({time.time() - start:.0f}s)", flush=True)
        E = np.concatenate([np.load(resume / f"phikon_{a}.npy")
                            for a in subset.accession.drop_duplicates()])
        C = np.concatenate([np.load(resume / f"colour_{a}.npy")
                            for a in subset.accession.drop_duplicates()])
        assert len(E) == len(C) == len(subset) and np.isfinite(E).all() and np.isfinite(C).all()
        np.save(cohort_dir / "feats" / "phikon_raw.npy", E)
        np.save(cohort_dir / "feats" / "colour_raw.npy", C)
        print(f"{cohort}: saved {E.shape} Phikon", flush=True)
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
