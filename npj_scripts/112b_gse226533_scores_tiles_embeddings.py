#!/usr/bin/env python3
"""
112b_gse226533_scores_tiles_embeddings.py — frozen molecular/image processing for B15/C1.

Reuses 109a/109b processing functions with GSE226533 inputs and separate output prefixes. Phikon is
loaded offline only after scoring/tiles. Run with HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST spatial Python.
Two CPU workers; one GPU embedding stream. No model outcomes.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_common as FC
from config import DATASET, NPJ_OBJ, NPJ_TABLES, P1_TABLES

ROOT = Path(DATASET) / "GSE226533"
OBJ = Path(NPJ_OBJ) / "GSE226533"
OUT_T = Path(NPJ_TABLES)
m109a = importlib.import_module("109a_gse333529_spot_scores")
m109b = importlib.import_module("109b_gse333529_tiles")
m109a.GSE = ROOT
m109a.RASH = {"B15": "AKI", "C1": "AKI"}
m109a.LN_CLASS = {"B15": "AKI", "C1": "AKI"}
m109b.GSE = ROOT
m109b.TILES = OBJ / "tiles"


def qa(index):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.8))
    for row, (prefix, group) in enumerate(index.groupby("accession", sort=True)):
        selected = group.iloc[rng.choice(len(group), 6, replace=len(group) < 6)]
        tiles = np.load(OBJ / "tiles" / f"tiles224_{prefix}.npy")
        for col, record in enumerate(selected.itertuples()):
            ax = axes[row, col]
            ax.imshow(tiles[record.tile_row])
            ax.set_title(f"{record.sample} · {record.barcode[:8]}", fontsize=4.5, pad=1)
            ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94, wspace=0.04, hspace=0.16)
    FC.save(fig, "112b_gse226533_tile_qa", tight=False)


def embeddings(index):
    import torch
    from transformers import AutoModel
    output = OBJ / "feats" / "phikon_raw.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        cached = np.load(output)
        assert cached.shape == (len(index), 768)
        return cached
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    features = np.empty((len(index), 768), np.float32)
    start = time.time()
    for prefix, group in index.groupby("accession", sort=True):
        tiles = np.load(OBJ / "tiles" / f"tiles224_{prefix}.npy", mmap_mode="r")
        rows = group.tile_row.to_numpy(int)
        for begin in range(0, len(rows), 16):
            batch = np.ascontiguousarray(tiles[rows[begin:begin + 16]])
            x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                values = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            features[group.index.to_numpy()[begin:begin + 16]] = values
        print(f"Phikon {prefix}: {len(group)} tiles, {time.time() - start:.0f}s", flush=True)
    assert np.isfinite(features).all()
    np.save(output, features)
    return features


def main():
    programme = pd.read_csv(P1_TABLES / "31c_conserved_program.csv")
    up = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    prefixes = ["GSM7078497_B15", "GSM7078498_C1"]
    from joblib import Parallel, delayed
    scored = Parallel(n_jobs=2, backend="threading")(delayed(m109a.process)(p, up, down) for p in prefixes)
    scores = pd.concat([x[0] for x in scored], ignore_index=True)
    summary = pd.DataFrame([x[1] for x in scored])
    scores.to_csv(OUT_T / "112b_gse226533_spot_scores.csv", index=False)
    summary.to_csv(OUT_T / "112b_gse226533_sample_summary.csv", index=False)
    geometry = Parallel(n_jobs=2, backend="threading")(delayed(m109b.process)(p, scores[scores.accession == p].reset_index(drop=True))
                                  for p in prefixes)
    parts = []
    for prefix in prefixes:
        part = scores[scores.accession == prefix].copy().reset_index(drop=True)
        part["tile_row"] = np.arange(len(part))
        part["tile_file"] = f"tiles224_{prefix}.npy"
        parts.append(part)
    index = pd.concat(parts, ignore_index=True)
    index.to_csv(OUT_T / "112b_gse226533_tile_index.csv", index=False)
    pd.DataFrame(geometry).to_csv(OUT_T / "112b_gse226533_tile_geometry.csv", index=False)
    qa(index)
    features = embeddings(index)
    print(summary.to_string(index=False))
    print(f"Done: {len(scores)} spots; features {features.shape}")


if __name__ == "__main__":
    main()
