#!/usr/bin/env python3
"""
109d_gse333529_frozen_predictions.py — target-label-free external prediction freeze.

Fits KPMP ridge, pooled-source ridge and original fixed DAN (d256/lambda1/five seeds) using the three
original development sources. Target programme labels are neither loaded into model matrices nor
written to the prediction file. Output CSV is SHA-256 frozen before 109e joins labels.
Env: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python. One GPU stream.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from config import NPJ_OBJ, NPJ_TABLES

DEV = ["KPMP", "GSE250138", "GSE304669"]
ALPHAS = np.logspace(-1, 4, 11)
SEEDS = [0, 1, 2, 3, 4]
OUT_T = Path(NPJ_TABLES)


def main():
    start = time.time()
    m90b = importlib.import_module("90b_new_cohort_validation")
    m77d = importlib.import_module("77d_gse307817_validation")
    source = m90b.load_dev()
    target = pd.read_csv(OUT_T / "109b_gse333529_tile_index.csv")
    target = target[["accession", "sample", "donor", "barcode", "tile_row"]].copy()
    E_target = np.load(Path(NPJ_OBJ) / "GSE333529" / "feats" / "phikon_raw.npy").astype(np.float32)
    assert len(target) == len(E_target) and target.donor.nunique() == 4
    Xs_all = np.concatenate([source[c]["E"] for c in DEV])
    ys_all = np.concatenate([source[c]["y"] for c in DEV])
    scaler = StandardScaler().fit(Xs_all)
    Xs = scaler.transform(Xs_all).astype(np.float32)
    Xt = scaler.transform(E_target).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
    predictions = {}
    kpmp_scaler = StandardScaler().fit(source["KPMP"]["E"])
    kpmp = RidgeCV(alphas=ALPHAS).fit(kpmp_scaler.transform(source["KPMP"]["E"]), source["KPMP"]["y"])
    predictions["zero_shot_kpmp"] = kpmp.predict(kpmp_scaler.transform(E_target))
    pooled = RidgeCV(alphas=ALPHAS).fit(Xs, ys_all)
    predictions["zero_shot_pooled"] = pooled.predict(Xt)
    ensemble = np.stack([m77d.train_dan(Xs, yz, Xt, Xt, lam=1.0, d=256, epochs=30, bs=1024,
                                        lr=1e-3, seed=seed) for seed in SEEDS])
    predictions["dan_fixed_d256_lam1"] = ensemble.mean(0)
    rows = []
    for model, values in predictions.items():
        part = target.copy()
        part.insert(0, "model", model)
        part["prediction"] = values
        rows.append(part)
    output = OUT_T / "109d_gse333529_frozen_predictions.csv"
    result = pd.concat(rows, ignore_index=True)
    assert "score_full_resid" not in result and len(result) == 3 * len(target)
    result.to_csv(output, index=False)
    sha = hashlib.sha256(output.read_bytes()).hexdigest()
    recipe = dict(accession="GSE333529", frozen_at=datetime.now().astimezone().isoformat(),
                  prediction_file=output.name, sha256=sha, n_target_rows=len(target), n_target_donors=4,
                  source_cohorts=DEV, source_rows=len(Xs_all), alphas=ALPHAS.tolist(),
                  models=list(predictions), dan=dict(width=256, lam=1.0, epochs=30, lr=1e-3,
                  weight_decay=1e-4, batch=1024, dropout=0.1, seeds=SEEDS, ensemble="mean"),
                  target_labels_in_prediction_file=False, elapsed_seconds=time.time() - start)
    (OUT_T / "109d_gse333529_prediction_freeze.json").write_text(json.dumps(recipe, indent=2) + "\n")
    print(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    main()
