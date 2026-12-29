#!/usr/bin/env python3
"""
102b_frozen_external_validation.py — external test of the frozen 102a spatial/rank candidate.

Targets: GSE211785, GSE323994 and GSE233512. No target labels enter training, MMD, ranking loss or
ensembling. The selected 102a recipe is loaded from disk without editing. Original DAN and pooled
ridge are mandatory comparators. Paired donor/unit deltas use exact one-sided sign tests and 5,000
bootstrap replicates. GSE323994 remains sample-unit only. No further selection is permitted from
these results.

Outputs: npj_tables/102b_frozen_external_{summary,predictions,paired}.csv.
Env: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python.
Parallelism: one GPU adapter-training stream; bootstrap is sequential CPU.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from config import NPJ_OBJ, OUT_T

TARGETS = ["GSE211785", "GSE323994", "GSE233512"]
DEV = ["KPMP", "GSE250138", "GSE304669"]
ALPHAS = np.logspace(-1, 4, 11)


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    start = time.time()
    selected = json.loads((Path(OUT_T) / "102a_selected_recipe.json").read_text())["selected"]
    candidate = {k: selected[k] for k in ["candidate_id", "label", "objective", "width", "lam", "rank_beta"]}
    spatial = module("spatial_training", "102a_spatial_rank_nested_tuning.py")
    original = module("original_training", "77d_gse307817_validation.py")
    stats_module = module("paired_stats", "101d_mouse_extension_external_validation.py")
    co = spatial.load_data()
    for cohort in DEV:
        co[cohort]["spatial_y"], _ = spatial.spatial_score(
            co[cohort]["y"], co[cohort]["sample"], co[cohort]["row"], co[cohort]["col"])
    helpers = spatial.training_helpers()
    X = np.concatenate([co[c]["E"] for c in DEV])
    raw_y = np.concatenate([co[c]["y"] for c in DEV])
    spatial_y = np.concatenate([co[c]["spatial_y"] for c in DEV])
    source_sample = np.concatenate([co[c]["sample"] for c in DEV])
    selected_y = raw_y if candidate["label"] == "raw" else spatial_y
    yz = ((selected_y - selected_y.mean()) / selected_y.std()).astype(np.float32)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X).astype(np.float32)
    pooled = RidgeCV(alphas=ALPHAS).fit(Xs, raw_y)

    summaries, predictions_output, paired_output = [], [], []
    for cohort in TARGETS:
        if cohort == "GSE211785":
            target = pd.read_csv(Path(OUT_T) / "98b_gse211785_tile_index.csv")
            target["analysis_unit_status"] = "human_donor"
        else:
            index = pd.read_csv(Path(OUT_T) / "101b_mouse_extension_tile_index.csv")
            target = index[index.cohort == cohort].reset_index(drop=True)
        E = np.load(Path(NPJ_OBJ) / f"{cohort}/feats/phikon_raw.npy").astype(np.float32)
        assert len(E) == len(target)
        Xt = scaler.transform(E).astype(np.float32)
        predictions = {"pooled_ridge": pooled.predict(Xt)}
        P = np.stack([spatial.train_candidate(Xs, yz, source_sample, Xt, candidate, seed, helpers)
                      for seed in [0, 1, 2, 3, 4]])
        predictions["spatial_rank_candidate"] = P.mean(0)
        original_P = np.stack([original.train_dan(Xs, ((raw_y - raw_y.mean()) / raw_y.std()).astype(np.float32),
                                                Xt, Xt, lam=1.0, d=256, seed=seed)
                               for seed in [0, 1, 2, 3, 4]])
        predictions["original_dan"] = original_P.mean(0)
        print(f"{cohort}: frozen models trained ({time.time() - start:.0f}s)", flush=True)

        per_tables = {}
        for model, prediction in predictions.items():
            per = stats_module.per_unit(prediction, target)
            per_tables[model] = per.set_index("donor").spearman
            summaries.append(dict(cohort=cohort, model=model,
                                  analysis_unit_status=target.analysis_unit_status.iloc[0],
                                  n_units=target.donor.nunique(),
                                  spearman_per_sample_median=per.spearman.median(),
                                  spearman_pooled=spearmanr(target.score_full_resid, prediction).statistic))
            frame = target[["donor", "sample", "barcode", "score_full_resid"]].copy()
            frame.attrs = {}
            frame.insert(0, "model", model)
            frame.insert(0, "cohort", cohort)
            frame["prediction"] = prediction
            predictions_output.append(frame)
        for comparator in ["original_dan", "pooled_ridge"]:
            delta = per_tables["spatial_rank_candidate"] - per_tables[comparator]
            paired_output.append(dict(cohort=cohort,
                                      comparison=f"spatial_rank_candidate vs {comparator}",
                                      **stats_module.paired_stats(delta)))
            for donor, value in delta.items():
                paired_output.append(dict(cohort=cohort,
                                          comparison=f"spatial_rank_candidate vs {comparator}",
                                          donor=donor, delta=value))
    pd.DataFrame(summaries).to_csv(Path(OUT_T) / "102b_frozen_external_summary.csv", index=False)
    pd.concat(predictions_output, ignore_index=True).to_csv(
        Path(OUT_T) / "102b_frozen_external_predictions.csv", index=False)
    pd.DataFrame(paired_output).to_csv(Path(OUT_T) / "102b_frozen_external_paired.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(paired_output)[pd.DataFrame(paired_output).donor.isna()].to_string(index=False))
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
