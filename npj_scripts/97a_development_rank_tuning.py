#!/usr/bin/env python3
"""
97a_development_rank_tuning.py — prespecified development-only adapter and rank-ensemble search.

Follows npj_docs/DEVELOPMENT_TUNING_PROTOCOL.md. Only KPMP, GSE250138 and GSE304669 are loaded.
No existing or newly discovered external cohort is imported. Selection maximises the minimum of
three leave-one-development-cohort-out median per-section Spearman values, then their mean and
the adapted blending weight. All 14 configurations, five seeds and all post-processing choices
are reported. Selected development statistics are not independent validation.

Outputs: npj_tables/97a_config_grid.csv, 97a_development_tuning_scores.csv,
         97a_development_tuning_summary.csv, 97a_selected_recipe.json;
         resume predictions under npj_obj/development_tuning/.
Env: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python
Parallelism: one GPU training stream; BLAS operations are library-managed.
Set NPJ_TUNE_SMOKE=1 for one baseline/seed with outputs under npj_obj/development_tuning_smoke/.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from config import NPJ_OBJ, OBJ, OUT_T, SEED

DEV = ["KPMP", "GSE250138", "GSE304669"]
ALPHAS = np.logspace(-1, 4, 11)
BLEND_WEIGHTS = [0, 0.25, 0.5, 0.75, 1.0]
EXPECTED_FIXED = {"KPMP": 0.3778, "GSE250138": 0.4034, "GSE304669": 0.3583}


def configurations():
    rows = []
    for width in [256, 512]:
        for lam in [0.3, 1.0, 3.0]:
            rows.append(dict(width=width, lam=lam, epochs=30, lr=1e-3, dropout=0.1,
                             wd=1e-4, bs=1024))
    for width in [256, 512]:
        for key, value in [("epochs", 60), ("lr", 5e-4), ("dropout", 0.0), ("dropout", 0.2)]:
            row = dict(width=width, lam=1.0, epochs=30, lr=1e-3, dropout=0.1, wd=1e-4, bs=1024)
            row[key] = value
            rows.append(row)
    for i, row in enumerate(rows, 1):
        row["config_id"] = f"c{i:02d}"
    return rows


def load_training_module():
    path = Path(__file__).with_name("76a_dan_variant_sweep.py")
    spec = importlib.util.spec_from_file_location("dan_variant_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_dev():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left", validate="one_to_one")
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float), sample=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float), sample=g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float), sample=t.accession.astype(str).to_numpy())
    assert set(out) == set(DEV)
    for cohort, data in out.items():
        assert len(data["E"]) == len(data["y"]) == len(data["sample"])
        assert np.isfinite(data["E"]).all() and np.isfinite(data["y"]).all()
        print(f"{cohort}: {len(data['y'])} spots, {len(np.unique(data['sample']))} sections", flush=True)
    return out


def within_section_rank(pred, sample):
    out = np.empty(len(pred), dtype=float)
    for section in np.unique(sample):
        mask = sample == section
        out[mask] = rankdata(pred[mask], method="average") / mask.sum()
    return out


def per_sample(y, pred, sample):
    values = []
    for section in np.unique(sample):
        mask = sample == section
        if len(np.unique(y[mask])) > 1 and len(np.unique(pred[mask])) > 1:
            values.append(spearmanr(y[mask], pred[mask]).statistic)
    return float(np.median(values))


def main():
    start = time.time()
    smoke = os.environ.get("NPJ_TUNE_SMOKE") == "1"
    grid = configurations()
    seeds = [0] if smoke else [0, 1, 2, 3, 4]
    if smoke:
        grid = [grid[1]]
    output = Path(NPJ_OBJ) / ("development_tuning_smoke" if smoke else "development_tuning")
    output.mkdir(parents=True, exist_ok=True)
    table_dir = output if smoke else Path(OUT_T)
    pd.DataFrame(grid).to_csv(table_dir / "97a_config_grid.csv", index=False)
    module = load_training_module()
    co = load_dev()
    scores = []

    for config in grid:
        config_id = config["config_id"]
        params = {key: config[key] for key in ["width", "lam", "epochs", "lr", "dropout", "wd", "bs"]}
        for target in DEV:
            sources = [c for c in DEV if c != target]
            Xs_all = np.concatenate([co[c]["E"] for c in sources])
            ys_all = np.concatenate([co[c]["y"] for c in sources])
            scaler = StandardScaler().fit(Xs_all)
            Xs = scaler.transform(Xs_all).astype(np.float32)
            Xt = scaler.transform(co[target]["E"]).astype(np.float32)
            yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
            ridge = RidgeCV(alphas=ALPHAS).fit(Xs, ys_all)
            ridge_rank = within_section_rank(ridge.predict(Xt), co[target]["sample"])

            prediction_dir = output / config_id
            prediction_dir.mkdir(exist_ok=True)
            prediction_file = prediction_dir / f"{target}_seeds_{seeds[0]}-{seeds[-1]}.npz"
            if prediction_file.exists():
                P = np.load(prediction_file)["P"]
            else:
                P = np.stack([module.train_dan(
                    Xs, yz, Xt, Xt, lam=config["lam"], d=config["width"], epochs=config["epochs"],
                    bs=config["bs"], lr=config["lr"], seed=seed, drop=config["dropout"], wd=config["wd"])
                    for seed in seeds])
                np.savez_compressed(prediction_file, P=P)
            ensembles = {"mean": P.mean(0),
                         "rank": np.stack([within_section_rank(p, co[target]["sample"]) for p in P]).mean(0)}
            for ensemble, pred in ensembles.items():
                adapted_rank = within_section_rank(pred, co[target]["sample"])
                for weight in BLEND_WEIGHTS:
                    blended = weight * adapted_rank + (1 - weight) * ridge_rank
                    rho = per_sample(co[target]["y"], blended, co[target]["sample"])
                    scores.append(dict(config_id=config_id, target=target, ensemble=ensemble,
                                       adapted_weight=weight, spearman=rho, **params))
            print(f"[{config_id} {target}] {time.time() - start:.0f}s", flush=True)
            pd.DataFrame(scores).to_csv(table_dir / "97a_development_tuning_scores.csv", index=False)

    score = pd.DataFrame(scores)
    summary = (score.groupby(["config_id", "ensemble", "adapted_weight"], as_index=False)
               .agg(min_spearman=("spearman", "min"), mean_spearman=("spearman", "mean"),
                    max_spearman=("spearman", "max")))
    summary = summary.merge(pd.DataFrame(grid), on="config_id", validate="many_to_one")
    summary = summary.sort_values(["min_spearman", "mean_spearman", "adapted_weight", "config_id"],
                                  ascending=[False, False, False, True]).reset_index(drop=True)
    summary["selection_rank"] = np.arange(1, len(summary) + 1)
    summary.to_csv(table_dir / "97a_development_tuning_summary.csv", index=False)
    selected = summary.iloc[0].to_dict()
    adapted = summary[summary.adapted_weight > 0].iloc[0].to_dict()
    fixed = summary[(summary.config_id == "c02") & (summary.ensemble == "mean") &
                    (summary.adapted_weight == 1.0)]
    result = {
        "protocol": "npj_docs/DEVELOPMENT_TUNING_PROTOCOL.md",
        "development_cohorts": DEV,
        "external_cohorts_used": [],
        "seeds": seeds,
        "selection_rule": "maximise min_spearman, then mean_spearman, then adapted_weight",
        "selected_overall": selected,
        "selected_adapted": adapted,
        "fixed_recipe_control": fixed.to_dict("records"),
        "fixed_recipe_reference": EXPECTED_FIXED,
        "validation_status": "development_selection_only",
    }
    def json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    (table_dir / "97a_selected_recipe.json").write_text(
        json.dumps(result, indent=2, default=json_default), encoding="utf-8")
    print(summary.head(15)[["selection_rank", "config_id", "ensemble", "adapted_weight", "width",
                            "lam", "epochs", "lr", "dropout", "min_spearman", "mean_spearman"]]
          .to_string(index=False), flush=True)
    print(f"Done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
