#!/usr/bin/env python3
"""
98d_gse211785_external_validation.py — frozen new-external evaluation of the 97a-selected recipe.

Primary: selected DAN (512, lambda 3) minus source-matched pooled ridge, paired by HK donor.
Secondary: original fixed DAN (256, lambda 1), KPMP ridge and within-GSE211785 LODO ridge. All five
seeds and target features are fixed before labels are scored. Every image-paired donor is included.
Inference: exact one-sided sign test plus 5,000 donor bootstrap replicates for median paired delta.

Outputs: npj_tables/98d_gse211785_validation_summary.csv, 98d_gse211785_donor_paired.csv,
         98d_gse211785_predictions.csv.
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
from scipy.stats import binomtest, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import NPJ_OBJ, OUT_T

DEV = ["KPMP", "GSE250138", "GSE304669"]
ALPHAS = np.logspace(-1, 4, 11)
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 5000


def training_module():
    path = Path(__file__).with_name("77d_gse307817_validation.py")
    spec = importlib.util.spec_from_file_location("fixed_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.train_dan


def load_data():
    out = {}
    k = pd.read_csv(Path(OUT_T) / "56b_kpmp_tile_index.csv")
    ks = pd.read_csv(Path(OUT_T) / "56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left", validate="one_to_one")
    out["KPMP"] = dict(E=np.load(Path(NPJ_OBJ) / "GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float))
    g = pd.read_csv(Path(OUT_T) / "57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(Path(NPJ_OBJ) / "GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float))
    t = pd.read_csv(Path(OUT_T) / "61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(Path(NPJ_OBJ) / "GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float))
    target = pd.read_csv(Path(OUT_T) / "98b_gse211785_tile_index.csv")
    target.attrs["E"] = np.load(Path(NPJ_OBJ) / "GSE211785/feats/phikon_raw.npy").astype(np.float32)
    assert len(target) == len(target.attrs["E"])
    return out, target


def per_donor(pred, target):
    frame = target[["donor", "sample", "score_full_resid"]].copy()
    frame["prediction"] = pred
    values = frame.groupby(["donor", "sample"], as_index=False).apply(
        lambda x: spearmanr(x.score_full_resid, x.prediction).statistic, include_groups=False)
    values.columns = ["donor", "sample", "spearman"]
    return values


def summary_row(model, pred, target):
    per = per_donor(pred, target)
    aucs = []
    for _, frame in target.assign(prediction=pred).groupby("sample"):
        threshold = np.quantile(frame.score_full_resid, 0.75)
        if (frame.score_full_resid > threshold).sum() > 3:
            aucs.append(roc_auc_score(frame.score_full_resid > threshold, frame.prediction))
    return dict(model=model, n_samples=target["sample"].nunique(), n_donors=target.donor.nunique(),
                spearman_pooled=spearmanr(target.score_full_resid, pred).statistic,
                spearman_per_sample_median=per.spearman.median(),
                spearman_per_donor_median=per.spearman.median(),
                auc_topquartile_median=np.median(aucs))


def paired_statistics(values):
    delta = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(delta, size=(N_BOOT, len(delta)), replace=True), axis=1)
    return pd.Series({
        "n_donors": len(delta), "median_delta": np.median(delta),
        "n_positive": int((delta > 0).sum()),
        "exact_one_sided_sign_p": binomtest(int((delta > 0).sum()), len(delta), 0.5,
                                             alternative="greater").pvalue,
        "boot_ci_lo": np.quantile(boot, 0.025), "boot_ci_hi": np.quantile(boot, 0.975),
    })


def main():
    start = time.time()
    recipe = json.loads((Path(OUT_T) / "97a_selected_recipe.json").read_text())["selected_overall"]
    assert recipe["config_id"] == "c06" and recipe["ensemble"] == "mean"
    assert recipe["adapted_weight"] == 1.0
    source, target = load_data()
    Xs_all = np.concatenate([source[c]["E"] for c in DEV])
    ys_all = np.concatenate([source[c]["y"] for c in DEV])
    scaler = StandardScaler().fit(Xs_all)
    Xs = scaler.transform(Xs_all).astype(np.float32)
    Xt = scaler.transform(target.attrs["E"]).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
    train_dan = training_module()

    predictions = {}
    kpmp_scaler = StandardScaler().fit(source["KPMP"]["E"])
    kpmp_ridge = RidgeCV(alphas=ALPHAS).fit(kpmp_scaler.transform(source["KPMP"]["E"]), source["KPMP"]["y"])
    predictions["zero_shot_kpmp"] = kpmp_ridge.predict(kpmp_scaler.transform(target.attrs["E"]))
    pooled = RidgeCV(alphas=ALPHAS).fit(Xs, ys_all)
    predictions["zero_shot_pooled"] = pooled.predict(Xt)
    for name, width, lam in [("dan_fixed_d256_lam1", 256, 1.0),
                             ("dan_selected_d512_lam3", 512, 3.0)]:
        P = np.stack([train_dan(Xs, yz, Xt, Xt, lam=lam, d=width, epochs=30, bs=1024,
                                lr=1e-3, seed=seed) for seed in SEEDS])
        predictions[name] = P.mean(0)
        print(f"Trained {name} ({time.time() - start:.0f}s)", flush=True)

    reference = np.empty(len(target))
    target_E = target.attrs["E"]
    donors = target.donor.to_numpy()
    for donor in np.unique(donors):
        train, test = donors != donor, donors == donor
        scaler_lo = StandardScaler().fit(target_E[train])
        model = RidgeCV(alphas=ALPHAS).fit(scaler_lo.transform(target_E[train]),
                                           target.score_full_resid.to_numpy()[train])
        reference[test] = model.predict(scaler_lo.transform(target_E[test]))
    predictions["within_LODO"] = reference

    summary = pd.DataFrame([summary_row(name, pred, target) for name, pred in predictions.items()])
    summary.to_csv(Path(OUT_T) / "98d_gse211785_validation_summary.csv", index=False)
    long_predictions = []
    donor_tables = {}
    for name, pred in predictions.items():
        frame = target[["donor", "sample", "barcode", "condition", "score_full_resid"]].copy()
        frame.attrs = {}
        frame.insert(0, "model", name)
        frame["prediction"] = pred
        long_predictions.append(frame)
        donor_tables[name] = per_donor(pred, target).set_index("donor").spearman
    pd.concat(long_predictions).to_csv(Path(OUT_T) / "98d_gse211785_predictions.csv", index=False)

    paired_rows = []
    for model in ["dan_selected_d512_lam3", "dan_fixed_d256_lam1"]:
        delta = donor_tables[model] - donor_tables["zero_shot_pooled"]
        stats = paired_statistics(delta.to_numpy())
        stats["comparison"] = model + " vs zero_shot_pooled"
        paired_rows.append(stats)
        for donor, value in delta.items():
            paired_rows.append(pd.Series({"comparison": model + " vs zero_shot_pooled",
                                          "donor": donor, "delta": value}))
    paired = pd.concat(paired_rows, axis=1).T
    paired.to_csv(Path(OUT_T) / "98d_gse211785_donor_paired.csv", index=False)
    print(summary.to_string(index=False))
    print(paired[paired.donor.isna()].to_string(index=False))
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
