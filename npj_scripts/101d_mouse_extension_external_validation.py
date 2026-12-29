#!/usr/bin/env python3
"""
101d_mouse_extension_external_validation.py — frozen external evaluation of two new mouse cohorts.

For GSE323994/GSE233512: original DAN d256/lambda1, development-selected DAN d512/lambda3,
KPMP-only and pooled ridge, and within-cohort leave-one-animal-out ridge. No new target labels enter
training, MMD, ensembling or model selection. Primary paired contrast = selected minus pooled ridge;
median delta, positive units, exact one-sided sign test and 5,000 unit-bootstrap CI are reported.
GSE323994 is sample-unit only because animal independence is not explicit; GSE233512 has four
explicitly numbered animals. Four-unit sign tests have a one-sided floor of 0.0625.

Outputs: npj_tables/101d_mouse_extension_{validation_summary,predictions,donor_paired}.csv.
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
COHORTS = ["GSE323994", "GSE233512"]
ALPHAS = np.logspace(-1, 4, 11)
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 5000


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_source():
    out = {}
    k = pd.read_csv(Path(OUT_T) / "56b_kpmp_tile_index.csv")
    ks = pd.read_csv(Path(OUT_T) / "56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], validate="one_to_one")
    out["KPMP"] = dict(E=np.load(Path(NPJ_OBJ) / "GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float))
    for cohort, file, obj in [("GSE250138", "57b_gse250138_tile_index.csv", "GSE250138"),
                              ("GSE304669", "61b_gse304669_tile_index.csv", "GSE304669")]:
        frame = pd.read_csv(Path(OUT_T) / file)
        out[cohort] = dict(E=np.load(Path(NPJ_OBJ) / f"{obj}/feats/phikon_raw.npy").astype(np.float32),
                           y=frame.score_full_resid.to_numpy(float))
    return out


def per_unit(pred, target):
    frame = target[["donor", "sample", "score_full_resid"]].copy()
    frame["prediction"] = pred
    rows = []
    for (donor, sample), group in frame.groupby(["donor", "sample"]):
        rows.append(dict(donor=donor, sample=sample,
                         spearman=spearmanr(group.score_full_resid, group.prediction).statistic))
    return pd.DataFrame(rows)


def summary(model, pred, target):
    per = per_unit(pred, target)
    aucs = []
    for _, group in target.assign(prediction=pred).groupby("sample"):
        threshold = np.quantile(group.score_full_resid, 0.75)
        if (group.score_full_resid > threshold).sum() > 3:
            aucs.append(roc_auc_score(group.score_full_resid > threshold, group.prediction))
    status = target.analysis_unit_status.iloc[0]
    return dict(model=model, analysis_unit_status=status, n_units=target.donor.nunique(),
                n_donors=target.donor.nunique() if status == "numbered_animal" else np.nan,
                spearman_pooled=spearmanr(target.score_full_resid, pred).statistic,
                spearman_per_sample_median=per.spearman.median(),
                auc_topquartile_median=np.median(aucs))


def paired_stats(delta):
    delta = np.asarray(delta, float)
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(delta, size=(N_BOOT, len(delta)), replace=True), axis=1)
    return dict(n_units=len(delta), median_delta=np.median(delta), n_positive=int((delta > 0).sum()),
                exact_one_sided_sign_p=binomtest(int((delta > 0).sum()), len(delta), 0.5,
                                                  alternative="greater").pvalue,
                boot_ci_lo=np.quantile(boot, 0.025), boot_ci_hi=np.quantile(boot, 0.975))


def main():
    start = time.time()
    recipe = json.loads((Path(OUT_T) / "97a_selected_recipe.json").read_text())["selected_overall"]
    assert recipe["config_id"] == "c06" and recipe["ensemble"] == "mean" and recipe["adapted_weight"] == 1
    source = load_source()
    train_dan = load_module("fixed_training", "77d_gse307817_validation.py").train_dan
    index = pd.read_csv(Path(OUT_T) / "101b_mouse_extension_tile_index.csv")
    Xs_all = np.concatenate([source[c]["E"] for c in DEV])
    ys_all = np.concatenate([source[c]["y"] for c in DEV])
    scaler = StandardScaler().fit(Xs_all)
    Xs = scaler.transform(Xs_all).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
    kpmp_scaler = StandardScaler().fit(source["KPMP"]["E"])
    kpmp = RidgeCV(alphas=ALPHAS).fit(kpmp_scaler.transform(source["KPMP"]["E"]), source["KPMP"]["y"])
    pooled = RidgeCV(alphas=ALPHAS).fit(Xs, ys_all)

    summaries, all_predictions, paired_output = [], [], []
    for cohort in COHORTS:
        target = index[index.cohort == cohort].reset_index(drop=True)
        E = np.load(Path(NPJ_OBJ) / f"{cohort}/feats/phikon_raw.npy").astype(np.float32)
        assert len(E) == len(target)
        Xt = scaler.transform(E).astype(np.float32)
        predictions = {
            "zero_shot_kpmp": kpmp.predict(kpmp_scaler.transform(E)),
            "zero_shot_pooled": pooled.predict(Xt),
        }
        for model, width, lam in [("dan_fixed_d256_lam1", 256, 1.0),
                                  ("dan_selected_d512_lam3", 512, 3.0)]:
            P = np.stack([train_dan(Xs, yz, Xt, Xt, lam=lam, d=width, epochs=30, bs=1024,
                                    lr=1e-3, seed=seed) for seed in SEEDS])
            predictions[model] = P.mean(0)
            print(f"{cohort}: trained {model} ({time.time() - start:.0f}s)", flush=True)
        reference = np.empty(len(target))
        donors = target.donor.to_numpy()
        for donor in np.unique(donors):
            train, test = donors != donor, donors == donor
            lo_scaler = StandardScaler().fit(E[train])
            model = RidgeCV(alphas=ALPHAS).fit(lo_scaler.transform(E[train]),
                                               target.score_full_resid.to_numpy()[train])
            reference[test] = model.predict(lo_scaler.transform(E[test]))
        predictions["within_LODO"] = reference
        per_tables = {}
        for model, pred in predictions.items():
            row = summary(model, pred, target)
            row["cohort"] = cohort
            summaries.append(row)
            frame = target[["cohort", "donor", "sample", "condition", "analysis_unit_status",
                            "barcode", "score_full_resid"]].copy()
            frame.attrs = {}
            frame.insert(0, "model", model)
            frame["prediction"] = pred
            all_predictions.append(frame)
            per_tables[model] = per_unit(pred, target).set_index("donor").spearman
        for model in ["dan_selected_d512_lam3", "dan_fixed_d256_lam1"]:
            delta = per_tables[model] - per_tables["zero_shot_pooled"]
            paired_output.append(dict(cohort=cohort,
                                      comparison=model + " vs zero_shot_pooled", **paired_stats(delta)))
            for donor, value in delta.items():
                paired_output.append(dict(cohort=cohort, comparison=model + " vs zero_shot_pooled",
                                          donor=donor, delta=value))
    pd.DataFrame(summaries).to_csv(Path(OUT_T) / "101d_mouse_extension_validation_summary.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        Path(OUT_T) / "101d_mouse_extension_predictions.csv", index=False)
    pd.DataFrame(paired_output).to_csv(Path(OUT_T) / "101d_mouse_extension_donor_paired.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(paired_output)[pd.DataFrame(paired_output).donor.isna()].to_string(index=False))
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
