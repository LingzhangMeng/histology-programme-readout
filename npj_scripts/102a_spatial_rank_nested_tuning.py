#!/usr/bin/env python3
"""
102a_spatial_rank_nested_tuning.py — eight-candidate spatial/rank-aligned development selection.

Implements npj_docs/SPATIAL_RANK_TUNING_PROTOCOL.md. Only KPMP, GSE250138 and GSE304669 are read.
Eight candidates cross original/spatially denoised source labels, MSE+MMD versus an additional
within-section pairwise logistic ranking loss (beta=1), and widths/lambdas 256/1 versus 512/3.
Five seeds, fixed architecture and training details otherwise. Inner leave-one-source-cohort-out
selection precedes outer evaluation; a separate full development LOCO grid selects one final recipe.

Outputs: npj_tables/102a_candidate_definitions.csv, 102a_inner_scores.csv,
         102a_final_development_scores.csv, 102a_nested_outer_scores.csv, 102a_selected_recipe.json.
Resume arrays: npj_obj/spatial_rank_tuning/. NPJ_TUNE_SMOKE=1 runs candidates 1/8 with seed 0 only.
Env: HF_HUB_OFFLINE=1 MIOPEN_FIND_MODE=FAST /home/meng/envs/spatial/bin/python.
Parallelism: one GPU training stream.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from config import NPJ_OBJ, OUT_T

DEV = ["KPMP", "GSE250138", "GSE304669"]
EXPECTED_CONTROL = {"KPMP": 0.3778, "GSE250138": 0.4034, "GSE304669": 0.3583}
SMOKE = os.environ.get("NPJ_TUNE_SMOKE") == "1"


def candidates():
    rows = []
    i = 0
    for label in ["raw", "spatial"]:
        for objective in ["mse", "mse_rank"]:
            for width, lam in [(256, 1.0), (512, 3.0)]:
                i += 1
                rows.append(dict(candidate_id=f"k{i:02d}", label=label, objective=objective,
                                 width=width, lam=lam, rank_beta=1.0 if objective == "mse_rank" else 0.0))
    return rows


def training_helpers():
    path = Path(__file__).with_name("77d_gse307817_validation.py")
    spec = importlib.util.spec_from_file_location("training_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Enc, module.mmd_rbf


def load_data():
    out = {}
    k = pd.read_csv(Path(OUT_T) / "56b_kpmp_tile_index.csv")
    coordinates = pd.read_csv(Path(OUT_T) / "56a_kpmp_spot_scores.csv",
                              usecols=["gsm", "barcode", "array_row", "array_col"])
    k = k.merge(coordinates, on=["gsm", "barcode"], validate="one_to_one")
    out["KPMP"] = dict(E=np.load(Path(NPJ_OBJ) / "GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float), sample=k.gsm.astype(str).to_numpy(),
                       row=k.array_row.to_numpy(int), col=k.array_col.to_numpy(int))
    for cohort, file in [("GSE250138", "57b_gse250138_tile_index.csv"),
                         ("GSE304669", "61b_gse304669_tile_index.csv")]:
        frame = pd.read_csv(Path(OUT_T) / file)
        out[cohort] = dict(E=np.load(Path(NPJ_OBJ) / f"{cohort}/feats/phikon_raw.npy").astype(np.float32),
                           y=frame.score_full_resid.to_numpy(float),
                           sample=frame.accession.astype(str).to_numpy(),
                           row=frame.array_row.to_numpy(int), col=frame.array_col.to_numpy(int))
    assert set(out) == set(DEV)
    for data in out.values():
        assert len(data["E"]) == len(data["y"]) == len(data["sample"])
        assert np.isfinite(data["E"]).all() and np.isfinite(data["y"]).all()
    return out


def spatial_score(y, sample, row, col):
    result = np.asarray(y, float).copy()
    isolated = 0
    for section in np.unique(sample):
        idx = np.flatnonzero(sample == section)
        lookup = {(int(row[i]), int(col[i])): i for i in idx}
        for i in idx:
            r, c = int(row[i]), int(col[i])
            neighbours = [lookup[key] for key in
                          [(r, c - 2), (r, c + 2), (r - 1, c - 1), (r - 1, c + 1),
                           (r + 1, c - 1), (r + 1, c + 1)] if key in lookup]
            if neighbours:
                result[i] = 0.5 * y[i] + 0.5 * np.mean(y[neighbours])
            else:
                isolated += 1
    return result, isolated


def train_candidate(Xs, ys, source_sample, Xt, candidate, seed, helpers):
    Enc, mmd_rbf = helpers
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Enc(Xs.shape[1], candidate["width"]).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xs_t = torch.tensor(Xs, device=device)
    ys_t = torch.tensor(ys, device=device)
    Xt_t = torch.tensor(Xt, device=device)
    ns, nt = len(Xs), len(Xt)
    beta = candidate["rank_beta"]
    for _ in range(30):
        net.train()
        permutation = torch.randperm(ns, device=device)
        for i in range(0, ns, 1024):
            ib = permutation[i:i + 1024]
            jb = torch.randint(0, nt, (min(1024, nt),), device=device)
            prediction, fs = net(Xs_t[ib])
            _, ft = net(Xt_t[jb])
            loss = nn.functional.mse_loss(prediction, ys_t[ib]) + candidate["lam"] * mmd_rbf(fs, ft)
            if beta:
                sections = source_sample[ib.detach().cpu().numpy()]
                pair_losses = []
                for section in np.unique(sections):
                    local = torch.from_numpy(np.flatnonzero(sections == section)).to(device)
                    if len(local) < 2:
                        continue
                    a, b = torch.triu_indices(len(local), len(local), offset=1, device=device)
                    direction = torch.sign(ys_t[ib][local[a]] - ys_t[ib][local[b]])
                    keep = direction != 0
                    if keep.any():
                        difference = prediction[local[a]] - prediction[local[b]]
                        pair_losses.append(nn.functional.softplus(-direction[keep] * difference[keep]).mean())
                if pair_losses:
                    loss = loss + beta * torch.stack(pair_losses).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xt, device=device))[0].cpu().numpy()


def per_section(y, prediction, sample):
    values = []
    for section in np.unique(sample):
        keep = sample == section
        if len(np.unique(y[keep])) > 1 and len(np.unique(prediction[keep])) > 1:
            values.append(spearmanr(y[keep], prediction[keep]).statistic)
    return float(np.median(values))


def main():
    start = time.time()
    helpers = training_helpers()
    co = load_data()
    grid = candidates()
    seeds = [0] if SMOKE else [0, 1, 2, 3, 4]
    if SMOKE:
        grid = [grid[0], grid[7]]
    output = Path(NPJ_OBJ) / ("spatial_rank_tuning_smoke" if SMOKE else "spatial_rank_tuning")
    output.mkdir(parents=True, exist_ok=True)
    tables = output if SMOKE else Path(OUT_T)
    pd.DataFrame(grid).to_csv(tables / "102a_candidate_definitions.csv", index=False)
    isolated = {}
    for cohort, data in co.items():
        data["spatial_y"], isolated[cohort] = spatial_score(
            data["y"], data["sample"], data["row"], data["col"])
    print(f"Isolated source spots retaining original labels: {isolated}", flush=True)

    inner_rows, final_rows = [], []

    def fold_predictions(candidate, sources, target, design):
        cache = output / design / candidate["candidate_id"]
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{target}_seeds_{seeds[0]}-{seeds[-1]}.npz"
        if path.exists():
            return np.load(path)["P"]
        X = np.concatenate([co[c]["E"] for c in sources])
        y_original = np.concatenate([co[c]["y"] for c in sources])
        y_spatial = np.concatenate([co[c]["spatial_y"] for c in sources])
        source_sample = np.concatenate([co[c]["sample"] for c in sources])
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X).astype(np.float32)
        Xt = scaler.transform(co[target]["E"]).astype(np.float32)
        selected_y = y_original if candidate["label"] == "raw" else y_spatial
        yz = ((selected_y - selected_y.mean()) / selected_y.std()).astype(np.float32)
        P = np.stack([train_candidate(Xs, yz, source_sample, Xt, candidate, seed, helpers)
                      for seed in seeds])
        np.savez_compressed(path, P=P)
        return P

    for outer in DEV:
        sources = [c for c in DEV if c != outer]
        candidate_inner = []
        for candidate in grid:
            scores = []
            for inner in sources:
                train_sources = [c for c in sources if c != inner]
                P = fold_predictions(candidate, train_sources, inner, "inner")
                rho = per_section(co[inner]["y"], P.mean(0), co[inner]["sample"])
                scores.append(rho)
                inner_rows.append(dict(outer=outer, inner=inner, **candidate, spearman=rho))
            candidate_inner.append((min(scores), np.mean(scores), candidate["candidate_id"]))
        selected = sorted(candidate_inner, key=lambda x: (-x[0], -x[1], x[2]))[0][2]
        print(f"Outer {outer}: inner-selected {selected}", flush=True)

    for candidate in grid:
        for target in DEV:
            sources = [c for c in DEV if c != target]
            P = fold_predictions(candidate, sources, target, "final")
            rho = per_section(co[target]["y"], P.mean(0), co[target]["sample"])
            final_rows.append(dict(target=target, **candidate, spearman=rho))
            pd.DataFrame(final_rows).to_csv(tables / "102a_final_development_scores.csv", index=False)
            print(f"Final development {candidate['candidate_id']} {target}: {rho:.4f} "
                  f"({time.time() - start:.0f}s)", flush=True)

    inner = pd.DataFrame(inner_rows)
    final = pd.DataFrame(final_rows)
    summary = final.groupby("candidate_id", as_index=False).agg(
        min_spearman=("spearman", "min"), mean_spearman=("spearman", "mean"))
    definitions = pd.DataFrame(grid)
    summary = summary.merge(definitions, on="candidate_id")
    summary = summary.sort_values(["min_spearman", "mean_spearman", "candidate_id"],
                                  ascending=[False, False, True]).reset_index(drop=True)
    summary["selection_rank"] = np.arange(1, len(summary) + 1)
    outer_rows = []
    for outer in DEV:
        sub = inner[inner.outer == outer]
        inner_summary = sub.groupby("candidate_id").spearman.agg(["min", "mean"]).reset_index()
        inner_summary = inner_summary.merge(definitions, on="candidate_id")
        selected = inner_summary.sort_values(["min", "mean", "candidate_id"],
                                             ascending=[False, False, True]).iloc[0].candidate_id
        rho = float(final[(final.target == outer) & (final.candidate_id == selected)].spearman.iloc[0])
        outer_rows.append(dict(outer=outer, selected_candidate=selected, spearman=rho))
    outer_frame = pd.DataFrame(outer_rows)
    outer_frame.to_csv(tables / "102a_nested_outer_scores.csv", index=False)
    selected_record = summary.iloc[0].to_dict()
    control = summary[summary.candidate_id == "k01"].iloc[0].to_dict()
    result = dict(protocol="npj_docs/SPATIAL_RANK_TUNING_PROTOCOL.md", development_cohorts=DEV,
                  external_cohorts_used=[], seeds=seeds, selected=selected_record,
                  fixed_control=control, nested_outer=outer_rows,
                  validation_status="development_selection_only")
    (tables / "102a_selected_recipe.json").write_text(json.dumps(
        result, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    print(summary[["selection_rank", "candidate_id", "label", "objective", "width", "lam",
                   "min_spearman", "mean_spearman"]].to_string(index=False))
    print(outer_frame.to_string(index=False))
    if "k01" in set(final.candidate_id):
        control_values = final[final.candidate_id == "k01"].set_index("target").spearman
        differences = {c: abs(control_values[c] - EXPECTED_CONTROL[c]) for c in DEV}
        print(f"Fixed-control absolute differences: {differences}", flush=True)
        assert max(differences.values()) < 0.05
    print(f"Done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
