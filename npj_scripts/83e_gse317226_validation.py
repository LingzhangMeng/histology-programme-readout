#!/usr/bin/env python3
"""
83e_gse317226_validation.py — the FIXED RECIPE on a fifth human cohort (GSE317226, Visium HD).

Source = the three development cohorts pooled (KPMP + GSE250138 + GSE304669) with the recipe
frozen as in 76b/77d: pooled raw Phikon features, StandardScaler on the source rows, DAN adapter
(hidden d = 256, λ = 1.0, 30 epochs, MK-MMD RBF σ 1/2/4/8, Adam lr 1e-3, wd 1e-4, batch 1024,
dropout 0.1), 5-seed prediction ensemble (seeds 0–4). Target = GSE317226, never used in
development and unlabeled for the MMD term.

References on the same cohort: the KPMP ridge zero-shot, the 3-cohort pooled ridge zero-shot,
and the cohort's own leave-one-donor-out ridge (ceiling, 4 donors). Training code, metric and
data loading are imported from 77d (not copied), so the recipe is identical by construction.

Outputs (prefix 83e_):
  npj_tables/83e_gse317226_validation_summary.csv
  npj_tables/83e_gse317226_validation_persample.csv
Env : /home/meng/envs/spatial/bin/python (torch, GPU). Seeds = 0..4.
Parallelism: not needed — the adapters train on the GPU.
"""
from __future__ import annotations

import importlib
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ, SEED  # noqa: E402

V = importlib.import_module("77d_gse307817_validation")
OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
NEW = "GSE317226"
COHORTS = ["KPMP", "GSE250138", "GSE304669"]


def main():
    t0 = time.time()
    co = V.load()
    idx = pd.read_csv(f"{OUT_T}/83c_gse317226_tile_index.csv")
    E = np.load(f"{OBJ}/GSE317226/feats/phikon_raw.npy").astype(np.float32)
    assert len(E) == len(idx), (E.shape, idx.shape)
    tgt = dict(E=E, y=idx.score_full_resid.to_numpy(float),
               sample=idx.accession.astype(str).to_numpy(),
               donor=idx.donor.astype(str).to_numpy())
    yt, st, dn = tgt["y"], tgt["sample"], tgt["donor"]
    print(f"[in] target {NEW}: {len(yt)} spots, {len(np.unique(st))} sections, "
          f"{len(np.unique(dn))} donors", flush=True)

    Xs_all = np.concatenate([co[c]["E"] for c in COHORTS])
    ys_all = np.concatenate([co[c]["y"] for c in COHORTS])
    sc = StandardScaler().fit(Xs_all)
    Xs = sc.transform(Xs_all).astype(np.float32)
    Xt = sc.transform(tgt["E"]).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)

    rows, ps_rows = [], []

    def add(name, pred):
        met, per_s, _ = V.metrics(pred, yt, st, dn)
        met["model"] = name
        rows.append(met)
        for sv, rho in zip(np.unique(st), per_s):
            ps_rows.append(dict(model=name, sample=sv, spearman=round(float(rho), 4)))
        print(f"[{name:18s}] pooled={met['spearman_pooled']:+.3f} "
              f"per-section={met['spearman_per_sample_median']:+.3f} "
              f"AUC={met['auc_topquartile_median']:.3f}", flush=True)

    sk = StandardScaler().fit(co["KPMP"]["E"])
    rk = RidgeCV(alphas=V.ALPHAS).fit(sk.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    add("zero_shot_kpmp", rk.predict(sk.transform(tgt["E"])))
    rp = RidgeCV(alphas=V.ALPHAS).fit(sc.transform(Xs_all), ys_all)
    add("zero_shot_pooled", rp.predict(sc.transform(tgt["E"])))

    P = np.stack([V.train_dan(Xs, yz, Xt, Xt, lam=V.LAM, d=256, seed=sd) for sd in V.SEEDS])
    indiv = [V.metrics(P[i], yt, st, dn)[0]["spearman_per_sample_median"] for i in range(len(V.SEEDS))]
    add("dan_d256", P.mean(0))
    print(f"    (individual seeds: {np.mean(indiv):+.3f} ± {np.std(indiv):.3f})", flush=True)

    p = np.empty(len(yt))
    for b in np.unique(dn):
        tr, te = dn != b, dn == b
        sb = StandardScaler().fit(tgt["E"][tr])
        mb = RidgeCV(alphas=V.ALPHAS).fit(sb.transform(tgt["E"][tr]), yt[tr])
        p[te] = mb.predict(sb.transform(tgt["E"][te]))
    add("within_LODO", p)

    df = pd.DataFrame(rows)[["model", "spearman_pooled", "spearman_per_sample_median",
                             "spearman_per_donor_median", "auc_topquartile_median",
                             "between_sample"]]
    df.to_csv(f"{OUT_T}/83e_gse317226_validation_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/83e_gse317226_validation_persample.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
