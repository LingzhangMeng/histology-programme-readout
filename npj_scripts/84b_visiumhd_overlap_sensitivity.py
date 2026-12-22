#!/usr/bin/env python3
"""
84b_visiumhd_overlap_sensitivity.py — is the GSE317226 result (0.642) driven by spatially
overlapping pseudo-spots?

The 7 x 7 pseudo-spot grid of 83b has a 56 um pitch, but the tile is a 143.6 um field, so
neighbouring tiles overlap by ~2.5x and the labels are spatially autocorrelated. This re-runs
the frozen recipe (source = the three development cohorts pooled, DAN d=256, lambda = 1.0,
5-seed ensemble — the identical code path `77d.train_dan`) and scores the SAME predictions on
lattice subsamples of the pseudo-spots:

  all        every pseudo-spot (4,636)
  k=2        one quarter of the 7x7 grid ((row//2, col//2) == (0, 0)) — 112 um pitch
  k=3        one ninth  of the grid ((row//3, col//3) == (0, 0)) — 168 um pitch > 143.6 um
             field, i.e. the tiles of a k=3 subsample do NOT overlap

Per-section Spearman is recomputed on each subsample (median across the four sections), which is
the quantity 83e reports (0.642). Predictions are saved per pseudo-spot so the subsampling can be
audited.

Outputs (prefix 84b_):
  npj_tables/84b_gse317226_subset_validation.csv
  npj_tables/84b_gse317226_perspot_predictions.csv
Env : /home/meng/envs/spatial/bin/python (torch, GPU). Seeds = 0..4.
"""
from __future__ import annotations

import importlib
import os
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ  # noqa: E402

V = importlib.import_module("77d_gse307817_validation")
OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
COHORTS = ["KPMP", "GSE250138", "GSE304669"]


def main():
    t0 = time.time()
    co = V.load()
    idx = pd.read_csv(f"{OUT_T}/83c_gse317226_tile_index.csv")
    E = np.load(f"{OBJ}/GSE317226/feats/phikon_raw.npy").astype(np.float32)
    yt = idx.score_full_resid.to_numpy(float)
    st = idx.accession.astype(str).to_numpy()
    dn = idx.donor.astype(str).to_numpy()

    Xs = np.concatenate([co[c]["E"] for c in COHORTS])
    ys = np.concatenate([co[c]["y"] for c in COHORTS])
    sc = StandardScaler().fit(Xs)
    Xs_z = sc.transform(Xs).astype(np.float32)
    Xt = sc.transform(E).astype(np.float32)
    yz = ((ys - ys.mean()) / ys.std()).astype(np.float32)

    P = np.stack([V.train_dan(Xs_z, yz, Xt, Xt, lam=V.LAM, d=256, seed=sd) for sd in V.SEEDS])
    pred = P.mean(0)

    abc = idx.barcode.astype(str).str.split("_", expand=True).astype(int)
    idx = idx.assign(grid_row=abc[0], grid_col=abc[1])
    pd.DataFrame({"accession": idx.accession, "gsm": idx.gsm, "donor": idx.donor,
                  "barcode": idx.barcode, "grid_row": idx.grid_row, "grid_col": idx.grid_col,
                  "y": yt, "pred": pred, "pred_seed_sd": P.std(0)}).to_csv(
        f"{OUT_T}/84b_gse317226_perspot_predictions.csv", index=False)

    rows = []
    for name, mask in [("all", np.ones(len(idx), bool)),
                       ("k2_pitch112um", (idx.grid_row.to_numpy() % 2 == 0)
                        & (idx.grid_col.to_numpy() % 2 == 0)),
                       ("k3_pitch168um_nonoverlap", (idx.grid_row.to_numpy() % 3 == 0)
                        & (idx.grid_col.to_numpy() % 3 == 0))]:
        per = []
        for s in np.unique(st):
            m = mask & (st == s)
            if m.sum() > 5:
                per.append(V.metrics(pred[m], yt[m], st[m], dn[m])[0]["spearman_per_sample_median"])
        rows.append(dict(subset=name, n_spots=int(mask.sum()),
                         spots_per_section=round(float(mask.sum()) / len(np.unique(st)), 1),
                         per_section_median=round(float(np.median(per)), 4),
                         per_section_min=round(float(np.min(per)), 4),
                         per_section_max=round(float(np.max(per)), 4),
                         n_sections_scored=len(per)))
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_T}/84b_gse317226_subset_validation.csv", index=False)
    print(out.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
