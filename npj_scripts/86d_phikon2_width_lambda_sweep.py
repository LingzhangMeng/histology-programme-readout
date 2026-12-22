#!/usr/bin/env python3
"""
86d_phikon2_width_lambda_sweep.py — is the Phikon-v2 shortfall a hyperparameter mismatch?

`86c` showed that the frozen recipe (d = 256, λ = 1.0, 5-seed ensemble) does not transfer to a
second encoder: with Phikon-v2 features it reaches 0.338 / 0.297 / 0.295 in the three development
cohorts (2/5 over the 0.35 bar overall; the within-cohort ceilings are encoder-agnostic). Two
readings are possible:

  (a) a hyperparameter mismatch — d = 256 and λ = 1.0 were selected on Phikon's 768-d features
      (`76a`/`76b`); a 1024-d encoder may want a different width / MMD weight;
  (b) the encoder really does not adapt.

This is the `76a` grid repeated on the Phikon-v2 features: width d ∈ {128, 256, 512} × λ ∈
{0.1, 0.3, 1.0, 3.0}, everything else frozen (pooled raw source, StandardScaler on the source
rows, DAN, 30 epochs, MK-MMD RBF σ 1/2/4/8, Adam lr 1e-3, wd 1e-4, batch 1024, dropout 0.1,
5-seed prediction ensemble, per-slide Spearman median). Development cohorts are
leave-one-cohort-out (source = the other two); the two external cohorts use the pooled three-
cohort source. `train_dan` / `metrics` are imported from 77d, as in 86c/83e.

**This is a NEW selection, not the fixed recipe.** Any (d, λ) that wins here is chosen on the
three development cohorts with Phikon-v2 features; it must be reported as a per-encoder
re-selection, never as "the fixed recipe".

Outputs (prefix 86d_):
  npj_tables/86d_phikon2_sweep_summary.csv     cohort × width × lam
  (the width × λ heatmap figure is 86e_phikon2_sweep_figure.py, which reads this table)
Env : /home/meng/envs/spatial/bin/python (torch ROCm, GPU). Seeds = 0..4.
Parallelism: not needed — the adapters train on the GPU.
"""
from __future__ import annotations

import importlib
import os
import sys
import time

import numpy as np
import pandas as pd

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, SEED  # noqa: E402

V = importlib.import_module("77d_gse307817_validation")
C = importlib.import_module("86c_phikon2_fixed_recipe")
OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"

WIDTHS = [128, 256, 512]
LAMS = [0.1, 0.3, 1.0, 3.0]
COHORTS = C.COHORTS


def main():
    t0 = time.time()
    co = C.load()
    rows = []
    for tgt in COHORTS:
        src = [c for c in C.DEV if c != tgt] if tgt in C.DEV else C.DEV
        protocol = "leave_one_cohort_out" if tgt in C.DEV else "pooled_source"
        Xs_all = np.concatenate([co[c]["E"] for c in src])
        ys_all = np.concatenate([co[c]["y"] for c in src])
        sc = V.StandardScaler().fit(Xs_all)
        Xs = sc.transform(Xs_all).astype(np.float32)
        Xt = sc.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
        yt, st, dn = co[tgt]["y"], co[tgt]["sample"], co[tgt]["donor"]
        for d in WIDTHS:
            for lam in LAMS:
                P = np.stack([V.train_dan(Xs, yz, Xt, Xt, lam=lam, d=d, seed=sd)
                              for sd in V.SEEDS])
                ens = P.mean(0)
                met, per_s, _ = V.metrics(ens, yt, st, dn)
                indiv = [V.metrics(P[i], yt, st, dn)[0]["spearman_per_sample_median"]
                         for i in range(len(V.SEEDS))]
                rows.append(dict(cohort=tgt, protocol=protocol, width=d, lam=lam,
                                 indiv_mean=round(float(np.mean(indiv)), 4),
                                 indiv_sd=round(float(np.std(indiv)), 4),
                                 ens_spearman_per_sample=met["spearman_per_sample_median"],
                                 ens_spearman_pooled=met["spearman_pooled"],
                                 n_slides=int(len(np.unique(st)))))
                print(f"[86d] {tgt:10s} d={d:3d} lam={lam:<4} ens {met['spearman_per_sample_median']:+.3f} "
                      f"(indiv {np.mean(indiv):+.3f}±{np.std(indiv):.3f})  [{time.time() - t0:.0f}s]",
                      flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/86d_phikon2_sweep_summary.csv", index=False)

    # ---- which configs clear the 0.35 bar in all three development cohorts?
    bar = 0.35
    dev = df[df.cohort.isin(C.DEV)]
    pivot = dev.pivot_table(index=["width", "lam"], columns="cohort",
                            values="ens_spearman_per_sample")
    pivot["n_pass_dev"] = (pivot[C.DEV] >= bar).sum(axis=1)
    pivot = pivot.sort_values(["n_pass_dev"], ascending=False)
    print("\nDevelopment cohorts (leave-one-cohort-out), v2 features:\n"
          + pivot.round(3).to_string())
    print("\nBest config per cohort:")
    print(df.loc[df.groupby("cohort").ens_spearman_per_sample.idxmax()]
            .to_string(index=False), flush=True)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
