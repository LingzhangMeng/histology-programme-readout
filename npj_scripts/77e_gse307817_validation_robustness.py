#!/usr/bin/env python3
"""
77e_gse307817_validation_robustness.py — the two robustness items that 77d only printed.

77d reported the fixed recipe (DAN d=256, lambda=1.0, 5-seed ensemble) on the never-used cohort
GSE307817 at per-section Spearman median 0.598, but two things were never stored in a table:

  1. the per-seed spread of the 5-seed ensemble (printed 0.556 +- 0.020) -> 77e_gse307817_perseed.csv
  2. a null for the 0.598 -> a WITHIN-SECTION label shuffle: the molecular label is permuted over
     the spots of each section, so every section keeps its own label distribution, its own depth
     and its own reliability; only the spot-to-spot assignment is destroyed. Under that null the
     per-section Spearman median is centred on 0. -> 77e_gse307817_robustness_summary.csv

The script re-trains the identical 5 adapters through 77d.train_dan (imported, not copied) and
gates itself on an in-run positive control: the re-trained ensemble must reproduce the on-disk
77d per-section median (|delta| <= 5e-3), otherwise it aborts and writes nothing.

Outputs (prefix 77e_):
  npj_tables/77e_gse307817_perseed.csv
  npj_tables/77e_gse307817_robustness_summary.csv
  npj_plots/77e_gse307817_robustness.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch, GPU). Seeds = 0..4; shuffle rng seed = SEED.
Parallelism: not needed — the adapters train on the GPU and the shuffle null is 200 x 12 ranks.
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

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_sys = sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE, SEED  # noqa: E402

V = importlib.import_module("77d_gse307817_validation")  # the verified 77d data/metric/training code

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
N_SHUFFLE = 200
TOL = 5e-3


def main():
    t0 = time.time()
    co = V.load()
    tgt = co[V.NEW]
    yt, st, dn = tgt["y"], tgt["sample"], tgt["donor"]

    Xs_all = np.concatenate([co[c]["E"] for c in V.COHORTS[:-1]])
    ys_all = np.concatenate([co[c]["y"] for c in V.COHORTS[:-1]])
    sc = StandardScaler().fit(Xs_all)
    Xs = sc.transform(Xs_all).astype(np.float32)
    Xt = sc.transform(tgt["E"]).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)

    on_disk = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_summary.csv").set_index("model")
    ref = float(on_disk.loc["dan_d256", "spearman_per_sample_median"])
    ref_zero = float(on_disk.loc["zero_shot_kpmp", "spearman_per_sample_median"])

    # ---- 1. per-seed spread of the fixed recipe (77d.train_dan verbatim, d=256, lambda=1.0)
    P = np.stack([V.train_dan(Xs, yz, Xt, Xt, lam=V.LAM, d=256, seed=sd) for sd in V.SEEDS])
    rows, per_slide = [], []
    for i, sd in enumerate(V.SEEDS):
        met, per_s, _ = V.metrics(P[i], yt, st, dn)
        met.update(model="dan_d256", width=256, seed=sd)
        rows.append(met)
        print(f"  seed {sd}: per-section median {met['spearman_per_sample_median']:+.4f} "
              f"(pooled {met['spearman_pooled']:+.4f})", flush=True)
        for sv, rho in zip(np.unique(st), per_s):
            per_slide.append(dict(model="dan_d256", seed=sd, sample=sv, spearman=round(float(rho), 4)))
    seeds = pd.DataFrame(rows)[["model", "width", "seed", "spearman_pooled",
                               "spearman_per_sample_median", "spearman_per_donor_median",
                               "auc_topquartile_median", "between_sample"]]
    seeds.to_csv(f"{OUT_T}/77e_gse307817_perseed.csv", index=False)
    pd.DataFrame(per_slide).to_csv(f"{OUT_T}/77e_gse307817_perseed_per_section.csv", index=False)

    pred = P.mean(0)
    met_ens, _, _ = V.metrics(pred, yt, st, dn)
    obs = met_ens["spearman_per_sample_median"]
    print(f"\n[control] re-trained ensemble per-section median = {obs:.4f} "
          f"(on-disk 77d = {ref:.4f})", flush=True)
    if abs(obs - ref) > TOL:
        raise SystemExit(f"[ABORT] the re-trained ensemble does not reproduce 77d "
                         f"({obs:.4f} vs {ref:.4f}) — nothing written beyond the per-seed table")

    # the canonical zero-shot reference (KPMP ridge), for a like-for-like null
    sk = StandardScaler().fit(co["KPMP"]["E"])
    rk = RidgeCV(alphas=V.ALPHAS).fit(sk.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    pred_zero = rk.predict(sk.transform(tgt["E"]))
    met_zero = V.metrics(pred_zero, yt, st, dn)[0]
    obs_zero = met_zero["spearman_per_sample_median"]

    # ---- 2. within-section label-shuffle null
    rng = np.random.default_rng(SEED)
    idx = [np.flatnonzero(st == s) for s in np.unique(st)]
    nulls = []
    for it in range(N_SHUFFLE):
        ysh = yt.copy()
        for ix in idx:
            ysh[ix] = rng.permutation(yt[ix])
        nulls.append((V.metrics(pred, ysh, st, dn)[0]["spearman_per_sample_median"],
                      V.metrics(pred_zero, ysh, st, dn)[0]["spearman_per_sample_median"]))
        if (it + 1) % 50 == 0:
            print(f"  shuffle {it + 1}/{N_SHUFFLE}", flush=True)
    nl = pd.DataFrame(nulls, columns=["dan_d256", "zero_shot_kpmp"])
    nl.insert(0, "permutation", np.arange(N_SHUFFLE))
    nl.to_csv(f"{OUT_T}/77e_gse307817_shufflenull_draws.csv", index=False)

    obs_by_model = dict(dan_d256=obs, zero_shot_kpmp=obs_zero)
    smry = []
    for m in ["dan_d256", "zero_shot_kpmp"]:
        v = nl[m].to_numpy()
        smry.append(dict(model=m,
                         observed=round(float(obs_by_model[m]), 4),
                         null_mean=round(float(v.mean()), 4),
                         null_sd=round(float(v.std(ddof=1)), 4),
                         null_q95=round(float(np.quantile(v, 0.95)), 4),
                         null_max=round(float(v.max()), 4),
                         n_perm=N_SHUFFLE,
                         p_empirical=round(float((1 + (v >= obs_by_model[m]).sum())
                                                 / (1 + N_SHUFFLE)), 4)))
    smry = pd.DataFrame(smry)
    smry["seeds_mean"] = round(float(seeds.spearman_per_sample_median.mean()), 4)
    smry["seeds_sd"] = round(float(seeds.spearman_per_sample_median.std(ddof=1)), 4)
    smry["seeds_min"] = round(float(seeds.spearman_per_sample_median.min()), 4)
    smry["seeds_max"] = round(float(seeds.spearman_per_sample_median.max()), 4)
    smry.to_csv(f"{OUT_T}/77e_gse307817_robustness_summary.csv", index=False)
    print("\n" + smry.to_string(index=False), flush=True)

    # ------------------------------------------------------------------ figure
    sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    import figure_style  # noqa: F401  (already imported at module level)
    import matplotlib as _mpl
    _mpl.rcParams.update({"font.family": "sans-serif",
                          "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                          "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
                          "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
                          "legend.fontsize": 5.6, "axes.linewidth": 0.6,
                          "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                          "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))

    # a) per-seed per-section median vs the ensemble
    a = ax[0]
    sv_ = seeds.spearman_per_sample_median.to_numpy()
    a.scatter(seeds.seed, sv_, s=42, color=CP["jama"][0], zorder=3, label="individual seed")
    a.hlines(sv_.mean(), -0.4, len(sv_) - 0.6, color=CP["jama"][3], lw=1.6,
             label=f"seed mean {sv_.mean():.3f}")
    a.hlines(obs, -0.4, len(sv_) - 0.6, color="k", ls="--", lw=1.0, label=f"ensemble {obs:.3f}")
    a.axhline(0.35, color="0.5", ls=":", lw=0.9)
    a.set_xticks(seeds.seed); a.set_xlabel("seed"); a.set_ylim(0, 0.75)
    a.set_ylabel("per-section Spearman (median)")
    a.set_title(f"a  per-seed spread (n = {len(sv_)})")
    a.legend(fontsize=6.5, frameon=False, loc="lower right")

    # b) the null: within-section label shuffle
    b = ax[1]
    v = nl["dan_d256"].to_numpy()
    b.hist(v, bins=30, color=CP["jama"][1], alpha=0.85, edgecolor="white", lw=0.4)
    b.axvline(obs, color="k", lw=1.4)
    b.annotate(f"observed {obs:.3f}", xy=(obs, b.get_ylim()[1] * 0.85), rotation=90,
               ha="right", va="top", fontsize=7)
    b.axvline(0.35, color="0.5", ls=":", lw=0.9)
    b.set_xlabel("per-section Spearman (median), within-section shuffled labels")
    b.set_ylabel("permutations")
    b.set_title(f"b  within-section shuffle null ({N_SHUFFLE})")

    # c) observed vs null for both models
    c = ax[2]
    xx = np.arange(2)
    obs_vals = [obs, obs_zero]
    c.bar(xx - 0.18, obs_vals, width=0.36, color=[CP["jama"][3], CP["jama"][0]],
          label="observed")
    c.bar(xx + 0.18, smry.set_index("model").loc[["dan_d256", "zero_shot_kpmp"], "null_q95"],
          width=0.36, color="0.75", label="shuffle null 95th pct")
    c.axhline(0.35, color="0.5", ls=":", lw=0.9)
    c.set_xticks(xx); c.set_xticklabels(["fixed recipe\n(DAN d=256)", "zero-shot\n(KPMP ridge)"])
    c.set_ylabel("per-section Spearman (median)")
    c.set_title("c  observed vs shuffle null")
    c.legend(fontsize=6.5, frameon=False)

    fig.tight_layout()
    fig.savefig(f"{OUT_P}/77e_gse307817_robustness.pdf")
    fig.savefig(f"{OUT_P}/77e_gse307817_robustness.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    import fig_common as _FC
    _FC.qa("77e_gse307817_robustness")

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
