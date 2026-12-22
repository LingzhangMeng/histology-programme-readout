#!/usr/bin/env python3
"""
84d_calibration.py — CALIBRATION of the fixed recipe: not only does the predicted score rank
spots correctly within a slide (the Spearman claim), is it on the right SCALE?

The manuscript quotes rank agreement (per-slide Spearman). A prediction-model reviewer asks the
next question: slope, intercept and R^2 of observed on predicted. This script recomputes the
frozen fixed recipe for all five human cohorts and measures, per cohort:

  * calibration slope / intercept / R^2 — OLS of the observed programme score on the predicted
    score, on the source-label scale (prediction * source sd + source mean);
  * calibration-in-the-large — mean(predicted) - mean(observed);
  * the same after removing the slide mean of both variables (WITHIN-SLIDE calibration — the
    scale the Spearman claim lives on; the between-slide component is only 5-23 level shifts);
  * the per-slide-mean calibration (n = slides) as the coarse between-slide check.

Protocol identical by construction to 76b / 77d / 83e / 86c: training (`train_dan`), metric
(`metrics`) and data loading (`load`) are imported from 77d, not copied. Development cohorts
(KPMP, GSE250138, GSE304669) use leave-one-cohort-out; the external cohorts (GSE307817,
GSE317226) use the three development cohorts pooled; the target labels are never used in
training (only the unlabeled target for the MK-MMD term).

Positive control (in-run): the recomputed per-slide Spearman median must reproduce the published
Phikon fixed-recipe numbers (76b 0.3776 / 0.4029 / 0.3582, 77d 0.5978, 83e 0.6424) to within
5e-3 — the script stops otherwise, so a silent feature or seed mismatch cannot pass.

Inputs:  npj_obj/<cohort>/feats/phikon_raw.npy + the per-spot score tables of 56a/57b/61b/77b/83c
Outputs (prefix 84d_):
  npj_tables/84d_calibration_summary.csv   cohort-level calibration numbers
  npj_tables/84d_calibration_perslide.csv  per-slide rho + mean observed/predicted score
                                           (feeds 86f, the KPMP clinical endpoint)
  npj_plots/84d_calibration.{pdf,jpeg}     five-panel figure (fig_common contract, 7.2 in)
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
from scipy import stats
from sklearn.preprocessing import StandardScaler

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ  # noqa: E402
import fig_common as FC  # noqa: E402  (journal style, 7.2-in guard, panel letters, qa)
import matplotlib.pyplot as plt  # noqa: E402  (backend already Agg via figure_style)

V = importlib.import_module("77d_gse307817_validation")
OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"

DEV = ["KPMP", "GSE250138", "GSE304669"]
EXT = ["GSE307817", "GSE317226"]
COHORTS = DEV + EXT
NICE = {"KPMP": "KPMP", "GSE250138": "GSE250138", "GSE304669": "GSE304669",
        "GSE307817": "GSE307817", "GSE317226": "GSE317226"}


def load():
    """Phikon features + label + slide/donor keys for all five cohorts (86c maps)."""
    co = V.load()
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_summary.csv")[["gsm", "title"]]
    kdon = dict(zip(ks.gsm.astype(str), ks.title.str.split("/").str[0]))
    gs = pd.read_csv(f"{OUT_T}/57a_gse250138_sample_summary.csv")[["accession", "sample"]]
    gdon = dict(zip(gs.accession.astype(str), gs["sample"].str.split("_").str[0]))
    co["KPMP"]["donor"] = np.array([kdon[str(g)] for g in co["KPMP"]["sample"]])
    co["GSE250138"]["donor"] = np.array([gdon[str(a)] for a in co["GSE250138"]["sample"]])

    i8 = pd.read_csv(f"{OUT_T}/83c_gse317226_tile_index.csv")
    co["GSE317226"] = dict(
        E=np.load(f"{OBJ}/GSE317226/feats/phikon_raw.npy").astype(np.float32),
        y=i8.score_full_resid.to_numpy(float),
        sample=i8.accession.astype(str).to_numpy(),
        donor=i8.donor.astype(str).to_numpy())

    for c in COHORTS:
        n = len(co[c]["y"])
        assert co[c]["E"].shape == (n, 768), (c, co[c]["E"].shape, n)
        assert len(co[c]["sample"]) == n == len(co[c]["donor"])
    return co


def published_fixed_recipe():
    """The published Phikon fixed-recipe per-slide medians, from the on-disk tables."""
    out = {}
    m76 = pd.read_csv(f"{OUT_T}/76b_dan_wide_confirm_summary.csv")
    s76 = m76[(m76.width == 256) & (m76.lam == 1.0)].set_index("target")
    for c in DEV:
        out[c] = float(s76.loc[c, "ens_spearman_per_sample"])
    d7 = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_summary.csv").set_index("model")
    out["GSE307817"] = float(d7.loc["dan_d256", "spearman_per_sample_median"])
    d8 = pd.read_csv(f"{OUT_T}/83e_gse317226_validation_summary.csv").set_index("model")
    out["GSE317226"] = float(d8.loc["dan_d256", "spearman_per_sample_median"])
    return out


def ols(x, y):
    """OLS of y on x -> (slope, intercept, R^2, n)."""
    r = stats.linregress(x, y)
    return dict(slope=round(float(r.slope), 4), intercept=round(float(r.intercept), 4),
                r2=round(float(r.rvalue ** 2), 4), n=int(len(x)))


def centred(v, sample):
    """Remove the per-slide mean (the within-slide scale the Spearman claim lives on)."""
    s = pd.Series(v)
    return (s - s.groupby(sample).transform("mean")).to_numpy()


def main():
    t0 = time.time()
    co = load()
    ref = published_fixed_recipe()

    rows, ps_rows, panels = [], [], {}

    for tgt in COHORTS:
        src = [c for c in DEV if c != tgt] if tgt in DEV else DEV
        protocol = "leave_one_cohort_out" if tgt in DEV else "pooled_source"
        Xs_all = np.concatenate([co[c]["E"] for c in src])
        ys_all = np.concatenate([co[c]["y"] for c in src])
        sc = StandardScaler().fit(Xs_all)
        Xs = sc.transform(Xs_all).astype(np.float32)
        Xt = sc.transform(co[tgt]["E"]).astype(np.float32)
        mu_s, sd_s = float(ys_all.mean()), float(ys_all.std())
        yz = ((ys_all - mu_s) / sd_s).astype(np.float32)
        yt, st, dn = co[tgt]["y"], co[tgt]["sample"], co[tgt]["donor"]

        P = np.stack([V.train_dan(Xs, yz, Xt, Xt, lam=V.LAM, d=256, seed=sd) for sd in V.SEEDS])
        pred_z = P.mean(0)                              # ensemble, z-scored source label space
        pred = pred_z * sd_s + mu_s                     # back to the label units

        met, _, _ = V.metrics(pred, yt, st, dn)
        got = met["spearman_per_sample_median"]
        assert abs(got - ref[tgt]) < 5e-3, (
            f"positive control failed for {tgt}: recomputed {got} vs published {ref[tgt]}")
        print(f"[{tgt:10s}] per-slide Spearman {got:+.4f} == published {ref[tgt]:+.4f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

        # per-slide Spearman is computed HERE, not taken from V.metrics: that helper's per_s
        # list silently SKIPS a slide whose label is constant, which would misalign any
        # positional zip of slides against values. The median is asserted to be the same.
        slide_rho = {}
        for sv in np.unique(st):
            m = st == sv
            r = float(stats.spearmanr(yt[m], pred[m]).statistic)
            assert np.isfinite(r), f"{tgt} slide {sv}: constant label or prediction"
            slide_rho[sv] = (r, int(m.sum()))
        assert abs(round(float(np.median([v[0] for v in slide_rho.values()])), 4) - got) < 1e-9, (
            f"{tgt}: per-slide median disagrees with V.metrics ({got})")   # got is rounded to 4 dp

        spot_cal = ols(pred, yt)                                        # per-spot
        yc, pc = centred(yt, st), centred(pred, st)
        within_cal = ols(pc, yc)                                        # within-slide
        sm_y = pd.Series(yt).groupby(st).mean()
        sm_p = pd.Series(pred).groupby(st).mean()
        slide_cal = ols(sm_p.to_numpy(), sm_y.to_numpy())               # slide means

        for sv, (rv, nsv) in slide_rho.items():
            m = st == sv
            ps_rows.append(dict(cohort=tgt, slide=sv, donor=dn[m][0],
                                n_spots=nsv, spearman=round(rv, 4),
                                label_mean=round(float(yt[m].mean()), 4),
                                pred_mean=round(float(pred[m].mean()), 4)))

        rows.append(dict(
            cohort=tgt, protocol=protocol, n_spots=int(len(yt)),
            n_slides=int(pd.Series(st).nunique()), n_donors=int(pd.Series(dn).nunique()),
            spearman_pooled=met["spearman_pooled"],
            spearman_per_slide_median=got,
            pred_scale_mu=round(mu_s, 4), pred_scale_sd=round(sd_s, 4),
            calib_slope=spot_cal["slope"], calib_intercept=spot_cal["intercept"],
            calib_r2=spot_cal["r2"],
            calib_in_the_large=round(float(pred.mean() - yt.mean()), 4),
            within_slide_slope=within_cal["slope"], within_slide_intercept=within_cal["intercept"],
            within_slide_r2=within_cal["r2"],
            slide_mean_slope=slide_cal["slope"], slide_mean_r2=slide_cal["r2"]))
        panels[tgt] = dict(pc=pc, yc=yc,
                           slope=within_cal["slope"], r2=within_cal["r2"])
        print(f"    calibration: slope {spot_cal['slope']:+.3f} intercept "
              f"{spot_cal['intercept']:+.3f} R2 {spot_cal['r2']:.3f} | within-slide slope "
              f"{within_cal['slope']:+.3f} R2 {within_cal['r2']:.3f} | CITL "
              f"{pred.mean() - yt.mean():+.3f}", flush=True)

    summ = pd.DataFrame(rows)
    summ.to_csv(f"{OUT_T}/84d_calibration_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/84d_calibration_perslide.csv", index=False)
    print("\n" + summ.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- figure
    FC.journal_style()
    col = {c: FC.CP["jama"][i] for i, c in enumerate(COHORTS)}   # 86c convention, 5 cohorts
    fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.15))
    for i, c in enumerate(COHORTS):
        a = ax[i]
        p, y = panels[c]["pc"], panels[c]["yc"]
        qs = np.quantile(p, np.linspace(0, 1, 11))
        qs[-1] += 1e-9
        b = np.clip(np.digitize(p, qs) - 1, 0, 9)
        bx, by, be = [], [], []
        for k in range(10):
            m = b == k
            if m.sum() > 20:
                bx.append(p[m].mean())
                by.append(y[m].mean())
                be.append(y[m].std() / np.sqrt(m.sum()))
        a.errorbar(bx, by, yerr=be, fmt="o", ms=2.4, lw=0.7, color=col[c],
                   ecolor=col[c], elinewidth=0.6, capsize=0)
        lim = float(np.nanmax(np.abs(np.concatenate([p, y])))) * 0.9
        a.plot([-lim, lim], [-lim, lim], color="0.75", lw=0.6, zorder=0)
        xs = np.array([-lim, lim])
        a.plot(xs, panels[c]["slope"] * xs, color="0.25", lw=0.7, ls="--", zorder=0)
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_title(NICE[c], loc="center", fontsize=6.2)
        a.text(0.03, 0.97, f"slope {panels[c]['slope']:.2f}\nR$^2$ {panels[c]['r2']:.2f}",
               transform=a.transAxes, va="top", ha="left", fontsize=5.4, color="0.25")
        if i == 0:
            a.set_ylabel("observed (slide-centred)")
        a.set_xlabel("predicted", fontsize=6)
        FC.panel(a, "abcde"[i], x=-0.22, y=1.12, size=8.0)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.20, top=0.86, wspace=0.34)
    FC.save(fig, "84d_calibration", tight=False)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
