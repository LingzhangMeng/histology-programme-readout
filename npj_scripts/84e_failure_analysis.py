#!/usr/bin/env python3
"""
84e_failure_analysis.py — are the slides that miss the 0.35 bar explained by anything measured?

The cohort MEDIANS clear the pre-declared 0.35 bar in all five cohorts, but the slide-level
scatter is wide: 22 of the 66 slides sit below the bar and 1 is negative (the GSE304669 control
biopsy, -0.0042). A reviewer's fair worry is "the cohort medians are carried by a few good
slides". This script asks whether the below-bar slides are distinguishable on the covariates
already on disk:

  * n spots (tile count)                         56a / 57a / 61a / 77a / 83b summaries
  * mean programme score (label level)           same
  * depth confound Spearman(score, log counts)   same (depth_rho)
  * label reliability, split-half binomial r     70a (sqrt -> the coherence ceiling)
  * colour distance to the KPMP centroid         61d (GSE250138, GSE304669 only)
  * physical scale (um/px at hires)              61b / 77b / 83c geometry
  * on-tissue fraction of the spot centres       61b / 77b / 83c geometry
  * immune content is NOT measured here — no per-slide immune score table exists

Everything is read from npj_tables (no re-embedding, no re-training). Associations are Spearman
with a bootstrap 95 % CI (seed 0); the failing slides are also reported as within-cohort
percentiles, so a slide that is merely extreme on a small cohort cannot be over-read.

Headline slides reported in panel c: the negative GSE304669 control biopsy
(GSM9155022_control_58055) and the one GSE307817 section below the bar (0.3417). Every below-bar
slide is in the CSV, not just these two.

Cohort constants documented in the handoff (not per-slide on disk): KPMP full-res 0.641 um/px,
GSE250138 hires 3.57 um/px — recorded with geom_source = "cohort_constant" so they are never
confused with the measured per-slide geometry.

Inputs : the per-slide tables named above (npj_tables/)
Outputs (prefix 84e_):
  npj_tables/84e_failure_slide_profile.csv      one row per slide, all covariates + flags
  npj_tables/84e_failure_covariate_association.csv
  npj_plots/84e_failure_analysis.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seed = 0 (bootstrap).
Parallelism: not needed — 66 slides x 7 covariates, <1 s.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, SEED  # noqa: E402
import fig_common as FC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
BAR = 0.35
N_BOOT = 2000

COHORTS = ["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226"]
SHORT = {"KPMP": "KPMP", "GSE250138": "GSE250138", "GSE304669": "GSE304669",
         "GSE307817": "GSE307817", "GSE317226": "GSE317226"}
# documented per-cohort constants (handoff 6 · Key resources; not per-slide on disk)
GEOM_CONST = {"KPMP": dict(um_per_px_hires=0.641, crop_px=np.nan, on_tissue_frac=np.nan),
              "GSE250138": dict(um_per_px_hires=3.57, crop_px=40.0, on_tissue_frac=np.nan)}


def rho_table():
    """Per-slide Spearman of the FIXED RECIPE (Phikon) for all five cohorts."""
    rows = []
    d = pd.read_csv(f"{OUT_T}/76b_dan_wide_per_slide.csv")
    for c in ["KPMP", "GSE250138", "GSE304669"]:
        g = d[d.target == c]
        rows.append(pd.DataFrame({"cohort": c, "slide": g.slide.astype(str),
                                  "rho": g.spearman.to_numpy(float)}))
    for c, f in [("GSE307817", "77d_gse307817_validation_persample.csv"),
                 ("GSE317226", "83e_gse317226_validation_persample.csv")]:
        g = pd.read_csv(f"{OUT_T}/{f}")
        g = g[g.model == "dan_d256"]
        rows.append(pd.DataFrame({"cohort": c, "slide": g["sample"].astype(str),
                                  "rho": g.spearman.to_numpy(float)}))
    return pd.concat(rows, ignore_index=True)


def covariates():
    """Per-slide covariates from the on-disk summaries, keyed to the rho-table slide names."""
    out = []

    k = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_summary.csv")
    out.append(pd.DataFrame({"cohort": "KPMP", "slide": k.gsm.astype(str),
                             "n_spots": k.n_spots, "mean_score_resid": k.mean_full_resid,
                             "depth_rho": k.depth_rho_raw}))

    g = pd.read_csv(f"{OUT_T}/57a_gse250138_sample_summary.csv")
    out.append(pd.DataFrame({"cohort": "GSE250138", "slide": g.accession.astype(str),
                             "n_spots": g.n_spots, "mean_score_resid": g.mean_score_resid,
                             "depth_rho": g.depth_rho}))

    for c, f in [("GSE304669", "61a_gse304669_sample_summary.csv"),
                 ("GSE307817", "77a_gse307817_sample_summary.csv"),
                 ("GSE317226", "83b_gse317226_sample_summary.csv")]:
        s = pd.read_csv(f"{OUT_T}/{f}")
        n = s.n_pseudospots if "n_pseudospots" in s else s.n_spots
        out.append(pd.DataFrame({"cohort": c, "slide": s.accession.astype(str),
                                 "n_spots": n, "mean_score_resid": s.mean_score_resid,
                                 "depth_rho": s.depth_rho}))
    cov = pd.concat(out, ignore_index=True)

    # label reliability (70a) — slide key is the gsm for KPMP, the accession elsewhere
    rel = pd.read_csv(f"{OUT_T}/70a_label_reliability_per_slide.csv")
    s61 = pd.read_csv(f"{OUT_T}/61a_gse304669_sample_summary.csv")      # read once, not per row
    key = []
    for _, r in rel.iterrows():
        s = str(r.gsm)
        if r.cohort == "KPMP":
            key.append(s)
        elif r.cohort == "GSE250138":
            m = g[g.gsm.astype(str) == s]
            key.append(str(m.accession.iloc[0]) if len(m) else s)
        else:
            m = s61[s61.gsm.astype(str) == s]
            key.append(str(m.accession.iloc[0]) if len(m) else s)
    rel["slide"] = key
    cov = cov.merge(rel[["cohort", "slide", "split_half_r"]], on=["cohort", "slide"], how="left")

    # colour distance to the KPMP centroid (61d) — GSE250138 + GSE304669 only
    cd = pd.read_csv(f"{OUT_T}/61d_slide_colour_distance.csv")
    # 61d keys GSE250138 by the SAMPLE name (V4_B / CTRL1_B) and the rest by accession
    acc2sam = dict(zip(g.accession.astype(str), g["sample"].astype(str)))
    cd["slide"] = [acc2sam.get(str(s), str(s)) if c == "GSE250138" else str(s)
                   for c, s in zip(cd.cohort, cd.slide)]
    cov["slide61"] = [acc2sam.get(s, s) if c == "GSE250138" else s
                      for c, s in zip(cov.cohort, cov.slide)]
    cov = cov.merge(cd[["cohort", "slide", "colour_dist_to_KPMP_centroid"]]
                    .rename(columns={"slide": "slide61"}), on=["cohort", "slide61"], how="left")
    cov = cov.drop(columns=["slide61"])          # join helper — never written to the profile

    # measured per-slide geometry
    geo = []
    for c, f in [("GSE304669", "61b_gse304669_tile_geometry.csv"),
                 ("GSE307817", "77b_gse307817_tile_geometry.csv"),
                 ("GSE317226", "83c_gse317226_tile_geometry.csv")]:
        t = pd.read_csv(f"{OUT_T}/{f}")
        geo.append(pd.DataFrame({"cohort": c, "slide": t.accession.astype(str),
                                 "um_per_px_hires": t.um_per_px_hires,
                                 "crop_px": t.crop_px, "on_tissue_frac": t.on_tissue_frac,
                                 "geom_source": "measured"}))
    geo = pd.concat(geo, ignore_index=True)
    cov = cov.merge(geo, on=["cohort", "slide"], how="left")

    # documented cohort constants for the two cohorts without a geometry table
    for c, d in GEOM_CONST.items():
        m = cov.cohort == c
        for kk, vv in d.items():
            cov.loc[m, kk] = vv
        cov.loc[m, "geom_source"] = "cohort_constant"
    return cov


def boot_ci(x, y, stat=stats.spearmanr):
    rng = np.random.default_rng(SEED)
    v = []
    n = len(x)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            v.append(stat(x[i], y[i]).statistic)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    prof = rho_table().merge(covariates(), on=["cohort", "slide"], how="left")
    prof["below_bar"] = prof.rho < BAR
    prof["negative"] = prof.rho < 0
    assert len(prof) == 66, len(prof)
    prof.sort_values(["cohort", "rho"]).to_csv(f"{OUT_T}/84e_failure_slide_profile.csv",
                                               index=False)
    print(f"[in] {len(prof)} slides, {int(prof.below_bar.sum())} below {BAR}, "
          f"{int(prof.negative.sum())} negative", flush=True)

    covs = ["n_spots", "mean_score_resid", "depth_rho", "split_half_r",
            "colour_dist_to_KPMP_centroid", "um_per_px_hires", "on_tissue_frac"]
    rows = []
    for v in covs:
        d = prof[["cohort", "slide", "rho", v]].dropna()
        if len(d) < 6:
            continue
        r = stats.spearmanr(d[v], d.rho)
        lo, hi = boot_ci(d[v].to_numpy(float), d.rho.to_numpy(float))
        # within-cohort (Fisher-z mean of the per-cohort Spearman)
        zs, ns, k = [], [], 0
        for c, g in d.groupby("cohort"):
            if g[v].nunique() > 1 and len(g) >= 4:
                rc = stats.spearmanr(g[v], g.rho).statistic
                zs.append(np.arctanh(np.clip(rc, -0.999, 0.999)))
                ns.append(len(g))
                k += 1
        within = float(np.tanh(np.average(zs, weights=[n - 3 for n in ns]))) if k else np.nan
        rows.append(dict(covariate=v, n_slides=int(len(d)),
                         n_cohorts=int(d.cohort.nunique()),
                         spearman_pooled=round(float(r.statistic), 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                         p_pooled=round(float(r.pvalue), 4),
                         spearman_within_cohort=round(within, 4),
                         n_cohorts_used=k))
    assoc = pd.DataFrame(rows)
    assoc.to_csv(f"{OUT_T}/84e_failure_covariate_association.csv", index=False)
    print("\n" + assoc.to_string(index=False), flush=True)

    # ---- the failing slides, as within-cohort percentiles of each covariate
    fail = prof[prof.rho < BAR].copy()
    pct = []
    for _, r in fail.iterrows():
        g = prof[prof.cohort == r.cohort]
        row = dict(cohort=r.cohort, slide=r.slide, rho=r.rho)
        for v in covs:
            if pd.isna(r[v]) or g[v].notna().sum() < 2:
                row[v] = np.nan
            else:
                row[v] = round(float((g[v].dropna() <= r[v]).mean()), 3)
        pct.append(row)
    pf = pd.DataFrame(pct)
    pf.to_csv(f"{OUT_T}/84e_failure_slide_percentiles.csv", index=False)
    print("\nfailing slides (within-cohort percentile of each covariate):\n" + pf.to_string(index=False),
          flush=True)

    # ---------------------------------------------------------------- figure
    FC.journal_style()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5),
                           gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0], wspace=0.55))
    rng = np.random.default_rng(SEED)
    col = {c: FC.CP["jama"][i] for i, c in enumerate(COHORTS)}   # 86c convention, 5 cohorts
    for i, c in enumerate(COHORTS):
        g = prof[prof.cohort == c]
        x = i + rng.uniform(-0.18, 0.18, len(g))
        ok = g.rho >= BAR
        ax[0].scatter(x[ok], g.rho[ok], s=9, color=col[c], linewidths=0, zorder=3)
        ax[0].scatter(x[~ok], g.rho[~ok], s=26, facecolors="none", edgecolors="k",
                      linewidths=0.7, zorder=4)
        ax[0].plot([i - 0.3, i + 0.3], [g.rho.median()] * 2, color="k", lw=1.0, zorder=5)
    FC.bar_line(ax[0], label="0.35")
    ax[0].axhline(0, color="0.8", lw=0.5, zorder=0)
    ax[0].set_xticks(range(len(COHORTS)))
    ax[0].set_xticklabels([SHORT[c] for c in COHORTS], rotation=45, ha="right",
                          rotation_mode="anchor", fontsize=5.6)
    ax[0].set_ylabel("per-slide Spearman")
    ax[0].set_title("per-slide, bar = cohort median", loc="right", fontsize=5.8, color="0.35")
    FC.panel(ax[0], "a", x=-0.16, y=1.10, size=8.0)

    a = assoc.sort_values("spearman_pooled")
    yy = np.arange(len(a))
    ci_lo = np.clip(a.ci_lo.to_numpy(), -1, 1)
    ci_hi = np.clip(a.ci_hi.to_numpy(), -1, 1)
    ax[1].hlines(yy, ci_lo, ci_hi, color="0.75", lw=0.8, zorder=1)
    ax[1].scatter(a.spearman_pooled, yy, s=14, color=FC.M_FIX, zorder=3, linewidths=0)
    ax[1].scatter(a.spearman_within_cohort, yy, s=14, marker="s", color="0.35", zorder=4,
                  linewidths=0)
    ax[1].axvline(0, color="0.7", lw=0.5, zorder=0)
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels([v.replace("_", " ") for v in a.covariate], fontsize=5.2)
    ax[1].set_xlim(-1, 1)
    ax[1].set_xlabel("Spearman with per-slide $\\rho$", fontsize=6)
    ax[1].set_title("pooled (dot) · within-cohort (square)", loc="right", fontsize=5.4,
                    color="0.35")
    FC.panel(ax[1], "b", x=-0.42, y=1.10, size=8.0)

    pv = ["n_spots", "mean_score_resid", "depth_rho", "split_half_r",
          "colour_dist_to_KPMP_centroid", "on_tissue_frac"]
    labs = ["n spots", "mean score", "depth rho", "label r", "colour dist", "on-tissue"]
    # the two headline slides are DERIVED, not typed: the globally worst slide (which is the
    # single negative one) and the weakest section of the external validation cohort
    neg = prof.loc[[prof.rho.idxmin()]]
    ext = prof[prof.cohort == "GSE307817"].nsmallest(1, "rho")
    headline = pf[pf.slide.isin(list(neg.slide) + list(ext.slide))].reset_index(drop=True)
    assert len(headline) == 2, headline[["cohort", "slide"]].to_dict("records")
    for j, (_, r) in enumerate(headline.iterrows()):
        vals = [r[v] for v in pv]
        xx = np.arange(len(pv)) + (j - (len(headline) - 1) / 2) * 0.16
        ax[2].scatter(xx, vals, s=16, color=col[r.cohort], zorder=3, linewidths=0,
                      label=f"{r.cohort} ({r.rho:.2f})")
    ax[2].axhline(0.5, color="0.75", ls=":", lw=0.7, zorder=0)
    ax[2].set_ylim(-0.03, 1.03)
    ax[2].set_xticks(np.arange(len(pv)))
    ax[2].set_xticklabels(labs, rotation=45, ha="right", rotation_mode="anchor", fontsize=5.2)
    ax[2].set_ylabel("within-cohort percentile", fontsize=6)
    ax[2].set_title("the two headline slides", loc="right", fontsize=5.8, color="0.35")
    ax[2].legend(frameon=False, fontsize=5.2, handletextpad=0.2, borderpad=0.1,
                 labelspacing=0.2, loc="lower right")
    FC.panel(ax[2], "c", x=-0.34, y=1.10, size=8.0)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.235, top=0.87)
    FC.save(fig, "84e_failure_analysis", tight=False)


if __name__ == "__main__":
    main()
