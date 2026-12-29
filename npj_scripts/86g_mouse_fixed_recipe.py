#!/usr/bin/env python3
"""
86g_mouse_fixed_recipe.py — the fixed recipe applied to the GSE322686 mouse lupus-nephritis arm.
Does target-label-free domain adaptation (DAN d = 256, λ = 1.0, 5-seed ensemble), which improved
the human development cohorts, also carry the readout across species with zero mouse labels?

The mouse arm so far (60c/60d): zero-shot KPMP ridge −0.0143, within-mouse leave-one-section-out
reference 0.6278, few-shot k = 1 → 0.5242 (60d). In this GSE322686 deposit, few-shot outperforms
the adapted result; other mouse deposits can transfer zero-shot.
This script runs the frozen recipe with source = the three development human cohorts
pooled and target = the mouse tiles (unlabeled for the MK-MMD term), and compares it with:

  * zero_shot_kpmp      — reproduce 60c's −0.0143 (in-run positive control)
  * zero_shot_pooled    — the 3-human-cohort pooled ridge applied to mouse (new baseline)
  * dan_d256            — THE FIXED RECIPE (76b/77d: d = 256, λ = 1.0, 5-seed ensemble)
  * within_LODO         — leave-one-section-out ridge inside mouse (empirical reference; control: 0.6278)
  * few-shot k = 1/2/3  — read from 60d (label cost of the mouse arm), quoted not recomputed
  * shuffle null        — 200 within-section label permutations of the fixed-recipe predictions

Unit of replication is the SECTION (4 sections; the deposit documents no donor identity), so the
per-section Spearman median is the headline and the section count is stated everywhere.

Everything (data loading, train_dan, metrics) is imported from 77d, not copied, so the recipe is
identical by construction; the mouse arrays are the same `60b` tile index and `phikon_raw.npy`
used by 60c.

Inputs : npj_tables/60b_gse322686_tile_index.csv, npj_obj/GSE322686/feats/phikon_raw.npy,
         npj_tables/56b_kpmp_tile_index.csv + the three development cohorts via 77d.load()
Outputs (prefix 86g_):
  npj_tables/86g_mouse_fixed_recipe_summary.csv   one row per model/setting
  npj_tables/86g_mouse_fixed_recipe_persection.csv
  npj_tables/86g_mouse_shufflenull.csv
  npj_plots/86g_mouse_fixed_recipe.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch ROCm, GPU). Seeds = 0..4; null seed = 0.
Parallelism: not needed — the adapters train on the GPU (5 seeds, ~1 min).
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
import fig_common as FC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

V = importlib.import_module("77d_gse307817_validation")
OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"

DEV = ["KPMP", "GSE250138", "GSE304669"]
N_PERM = 200
# 60c's published controls for the mouse arm (the in-run positive controls)
REF_ZEROSHOT = -0.0143
REF_LOSO = 0.6278


def load():
    """Human source (three development cohorts, via 77d) + the mouse target (60b/60c arrays)."""
    co = V.load()
    m = pd.read_csv(f"{OUT_T}/60b_gse322686_tile_index.csv")
    E = np.load(f"{OBJ}/GSE322686/feats/phikon_raw.npy").astype(np.float32)
    assert E.shape == (len(m), 768), (E.shape, len(m))
    co["mouse"] = dict(E=E, y=m.score_full_resid.to_numpy(float),
                       sample=m["sample"].astype(str).to_numpy(),
                       donor=m["sample"].astype(str).to_numpy())   # section = the unit
    return co


def shuffle_null(pred, y, sample, n_perm=N_PERM):
    """Within-section label permutation of FIXED predictions -> null distribution of the median."""
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n_perm):
        yp = y.copy()
        for s in np.unique(sample):
            msk = sample == s
            yp[msk] = rng.permutation(yp[msk])
        met, _, _ = V.metrics(pred, yp, sample, sample)
        out.append(met["spearman_per_sample_median"])
    return np.asarray(out, float)


def main():
    t0 = time.time()
    co = load()
    tgt = co["mouse"]
    yt, st, dn = tgt["y"], tgt["sample"], tgt["donor"]
    print(f"[in] mouse: {len(yt)} spots, {len(np.unique(st))} sections", flush=True)

    Xs_all = np.concatenate([co[c]["E"] for c in DEV])
    ys_all = np.concatenate([co[c]["y"] for c in DEV])
    sc = StandardScaler().fit(Xs_all)
    Xs = sc.transform(Xs_all).astype(np.float32)
    Xt = sc.transform(tgt["E"]).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)

    rows, ps_rows = [], []

    def add(name, setting, pred):
        met, _, _ = V.metrics(pred, yt, st, dn)
        rows.append(dict(model=name, setting=setting,
                         spearman_pooled=met["spearman_pooled"],
                         spearman_per_section_median=met["spearman_per_sample_median"],
                         auc_topquartile_median=met["auc_topquartile_median"],
                         between_section=met["between_sample"]))
        for s in np.unique(st):
            from scipy.stats import spearmanr
            ps_rows.append(dict(model=name, section=s,
                                spearman=round(float(spearmanr(yt[st == s],
                                                               pred[st == s]).statistic), 4)))
        print(f"[{name:22s}] per-section {met['spearman_per_sample_median']:+.4f} "
              f"pooled {met['spearman_pooled']:+.3f} AUC {met['auc_topquartile_median']:.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        return met

    # ---- controls: the 60c zero-shot (must reproduce) and the within-mouse reference
    sk = StandardScaler().fit(co["KPMP"]["E"])
    rk = RidgeCV(alphas=V.ALPHAS).fit(sk.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    m_zs = add("zero_shot_kpmp", "cross-species zero-shot (KPMP ridge, 60c control)",
               rk.predict(sk.transform(tgt["E"])))
    rp = RidgeCV(alphas=V.ALPHAS).fit(sc.transform(Xs_all), ys_all)
    add("zero_shot_pooled", "3-human-cohort pooled ridge, no mouse labels",
        rp.predict(sc.transform(tgt["E"])))

    p = np.empty(len(yt))
    for b in np.unique(dn):
        tr, te = dn != b, dn == b
        sb = StandardScaler().fit(tgt["E"][tr])
        mb = RidgeCV(alphas=V.ALPHAS).fit(sb.transform(tgt["E"][tr]), yt[tr])
        p[te] = mb.predict(sb.transform(tgt["E"][te]))
    m_loso = add("within_LODO", "within-mouse leave-one-section-out (reference, 60c control)", p)

    assert abs(m_zs["spearman_per_sample_median"] - REF_ZEROSHOT) < 2e-3, (
        f"60c zero-shot control failed: {m_zs['spearman_per_sample_median']} vs {REF_ZEROSHOT}")
    assert abs(m_loso["spearman_per_sample_median"] - REF_LOSO) < 2e-3, (
        f"60c LOSO control failed: {m_loso['spearman_per_sample_median']} vs {REF_LOSO}")
    print("    [control] 60c zero-shot and LOSO reproduced", flush=True)

    # ---- THE FIXED RECIPE: target-label-free DAN, d = 256, λ = 1.0, 5-seed ensemble
    P = np.stack([V.train_dan(Xs, yz, Xt, Xt, lam=V.LAM, d=256, seed=sd) for sd in V.SEEDS])
    pred = P.mean(0)
    indiv = [V.metrics(P[i], yt, st, dn)[0]["spearman_per_sample_median"]
             for i in range(len(V.SEEDS))]
    m_dan = add("dan_d256", "THE FIXED RECIPE (target-label-free DAN, no mouse programme labels)", pred)
    print(f"    (individual seeds {np.mean(indiv):+.4f} ± {np.std(indiv):.4f})", flush=True)

    # ---- the label-cost reference: few-shot numbers already on disk (60d / 60c)
    fs = pd.read_csv(f"{OUT_T}/60d_gse322686_fewshot.csv")
    for _, r in fs.iterrows():
        rows.append(dict(model=f"fewshot_k{int(r.k_sections)}",
                         setting="few-shot ridge (KPMP + k labelled mouse sections) — read "
                                 "from 60d, not recomputed",
                         spearman_pooled=np.nan,
                         spearman_per_section_median=round(float(r.per_section_rho_median), 4),
                         auc_topquartile_median=np.nan, between_section=np.nan))

    summ = pd.DataFrame(rows)
    summ.insert(1, "seed_mean", [np.nan] * len(summ))
    summ.loc[summ.model == "dan_d256", "seed_mean"] = round(float(np.mean(indiv)), 4)
    summ.insert(2, "seed_sd", [np.nan] * len(summ))
    summ.loc[summ.model == "dan_d256", "seed_sd"] = round(float(np.std(indiv)), 4)
    summ.to_csv(f"{OUT_T}/86g_mouse_fixed_recipe_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/86g_mouse_fixed_recipe_persection.csv", index=False)

    null = shuffle_null(pred, yt, st)
    obs = m_dan["spearman_per_sample_median"]
    pval = float((null >= obs).mean())
    pd.DataFrame({"null_median_per_section": null}).to_csv(
        f"{OUT_T}/86g_mouse_shufflenull.csv", index=False)
    print(f"\n[shuffle null] q95 {np.quantile(null, 0.95):+.4f} max {null.max():+.4f} "
          f"p {(null >= obs).mean():.4f} (n {N_PERM})", flush=True)
    summ.loc[summ.model == "dan_d256", "shuffle_null_q95"] = round(
        float(np.quantile(null, 0.95)), 4)
    summ.loc[summ.model == "dan_d256", "shuffle_null_p"] = round(pval, 4)
    summ.to_csv(f"{OUT_T}/86g_mouse_fixed_recipe_summary.csv", index=False)

    print("\n" + summ.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- figure
    FC.journal_style()
    order = ["zero_shot_kpmp", "zero_shot_pooled", "dan_d256", "fewshot_k1", "fewshot_k2",
             "fewshot_k3", "within_LODO"]
    labels = ["zero-shot", "pooled\nridge", "FIXED\nRECIPE", "few-shot\nk = 1", "k = 2",
              "k = 3", "reference\n(LOSO)"]
    vals = [float(summ.loc[summ.model == m, "spearman_per_section_median"].iloc[0])
            for m in order]
    cols = ["0.62", FC.M_POOL, FC.M_FIX, FC.CP["jama"][4], FC.CP["jama"][4], FC.CP["jama"][4],
            FC.M_CEIL]

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5),
                           gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.42))
    x = np.arange(len(order))
    ax[0].bar(x, vals, width=0.66, color=cols)
    FC.bar_line(ax[0], label="0.35")
    ax[0].axhline(0, color="0.8", lw=0.5, zorder=0)
    q95 = float(np.quantile(null, 0.95))
    ax[0].plot([x[2] - 0.33, x[2] + 0.33], [q95, q95], color="k", lw=0.8, ls=":")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labels, fontsize=5.0)
    ax[0].set_ylabel("per-section Spearman (median)")
    ax[0].set_ylim(-0.08, 0.70)
    ax[0].set_title("mouse arm: 4 sections, no donor identity", loc="right", fontsize=5.8,
                    color="0.35")
    FC.panel(ax[0], "a", x=-0.13, y=1.10, size=8.0)

    ps = pd.DataFrame(ps_rows)
    for i, mname in enumerate(["zero_shot_kpmp", "dan_d256", "within_LODO"]):
        g = ps[ps.model == mname].sort_values("spearman")
        ax[1].plot(range(len(g)), g.spearman.to_numpy(), "o-", ms=3, lw=0.8,
                   color=[FC.M_ZERO, FC.M_FIX, FC.M_CEIL][i], label=mname)
    FC.bar_line(ax[1])
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels(sorted(ps.section.unique()), fontsize=5.4, rotation=20)
    ax[1].set_ylabel("per-section Spearman")
    ax[1].legend(frameon=False, fontsize=5.0, handlelength=1.0, labelspacing=0.25)
    ax[1].set_title("sections, sorted", loc="right", fontsize=5.8, color="0.35")
    FC.panel(ax[1], "b", x=-0.30, y=1.10, size=8.0)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.235, top=0.87)
    FC.save(fig, "86g_mouse_fixed_recipe", tight=False)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
