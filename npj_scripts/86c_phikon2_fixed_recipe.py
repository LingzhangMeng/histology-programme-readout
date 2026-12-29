#!/usr/bin/env python3
"""
86c_phikon2_fixed_recipe.py — the FIXED RECIPE with a SECOND encoder (Phikon-v2).

The fixed recipe (76b / 77d / 83e) — pooled RAW source features, StandardScaler on the source
rows, DAN adapter (hidden d = 256, λ = 1.0, 30 epochs, MSE + MK-MMD RBF σ 1/2/4/8, Adam lr 1e-3,
wd 1e-4, batch 1024, dropout 0.1), 5-seed prediction ensemble — was developed and validated on
one foundation model (Phikon, ViT-B/16, hidden 768). `65a` already showed that a second encoder
(Phikon-v2, DINOv2 ViT-L, hidden 1024) reshuffles the *zero-shot* transfer matrix without
solving portability. This script asks the remaining question: **is the FIXED RECIPE tied to
Phikon, or is it encoder-agnostic?**

Protocol, identical by construction (training, metric and data loading are imported from 77d,
not copied, exactly as 83e does):

  * development cohorts (KPMP, GSE250138, GSE304669) — leave-one-cohort-out: source = the
    other two pooled, target labels never used;
  * external cohorts (GSE307817, GSE317226) — source = the three development cohorts pooled,
    target unlabeled for the MK-MMD term;
  * every cohort — the same predictors: the source-pooled ridge, the DAN d=256 λ=1.0 5-seed
    ensemble, the cohort's own leave-one-donor-out ridge (ceiling), and the KPMP zero-shot ridge
    for every target except KPMP itself (for KPMP that ridge would be in-sample).

Positive control (in-run): the Phikon-v2 within-cohort ceilings recomputed here must reproduce
`65a`'s published Phikon-v2 ceilings for the three development cohorts (0.4865 / 0.4833 /
0.4302) to within 2e-3 — the script stops otherwise, so a silent feature mismatch cannot pass.

Donor maps are the 84a maps (KPMP `title` prefix → 22 kidneys for 23 slides; GSE250138
`sample` prefix → 7 donors; the rest slide = donor), so the donor-level numbers are directly
comparable to 84a.

Inputs:  npj_obj/<cohort>/feats/phikon2_raw.npy (65a for the three development cohorts;
         86b for GSE307817 and GSE317226)
Outputs (prefix 86c_):
  npj_tables/86c_phikon2_fixed_recipe_models.csv    cohort × model, the 77d/83e metric set
  npj_tables/86c_phikon2_fixed_recipe_perslide.csv  per-slide Spearman of the v2 fixed recipe
  npj_tables/86c_phikon2_fixed_recipe_summary.csv   headline: v2 vs Phikon, donor-level, ceiling
  npj_plots/86c_phikon2_fixed_recipe.{pdf,jpeg}     two-panel figure (fig_common contract)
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
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, OBJ, SEED  # noqa: E402
import fig_common as FC  # noqa: E402  (journal style, 7.2-in guard, panel letters, qa)
import matplotlib.pyplot as plt  # noqa: E402  (backend already Agg via figure_style)

V = importlib.import_module("77d_gse307817_validation")
OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"

DEV = ["KPMP", "GSE250138", "GSE304669"]          # the three development cohorts
EXT = ["GSE307817", "GSE317226"]                  # never used in development
COHORTS = DEV + EXT
OBJDIR = {"KPMP": "GSE183456", "GSE250138": "GSE250138", "GSE304669": "GSE304669",
          "GSE307817": "GSE307817", "GSE317226": "GSE317226"}

# 65a's published Phikon-v2 within-cohort LODO ceilings (the in-run positive control)
V2_CEILING_65A = {"KPMP": 0.4865, "GSE250138": 0.4833, "GSE304669": 0.4302}


def load():
    """Phikon-v2 features + label + slide/donor keys for all five cohorts."""
    co = V.load()                                  # phikon features; y / sample / donor
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_summary.csv")[["gsm", "title"]]
    kdon = dict(zip(ks.gsm.astype(str), ks.title.str.split("/").str[0]))
    gs = pd.read_csv(f"{OUT_T}/57a_gse250138_sample_summary.csv")[["accession", "sample"]]
    gdon = dict(zip(gs.accession.astype(str), gs["sample"].str.split("_").str[0]))

    for c in ["KPMP", "GSE250138", "GSE304669", "GSE307817"]:
        co[c]["E"] = np.load(f"{OBJ}/{OBJDIR[c]}/feats/phikon2_raw.npy").astype(np.float32)
    co["KPMP"]["donor"] = np.array([kdon[str(g)] for g in co["KPMP"]["sample"]])
    co["GSE250138"]["donor"] = np.array([gdon[str(a)] for a in co["GSE250138"]["sample"]])

    i8 = pd.read_csv(f"{OUT_T}/83c_gse317226_tile_index.csv")
    co["GSE317226"] = dict(
        E=np.load(f"{OBJ}/GSE317226/feats/phikon2_raw.npy").astype(np.float32),
        y=i8.score_full_resid.to_numpy(float),
        sample=i8.accession.astype(str).to_numpy(),
        donor=i8.donor.astype(str).to_numpy())

    for c in COHORTS:
        n = len(co[c]["y"])
        assert co[c]["E"].shape == (n, 1024), (c, co[c]["E"].shape, n)
        assert len(co[c]["sample"]) == n == len(co[c]["donor"])
    return co


def donor_stats(ps):
    """84a convention: per-donor value = mean of its slides' Spearman."""
    per_d = ps.groupby("donor").spearman.mean()
    n_pos = int((per_d > 0).sum())
    p = stats.binomtest(n_pos, len(per_d), 0.5, alternative="greater").pvalue
    return per_d, round(float(np.median(per_d)), 4), f"{n_pos}/{len(per_d)}", round(float(p), 5)


def phikon_refs():
    """The Phikon (ViT-B) fixed-recipe and ceiling numbers, read from the on-disk tables."""
    fx, ce = {}, {}
    m76 = pd.read_csv(f"{OUT_T}/76b_dan_wide_confirm_summary.csv")
    s76 = m76[(m76.width == 256) & (m76.lam == 1.0)].set_index("target")
    c65 = pd.read_csv(f"{OUT_T}/65a_phikon2_transfer_summary.csv")
    c65 = c65[c65.kind == "within_cohort_LODO"].set_index("train")
    for c in DEV:
        fx[c] = float(s76.loc[c, "ens_spearman_per_sample"])
        ce[c] = float(c65.loc[c, "phikon_reference"])
    d7 = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_summary.csv").set_index("model")
    fx["GSE307817"] = float(d7.loc["dan_d256", "spearman_per_sample_median"])
    ce["GSE307817"] = float(d7.loc["within_LODO", "spearman_per_sample_median"])
    d8 = pd.read_csv(f"{OUT_T}/83e_gse317226_validation_summary.csv").set_index("model")
    fx["GSE317226"] = float(d8.loc["dan_d256", "spearman_per_sample_median"])
    ce["GSE317226"] = float(d8.loc["within_LODO", "spearman_per_sample_median"])
    return fx, ce


def main():
    t0 = time.time()
    figure_only = os.environ.get("NPJ_FIGURE_ONLY") == "1"
    if figure_only:
        co = {}
        summ = pd.read_csv(f"{OUT_T}/86c_phikon2_fixed_recipe_summary.csv")
        ps_all = pd.read_csv(f"{OUT_T}/86c_phikon2_fixed_recipe_perslide.csv")
    else:
        co = load()
    fx_ref, ce_ref = phikon_refs()

    rows, ps_rows, sum_rows = [], [], []

    for tgt in ([] if figure_only else COHORTS):
        src = [c for c in DEV if c != tgt] if tgt in DEV else DEV
        protocol = "leave_one_cohort_out" if tgt in DEV else "pooled_source"
        Xs_all = np.concatenate([co[c]["E"] for c in src])
        ys_all = np.concatenate([co[c]["y"] for c in src])
        sc = StandardScaler().fit(Xs_all)
        Xs = sc.transform(Xs_all).astype(np.float32)
        Xt = sc.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
        yt, st, dn = co[tgt]["y"], co[tgt]["sample"], co[tgt]["donor"]

        preds = {}

        def add(name, pred):
            met, per_s, _ = V.metrics(pred, yt, st, dn)
            met["model"] = name
            rows.append(dict(cohort=tgt, encoder="Phikon-v2", **met))
            preds[name] = (met, per_s)
            print(f"[{tgt:10s} {name:16s}] pooled={met['spearman_pooled']:+.3f} "
                  f"per-slide={met['spearman_per_sample_median']:+.3f} "
                  f"AUC={met['auc_topquartile_median']:.3f} [{time.time() - t0:.0f}s]",
                  flush=True)

        # ---- baselines on the same encoder and the same source.
        # The KPMP ridge is only a *zero-shot* baseline for a cohort it never saw: for the
        # KPMP target it would be in-sample, so that row is not computed (77d/83e convention).
        sk = StandardScaler().fit(co["KPMP"]["E"])
        if tgt != "KPMP":
            rk = RidgeCV(alphas=V.ALPHAS).fit(sk.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
            add("zero_shot_kpmp", rk.predict(sk.transform(co[tgt]["E"])))
        rp = RidgeCV(alphas=V.ALPHAS).fit(sc.transform(Xs_all), ys_all)
        add("zero_shot_pooled", rp.predict(sc.transform(co[tgt]["E"])))

        # ---- THE FIXED RECIPE (d = 256, λ = 1.0, 5-seed ensemble)
        P = np.stack([V.train_dan(Xs, yz, Xt, Xt, lam=V.LAM, d=256, seed=sd) for sd in V.SEEDS])
        indiv = [V.metrics(P[i], yt, st, dn)[0]["spearman_per_sample_median"]
                 for i in range(len(V.SEEDS))]
        add("dan_d256", P.mean(0))
        i_mean, i_sd = round(float(np.mean(indiv)), 4), round(float(np.std(indiv)), 4)
        print(f"    (d=256 individual seeds: {i_mean:+.3f} ± {i_sd:.3f})", flush=True)

        # ---- within-cohort ceiling (leave-one-donor-out ridge)
        p = np.empty(len(yt))
        for b in np.unique(dn):
            tr, te = dn != b, dn == b
            sb = StandardScaler().fit(co[tgt]["E"][tr])
            mb = RidgeCV(alphas=V.ALPHAS).fit(sb.transform(co[tgt]["E"][tr]), yt[tr])
            p[te] = mb.predict(sb.transform(co[tgt]["E"][te]))
        add("within_LODO", p)

        # ---- positive control: reproduce 65a's Phikon-v2 ceilings for the three dev cohorts
        got = preds["within_LODO"][0]["spearman_per_sample_median"]
        if tgt in V2_CEILING_65A:
            ref = V2_CEILING_65A[tgt]
            assert abs(got - ref) < 2e-3, (
                f"Phikon-v2 ceiling mismatch for {tgt}: {got} vs 65a {ref} — features differ")
            print(f"    [control] 65a v2 ceiling reproduced: {got:.4f} == {ref:.4f}", flush=True)

        # ---- per-slide table of the fixed recipe
        met, per_s = preds["dan_d256"]
        ps = pd.DataFrame({"cohort": tgt, "slide": np.unique(st),
                           "spearman": [round(float(v), 4) for v in per_s]})
        slide_donor = {s: dn[st == s][0] for s in np.unique(st)}
        ps["donor"] = ps.slide.map(slide_donor)
        ps["n_spots"] = [int((st == s).sum()) for s in ps.slide]
        ps_rows.append(ps)

        per_d, d_med, d_pos, d_p = donor_stats(ps)
        sum_rows.append(dict(
            cohort=tgt, encoder="Phikon-v2 (DINOv2 ViT-L, 1024-d)", protocol=protocol,
            n_slides=int(len(ps)), n_donors=int(per_d.size), n_spots=int(len(yt)),
            per_slide_median=met["spearman_per_sample_median"],
            per_donor_median=d_med, donors_positive=d_pos, donor_sign_p=d_p,
            seed_mean=i_mean, seed_sd=i_sd,
            ceiling_v2=got,
            zero_shot_kpmp=(preds["zero_shot_kpmp"][0]["spearman_per_sample_median"]
                            if "zero_shot_kpmp" in preds else np.nan),
            zero_shot_pooled=preds["zero_shot_pooled"][0]["spearman_per_sample_median"],
            phikon_fixed_recipe=fx_ref[tgt], delta_vs_phikon=round(met["spearman_per_sample_median"]
                                                                - fx_ref[tgt], 4),
            phikon_ceiling=ce_ref[tgt]))
        print(f"    donor median {d_med:+.3f} · donors>0 {d_pos} (sign p {d_p})", flush=True)

    if not figure_only:
        models = pd.DataFrame(rows)[["cohort", "encoder", "model", "spearman_pooled",
                                     "spearman_per_sample_median", "spearman_per_donor_median",
                                     "auc_topquartile_median", "between_sample"]]
        models.to_csv(f"{OUT_T}/86c_phikon2_fixed_recipe_models.csv", index=False)
        ps_all = pd.concat(ps_rows, ignore_index=True)
        ps_all.to_csv(f"{OUT_T}/86c_phikon2_fixed_recipe_perslide.csv", index=False)
        summ = pd.DataFrame(sum_rows)
        summ.to_csv(f"{OUT_T}/86c_phikon2_fixed_recipe_summary.csv", index=False)
        print("\n" + summ.to_string(index=False), flush=True)

    # ---------------------------------------------------------------- figure
    FC.journal_style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9),
                           gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.42))
    x = np.arange(len(COHORTS))
    ax[0].bar(x - 0.19, [fx_ref[c] for c in COHORTS], width=0.38, color="0.62",
              label="Phikon (ViT-B)")
    ax[0].bar(x + 0.19, [summ.set_index("cohort").loc[c, "per_slide_median"] for c in COHORTS],
              width=0.38, color=FC.M_FIX, label="Phikon-v2 (ViT-L)")
    FC.bar_line(ax[0], label="0.35")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226"],
                          rotation=45, ha="right", rotation_mode="anchor")
    ax[0].set_ylabel("per-slide Spearman (median)")
    ax[0].set_ylim(0, 0.85)
    ax[0].legend(frameon=False, loc="upper left", handlelength=1.0, labelspacing=0.25)
    FC.panel(ax[0], "a")
    ax[0].set_title("fixed recipe, two encoders", loc="right", fontsize=6, color="0.35")

    jama = {c: FC.CP["jama"][i] for i, c in enumerate(COHORTS)}  # jama, five human cohorts
    for i, c in enumerate(COHORTS):
        g = ps_all[ps_all.cohort == c]
        jitter = (np.linspace(-0.16, 0.16, len(g)))
        ax[1].scatter(i + jitter, g.spearman.to_numpy(), s=9, color=jama[c],
                      linewidths=0, zorder=3)
        dmed = summ.set_index("cohort").loc[c, "per_donor_median"]
        ax[1].plot([i - 0.28, i + 0.28], [dmed, dmed], color="k", lw=1.1, zorder=4)
    FC.bar_line(ax[1])
    ax[1].axhline(0, color="0.75", lw=0.5, zorder=0)
    ax[1].set_xticks(np.arange(len(COHORTS)))
    ax[1].set_xticklabels(["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226"],
                          rotation=45, ha="right", rotation_mode="anchor")
    ax[1].set_ylabel("per-slide Spearman (Phikon-v2 recipe)")
    FC.panel(ax[1], "b")
    ax[1].set_title("per-slide, bar = donor median", loc="right", fontsize=6, color="0.35")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.235, top=0.90)
    FC.save(fig, "86c_phikon2_fixed_recipe", tight=False)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
