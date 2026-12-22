#!/usr/bin/env python3
"""
61d_cohort_gap_anatomy.py — what drives the zero-shot cohort gap?

Zero-shot transfer of the KPMP-trained Phikon ridge to independent cohorts is weak in BOTH
human cohorts (GSE250138 per-sample rho 0.200; GSE304669 -0.002) and fails across species
(GSE322686 -0.014), while the within-cohort ceilings are 0.59 / 0.40 / 0.63. Resolution (57d)
and unsupervised alignment (58a, 58b) were already ruled out. This script dissects the gap
from the CACHED features only (no images, no GPU):

  A  colour-descriptor shift   — per-feature Cohen's d (spots and per-slide means), and a
                                 leave-one-donor-out cohort classifier on the 27-d descriptor
  B  embedding shift           — ||mu_B - mu_A|| / sqrt(mean trace of within-cohort covariance),
                                 against a matched-size WITHIN-cohort null (random donor splits)
  C  direction agreement       — cosine between the ridge weight vectors (raw Phikon space),
                                 against a KPMP split-half reference for "same direction"
  D  transfer matrix           — zero-shot rho for every ordered pair of the 3 human cohorts
                                 (diagonal = the published within-cohort LODO ceilings)
  E  prediction anatomy        — within-slide vs between-slide zero-shot rho, and the
                                 within/between-slide variance decomposition of the target
  F  per-slide transfer vs the slide's colour distance to the KPMP centroid (GSE250138, 23 slides)
  G  agreement of the KPMP model with the cohort's own (LODO) model on the new cohort
  H  within-KPMP leave-one-DISEASE-out transfer as the reference for a same-cohort tissue shift
  parallel : the per-donor LODO ridge fits run under joblib (N_JOBS = min(8, cpu_count))

Outputs (prefix 61d_):
  Tables/61d_cohort_shift_summary.csv
  Tables/61d_cohort_colour_features.csv
  Tables/61d_transfer_matrix.csv
  Tables/61d_prediction_anatomy.csv
  Tables/61d_slide_colour_distance.csv
  Plots/61d_cohort_gap_anatomy.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import RidgeCV, Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"

ALPHAS = np.logspace(-1, 4, 11)
N_NULL = 20
N_JOBS = min(8, os.cpu_count() or 1)
COLOUR_NAMES = (["R", "G", "B", "sdR", "sdG", "sdB", "p10", "p50", "p90", "gx", "gy"]
                + [f"hist{i}" for i in range(16)])


def _lodo_fold(E, y, donor, d):
    """One leave-one-donor-out ridge fit (module level so joblib can ship it)."""
    tr, te = donor != d, donor == d
    s = StandardScaler().fit(E[tr])
    mod = RidgeCV(alphas=ALPHAS).fit(s.transform(E[tr]), y[tr])
    return te, mod.predict(s.transform(E[te]))


# --------------------------------------------------------------------------- data
def load_cohorts():
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    k["sample"] = k["gsm"].astype(str)

    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    g["donor"] = g["sample"].str.split("_").str[0]

    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    t["sample"] = t["accession"]

    m = pd.read_csv(f"{OUT_T}/60b_gse322686_tile_index.csv")
    m["donor"] = m["sample"].astype(str)          # 4 sections; donor identity undocumented (60c)

    out = {}
    for name, df, fdir in [
        ("KPMP", k, f"{OBJ}/GSE183456/feats"),
        ("GSE250138", g, f"{OBJ}/GSE250138/feats"),
        ("GSE304669", t, f"{OBJ}/GSE304669/feats"),
        ("GSE322686_mouse", m, f"{OBJ}/GSE322686/feats"),
    ]:
        out[name] = dict(
            E=np.load(f"{fdir}/phikon_raw.npy").astype(np.float32),
            C=np.load(f"{fdir}/colour_raw.npy").astype(np.float32),
            y=df.score_full_resid.to_numpy(float),
            sample=df["sample"].astype(str).to_numpy(),
            donor=df["donor"].astype(str).to_numpy(),
            n=len(df),
        )
    return out


# --------------------------------------------------------------------------- helpers
def cohen_d(A, B):
    """Per-feature standardized mean difference, pooled-SD version."""
    va, vb = A.var(0), B.var(0)
    return (B.mean(0) - A.mean(0)) / np.sqrt(0.5 * (va + vb) + 1e-12)


def shift_stat(EA, EB):
    """||mean shift|| in units of the mean within-cohort total dispersion."""
    mu = EA.mean(0) - EB.mean(0)
    denom = np.sqrt(0.5 * (EA.var(0).sum() + EB.var(0).sum()))
    return float(np.linalg.norm(mu) / denom)


def within_null_shift(X, n_target, rng, reps=N_NULL):
    vals = []
    for _ in range(reps):
        i = rng.choice(len(X), size=2 * n_target, replace=False)
        vals.append(shift_stat(X[i[:n_target]], X[i[n_target:]]))
    return float(np.median(vals))


def fit_ridge_std(E, y):
    sc = StandardScaler().fit(E)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(E), y)
    return m, sc


def raw_weights(m, sc):
    """Ridge weights back in raw embedding coordinates."""
    return m.coef_ / sc.scale_


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def per_sample_rho(y, pred, sample):
    return [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)]


def auc_topq(y, pred, sample):
    out = []
    for s in np.unique(sample):
        msk = sample == s
        thr = np.quantile(y[msk], 0.75)
        if (y[msk] > thr).sum() > 3:
            out.append(roc_auc_score(y[msk] > thr, pred[msk]))
    return float(np.median(out))


def between_slide(y, pred, sample):
    a = pd.Series(y).groupby(sample).mean()
    b = pd.Series(pred).groupby(sample).mean()
    return float(spearmanr(a, b).statistic)


def variance_decomposition(y, sample):
    """Fraction of the target variance that is BETWEEN slides (R^2 of a slide fixed effect)."""
    s = pd.Series(y)
    mu = s.groupby(sample).transform("mean")
    var_total = float(np.var(y, ddof=0))
    var_within = float(np.mean((y - mu.to_numpy()) ** 2))
    return 1.0 - var_within / var_total


# --------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    co = load_cohorts()
    for k, v in co.items():
        print(f"[in] {k:16s} n={v['n']:6d}  slides={len(np.unique(v['sample'])):3d}  "
              f"donors={len(np.unique(v['donor'])):3d}  E={v['E'].shape}", flush=True)

    K = co["KPMP"]
    pairs = [("GSE250138", "KPMP"), ("GSE304669", "KPMP"), ("GSE322686_mouse", "KPMP")]

    # ================================================================= A/B shift
    rows, feat_rows = [], []
    for name in ["GSE250138", "GSE304669", "GSE322686_mouse"]:
        B = co[name]

        # A. colour descriptor: spot level + per-slide-mean level
        d_spot = cohen_d(K["C"], B["C"])
        ks = pd.DataFrame(K["C"], columns=COLOUR_NAMES).assign(slide=K["sample"]).groupby("slide").mean()
        bs = pd.DataFrame(B["C"], columns=COLOUR_NAMES).assign(slide=B["sample"]).groupby("slide").mean()
        d_slide = cohen_d(ks.to_numpy(), bs.to_numpy())
        for j, nm in enumerate(COLOUR_NAMES):
            feat_rows.append(dict(cohort=name, feature=nm,
                                  cohen_d_spot=round(float(d_spot[j]), 4),
                                  cohen_d_slide=round(float(d_slide[j]), 4)))

        # colour-only cohort classifier (leave-one-donor-out, spot level, 27-d)
        X = np.concatenate([K["C"], B["C"]])
        ylab = np.concatenate([np.zeros(K["n"]), np.ones(B["n"])])
        grp = np.concatenate([K["donor"], B["donor"]])
        pr = np.empty(len(ylab))
        for d in np.unique(grp):
            tr, te = grp != d, grp == d
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), ylab[tr])
            pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        auc_col = float(roc_auc_score(ylab, pr))

        # B. embedding shift vs a matched-size within-cohort null
        #    every statistic is computed at the SAME sample size m (the mean-shift magnitude
        #    shrinks as 1/sqrt(n), so size-matched comparison is required)
        m = min(len(K["E"]) // 2, B["n"] // 2)
        ik = rng.choice(len(K["E"]), m, replace=False)
        ib = rng.choice(B["n"], m, replace=False)
        obs = shift_stat(K["E"][ik], B["E"][ib])
        null_k = within_null_shift(K["E"], m, rng)
        null_b = within_null_shift(B["E"], m, rng)
        zper = np.abs((B["E"].mean(0) - K["E"].mean(0)) / (K["E"].std(0) + 1e-8))

        rows.append(dict(
            cohort=name, n_spots=B["n"], n_slides=len(np.unique(B["sample"])),
            colour_median_abs_d_spot=round(float(np.median(np.abs(d_spot))), 3),
            colour_median_abs_d_slide=round(float(np.median(np.abs(d_slide))), 3),
            colour_max_abs_d_slide=round(float(np.max(np.abs(d_slide))), 3),
            colour_top_feature=COLOUR_NAMES[int(np.argmax(np.abs(d_slide)))],
            colour_cohort_auc=round(auc_col, 4),
            imb_shift=round(obs, 4),
            imb_null_within_KPMP=round(null_k, 4),
            imb_null_within_target=round(null_b, 4),
            imb_shift_ratio=round(obs / null_k, 2),
            imb_abs_z_median=round(float(np.median(zper)), 3),
            imb_abs_z_q90=round(float(np.quantile(zper, 0.90)), 3),
        ))
        print(f"[shift] {name:16s} colour|d| median(spot) {rows[-1]['colour_median_abs_d_spot']:.2f} "
              f"slide {rows[-1]['colour_median_abs_d_slide']:.2f} "
              f"top={rows[-1]['colour_top_feature']}  colour-AUC {auc_col:.3f} | "
              f"emb shift {obs:.3f} (null {null_k:.3f}) ratio {obs / null_k:.2f}", flush=True)

    shift_df = pd.DataFrame(rows)
    shift_df.to_csv(f"{OUT_T}/61d_cohort_shift_summary.csv", index=False)
    pd.DataFrame(feat_rows).to_csv(f"{OUT_T}/61d_cohort_colour_features.csv", index=False)

    # ================================================================= C direction
    # NOTE the ridge coefficient vectors live in each cohort's OWN standardised feature space
    # (unit = 1 SD of that cohort). A raw-space cosine is NOT interpretable here: the stain /
    # mean shift dominates it (it returns +-0.996 for every cohort — see
    # weight_cosine_raw_vs_KPMP) while the standardised-space cosine is ~0.
    mK, scK = fit_ridge_std(K["E"], K["y"])
    cK = mK.coef_

    # split-half reference: cosine between two halves of KPMP donors (same standardised space)
    donors = np.unique(K["donor"])
    half_cos = []
    for _ in range(10):
        perm = rng.permutation(donors)
        h1 = set(perm[: len(perm) // 2])
        msk1 = np.isin(K["donor"], list(h1))
        msk2 = ~msk1
        s1 = StandardScaler().fit(K["E"][msk1])
        s2 = StandardScaler().fit(K["E"][msk2])
        w1 = Ridge(alpha=100).fit(s1.transform(K["E"][msk1]), K["y"][msk1]).coef_
        w2 = Ridge(alpha=100).fit(s2.transform(K["E"][msk2]), K["y"][msk2]).coef_
        half_cos.append(cosine(w1, w2))
    print(f"[dir ] KPMP split-half cosine (std space) median {np.median(half_cos):+.3f}", flush=True)

    for name in ["GSE250138", "GSE304669", "GSE322686_mouse"]:
        B = co[name]
        mB, scB = fit_ridge_std(B["E"], B["y"])
        c = cosine(cK, mB.coef_)
        cr = cosine(cK / scK.scale_, mB.coef_ / scB.scale_)   # raw space — mean-shift dominated

        # also: does the KPMP model agree with the cohort's OWN model on that cohort?
        p_kpmp = mK.predict(scK.transform(B["E"]))
        p_own = mB.predict(scB.transform(B["E"]))
        agree = float(spearmanr(p_kpmp, p_own).statistic)

        idx = shift_df.index[shift_df.cohort == name][0]
        shift_df.loc[idx, "weight_cosine_std_vs_KPMP"] = round(c, 4)
        shift_df.loc[idx, "weight_cosine_raw_vs_KPMP"] = round(cr, 4)
        shift_df.loc[idx, "kpmp_vs_own_model_spearman"] = round(agree, 4)
        print(f"[dir ] {name:16s} cosine std(w_KPMP, w_target) {c:+.3f} "
              f"(raw-space {cr:+.3f}) | KPMP-vs-own prediction agreement {agree:+.3f}", flush=True)

    shift_df["kpmp_split_half_cosine_std"] = round(float(np.median(half_cos)), 4)
    shift_df.to_csv(f"{OUT_T}/61d_cohort_shift_summary.csv", index=False)

    # ================================================================= D transfer matrix
    human = ["KPMP", "GSE250138", "GSE304669"]
    published_diag = {"KPMP": 0.4994, "GSE250138": 0.5909, "GSE304669": 0.3984}
    tm = []
    for a in human:
        for b in human:
            if a == b:
                tm.append(dict(train=a, test=b, spearman_per_sample=published_diag[a],
                               auc_topquartile=np.nan, between_sample=np.nan,
                               note="within-cohort LODO ceiling (56f / 57c / 61c)"))
                continue
            A, B = co[a], co[b]
            m, sc = fit_ridge_std(A["E"], A["y"])
            pred = m.predict(sc.transform(B["E"]))
            rho = float(np.median(per_sample_rho(B["y"], pred, B["sample"])))
            tm.append(dict(train=a, test=b, spearman_per_sample=round(rho, 4),
                           auc_topquartile=round(auc_topq(B["y"], pred, B["sample"]), 4),
                           between_sample=round(between_slide(B["y"], pred, B["sample"]), 4),
                           note="zero-shot"))
            print(f"[xfer] {a:10s} -> {b:10s} per-sample {rho:+.3f}", flush=True)
    tmdf = pd.DataFrame(tm)
    tmdf.to_csv(f"{OUT_T}/61d_transfer_matrix.csv", index=False)

    # ================================================================= E anatomy
    anat = []
    for name in ["KPMP", "GSE250138", "GSE304669", "GSE322686_mouse"]:
        B = co[name]
        pred = mK.predict(scK.transform(B["E"]))
        rs = per_sample_rho(B["y"], pred, B["sample"])
        # the cohort's own LODO model, for the same anatomy
        from joblib import Parallel, delayed
        folds = Parallel(n_jobs=N_JOBS)(delayed(_lodo_fold)(B["E"], B["y"], B["donor"], d)
                                        for d in np.unique(B["donor"]))
        p_own = np.empty(B["n"])
        for te, pr in folds:
            p_own[te] = pr
        rs_own = per_sample_rho(B["y"], p_own, B["sample"])
        anat.append(dict(
            cohort=name, n_slides=len(np.unique(B["sample"])),
            y_sd=round(float(B["y"].std()), 4),
            between_slide_var_frac=round(variance_decomposition(B["y"], B["sample"]), 4),
            zs_within_slide_rho=round(float(np.median(rs)), 4),
            zs_between_slide_rho=round(between_slide(B["y"], pred, B["sample"]), 4),
            own_within_slide_rho=round(float(np.median(rs_own)), 4),
            own_between_slide_rho=round(between_slide(B["y"], p_own, B["sample"]), 4),
            pred_sd=round(float(pred.std()), 4),
            own_pred_sd=round(float(p_own.std()), 4),
        ))
        print(f"[anat] {name:16s} between-slide var frac {anat[-1]['between_slide_var_frac']:.3f} | "
              f"zs within {anat[-1]['zs_within_slide_rho']:+.3f} between "
              f"{anat[-1]['zs_between_slide_rho']:+.3f} | own within "
              f"{anat[-1]['own_within_slide_rho']:+.3f}", flush=True)
    anat_df = pd.DataFrame(anat)
    anat_df.to_csv(f"{OUT_T}/61d_prediction_anatomy.csv", index=False)

    # ================================================================= F slide distance
    kmu = K["C"].mean(0)
    ksd = K["C"].std(0) + 1e-8
    Kslide = pd.DataFrame(K["C"] / ksd, columns=COLOUR_NAMES).assign(slide=K["sample"]).groupby("slide").mean()

    srows = []
    for name in ["GSE250138", "GSE304669"]:
        B = co[name]
        pred = mK.predict(scK.transform(B["E"]))
        Bs = pd.DataFrame(B["C"] / ksd, columns=COLOUR_NAMES).assign(
            slide=B["sample"], y=B["y"], pred=pred).groupby("slide")
        for s, gg in Bs:
            v = gg[COLOUR_NAMES].to_numpy().mean(0)
            d_cent = float(np.linalg.norm(v - kmu / ksd))
            dists = np.linalg.norm(Kslide.to_numpy() - v, axis=1)
            srows.append(dict(cohort=name, slide=s, n=len(gg),
                              rho=round(float(spearmanr(gg.y, gg.pred).statistic), 4),
                              colour_dist_to_KPMP_centroid=round(d_cent, 3),
                              colour_dist_to_nearest_KPMP_slide=round(float(dists.min()), 3)))
    sdf = pd.DataFrame(srows)
    sdf.to_csv(f"{OUT_T}/61d_slide_colour_distance.csv", index=False)

    g25 = sdf[sdf.cohort == "GSE250138"]
    r1 = spearmanr(g25.colour_dist_to_KPMP_centroid, g25.rho)
    r2 = spearmanr(g25.colour_dist_to_nearest_KPMP_slide, g25.rho)
    print(f"[F   ] GSE250138 (n={len(g25)} slides): rho(per-slide transfer, colour distance to "
          f"KPMP centroid) = {r1.statistic:+.3f} p={r1.pvalue:.3f} | nearest-slide distance "
          f"{r2.statistic:+.3f} p={r2.pvalue:.3f}", flush=True)

    # ================================================================= H within-KPMP disease shift
    # reference for "how much does a within-cohort, same-platform tissue/disease shift cost?"
    kd = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")["disease"].astype(str).to_numpy()
    drows = []
    for d in np.unique(kd):
        tr, te = kd != d, kd == d
        md_, sd_ = fit_ridge_std(K["E"][tr], K["y"][tr])
        pred = md_.predict(sd_.transform(K["E"][te]))
        rs = per_sample_rho(K["y"][te], pred, K["sample"][te])
        drows.append(dict(held_out_disease=d, n_spots=int(te.sum()),
                          n_slides=len(np.unique(K["sample"][te])),
                          spearman_per_sample_median=round(float(np.median(rs)), 4),
                          auc_topquartile=round(auc_topq(K["y"][te], pred, K["sample"][te]), 4)))
        print(f"[H   ] leave-one-disease-out held={d:32s} per-sample {drows[-1]['spearman_per_sample_median']:+.3f}",
              flush=True)
    pd.DataFrame(drows).to_csv(f"{OUT_T}/61d_within_kpmp_disease_transfer.csv", index=False)

    # ================================================================= figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))

    # a: colour shift, top features
    ft = pd.DataFrame(feat_rows)
    top = ft[ft.cohort == "GSE250138"].assign(a=lambda d: d.cohen_d_slide.abs()) \
        .nlargest(8, "a").feature.tolist()
    w = 0.27
    for i, (nm, col) in enumerate([("GSE250138", CP["jama"][1]),
                                   ("GSE304669", CP["jama"][2]),
                                   ("GSE322686_mouse", CP["jama"][4])]):
        v = [ft[(ft.cohort == nm) & (ft.feature == f)].cohen_d_slide.iloc[0] for f in top]
        ax[0, 0].bar(np.arange(len(top)) + i * w, v, width=w, color=col, label=nm.split("_")[0])
    ax[0, 0].set_xticks(np.arange(len(top)) + w)
    ax[0, 0].set_xticklabels(top, rotation=45, ha="right", fontsize=7)
    ax[0, 0].axhline(0, color="k", lw=0.5)
    ax[0, 0].set_ylabel("Cohen's d vs KPMP (per-slide means)")
    ax[0, 0].set_title("a  stain/colour shift")
    ax[0, 0].legend(fontsize=7, frameon=False)

    # b: embedding shift ratio
    ax[0, 1].bar(range(len(shift_df)), shift_df.imb_shift_ratio,
                 color=[CP["jama"][1], CP["jama"][2], CP["jama"][4]])
    ax[0, 1].axhline(1, color="0.5", ls=":", lw=0.8)
    ax[0, 1].set_xticks(range(len(shift_df)))
    ax[0, 1].set_xticklabels([c.split("_")[0] for c in shift_df.cohort], fontsize=7, rotation=20)
    ax[0, 1].set_ylabel("embedding shift / within-cohort null")
    ax[0, 1].set_title("b  embedding-space shift")

    # c: transfer matrix
    M = tmdf.pivot(index="train", columns="test", values="spearman_per_sample").reindex(
        index=human, columns=human).to_numpy(float)
    im = ax[0, 2].imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    ax[0, 2].set_xticks(range(3)); ax[0, 2].set_xticklabels(human, fontsize=7, rotation=20)
    ax[0, 2].set_yticks(range(3)); ax[0, 2].set_yticklabels(human, fontsize=7)
    for i in range(3):
        for j in range(3):
            ax[0, 2].text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                          color="white" if abs(M[i, j]) > 0.35 else "black")
    ax[0, 2].set_title("c  zero-shot transfer (per-sample rho)")
    ax[0, 2].set_xlabel("test cohort"); ax[0, 2].set_ylabel("train cohort")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)

    # d: slide transfer vs colour distance
    for i, nm in enumerate(["GSE250138", "GSE304669"]):
        d = sdf[sdf.cohort == nm]
        ax[1, 0].scatter(d.colour_dist_to_KPMP_centroid, d.rho, s=28,
                         color=CP["jama"][1 + i], label=nm, alpha=0.85)
    ax[1, 0].axhline(0, color="0.6", lw=0.7)
    ax[1, 0].set_xlabel("slide's colour distance to the KPMP centroid")
    ax[1, 0].set_ylabel("per-slide zero-shot rho")
    ax[1, 0].set_title(f"d  does a KPMP-like slide transfer better?\n"
                       f"GSE250138 rho={r1.statistic:+.2f} (p={r1.pvalue:.2f})")
    ax[1, 0].legend(fontsize=7, frameon=False)

    # e: variance decomposition + within/between rho
    x = np.arange(len(anat_df))
    xs = np.arange(len(shift_df))
    ax[1, 1].bar(x - 0.2, anat_df.between_slide_var_frac, width=0.4,
                 color=CP["jama"][0], label="between-slide variance frac (target)")
    ax[1, 1].bar(x + 0.2, np.abs(anat_df.zs_within_slide_rho), width=0.4,
                 color=CP["jama"][1], label="|zero-shot within-slide rho|")
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels([c.split("_")[0] for c in anat_df.cohort], fontsize=7, rotation=20)
    ax[1, 1].set_title("e  where the target variance lives")
    ax[1, 1].legend(fontsize=6, frameon=False)

    # f: direction agreement (standardised space) + KPMP split-half reference
    ax[1, 2].bar(xs, shift_df.weight_cosine_std_vs_KPMP,
                 color=[CP["jama"][1], CP["jama"][2], CP["jama"][4]])
    ax[1, 2].axhline(float(np.median(half_cos)), color="0.5", ls=":", lw=0.8)
    ax[1, 2].text(0.03, float(np.median(half_cos)),
                  f"KPMP split-half {np.median(half_cos):.2f}", fontsize=7, color="0.4", va="bottom")
    ax[1, 2].axhline(0, color="0.6", lw=0.7)
    ax[1, 2].set_xticks(xs)
    ax[1, 2].set_xticklabels([c.split("_")[0] for c in shift_df.cohort], fontsize=7, rotation=20)
    ax[1, 2].set_ylabel("cosine(w_KPMP, w_cohort)  [std space]")
    ax[1, 2].set_title("f  is the learned direction the same?")

    fig.tight_layout()
    fig.savefig(f"{OUT_P}/61d_cohort_gap_anatomy.pdf")
    fig.savefig(f"{OUT_P}/61d_cohort_gap_anatomy.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + shift_df.to_string(index=False))
    print("\n" + anat_df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
