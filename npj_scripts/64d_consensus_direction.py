#!/usr/bin/env python3
"""
64d_consensus_direction.py — can a COHORT-STABLE direction be built from two cohorts and transfer?

64a showed that pooling two cohorts' labelled spots helps (KPMP+GSE304669 -> GSE250138: 0.200 -> 0.337)
but the pooled ridge is dominated by whichever cohort has more spots. Here we instead ask whether a
direction can be *combined* across cohorts explicitly and tested on the held-out third cohort:

  d_mean   unit-normalised w1 + w2 (equal weight to the cohorts)
  d_stab   sign-stability intersection: keep a dimension only if w1 and w2 have the same sign
  d_min    same, but the magnitude is min(|w1|, |w2|) (conservative consensus)
  d_uni    direction from the univariate correlations u_j = corr(E_j, y) in the two training
           cohorts: keep dims whose u has the same sign in both, weight by min(|u1|, |u2|)

All directions live in each cohort's own z-scored feature space (StandardScaler per cohort); the
held-out cohort is z-scored with its own statistics, the same convention as 61d's standardised-space
cosine. Reference rows: 64a's pooled training and the within-cohort LODO ceilings.

Outputs (prefix 64d_):
  Tables/64d_consensus_direction_summary.csv
  Plots/64d_consensus_direction.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: not needed - 8 s, a handful of ridge fits on cached arrays.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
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
COHORTS = ["KPMP", "GSE250138", "GSE304669"]
LODO_CEILING = {"KPMP": 0.4994, "GSE250138": 0.5909, "GSE304669": 0.3983}


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy())
    return out


def metrics(y, pred, sample):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
             if len(np.unique(y[sample == s])) > 1]
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4))


def main():
    t0 = time.time()
    co = load()
    rows = []

    for target in COHORTS:
        train = [c for c in COHORTS if c != target]
        ws, us, zs = {}, {}, {}
        for c in train:
            sc = StandardScaler().fit(co[c]["E"])
            Z = sc.transform(co[c]["E"]).astype(np.float32)
            zs[c] = Z
            m = RidgeCV(alphas=ALPHAS).fit(Z, co[c]["y"])
            ws[c] = m.coef_.astype(np.float64)
            # univariate correlation of each dim with y (in z-scored space)
            yc = co[c]["y"] - co[c]["y"].mean()
            us[c] = (Z.T @ yc) / (len(yc) * (Z.std(0) + 1e-9) * (yc.std() + 1e-9))
            print(f"[fit] {c:10s} n={len(Z)} alpha={m.alpha_:.4g}", flush=True)

        a, b = train
        w1, w2 = ws[a] / (np.linalg.norm(ws[a]) + 1e-12), ws[b] / (np.linalg.norm(ws[b]) + 1e-12)
        u1, u2 = us[a], us[b]

        dirs = {}
        dirs["d_mean"] = w1 + w2
        same = np.sign(ws[a]) == np.sign(ws[b])
        dirs["d_stab"] = np.where(same, (ws[a] + ws[b]) / 2.0, 0.0)
        dirs["d_min"] = np.where(same, np.sign(ws[a]) * np.minimum(np.abs(ws[a]), np.abs(ws[b])), 0.0)
        usame = np.sign(u1) == np.sign(u2)
        dirs["d_uni"] = np.where(usame, np.sign(u1) * np.minimum(np.abs(u1), np.abs(u2)), 0.0)

        sct = StandardScaler().fit(co[target]["E"])
        Zt = sct.transform(co[target]["E"]).astype(np.float32)

        for name, d in dirs.items():
            pred = Zt @ d
            met = metrics(co[target]["y"], pred, co[target]["sample"])
            rows.append(dict(target=target, trained_on="+".join(train), variant=name,
                             n_dims_used=int(np.sum(d != 0)), **met))
            print(f"[{name:7s}] {'+'.join(train):20s} -> {target:10s} "
                  f"per-sample {met['spearman_per_sample_median']:+.3f} "
                  f"(n_dims {int(np.sum(d != 0))})", flush=True)

    df = pd.DataFrame(rows)[["target", "trained_on", "variant", "n_dims_used", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median", "between_sample"]]
    df["within_cohort_LODO_ceiling"] = df.target.map(LODO_CEILING)
    df.to_csv(f"{OUT_T}/64d_consensus_direction_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    variants = ["d_mean", "d_stab", "d_min", "d_uni"]
    cols = [CP["jama"][0], CP["jama"][1], CP["jama"][2], CP["jama"][4]]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    w = 0.2
    for i, v in enumerate(variants):
        vals, xs = [], []
        for j, c in enumerate(COHORTS):
            sub = df[(df.target == c) & (df.variant == v)]
            if len(sub):
                vals.append(float(sub.spearman_per_sample_median.iloc[0]))
                xs.append(j + (i - 1.5) * w)
        ax.bar(xs, vals, width=w, color=cols[i], label=v)
    for j, c in enumerate(COHORTS):
        ax.hlines(LODO_CEILING[c], j - 0.42, j + 0.42, color="0.4", ls="--", lw=1)
        ax.text(j + 0.43, LODO_CEILING[c], f"{LODO_CEILING[c]:.2f}", fontsize=6.5, color="0.3")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(COHORTS)))
    ax.set_xticklabels(COHORTS)
    ax.set_ylabel("per-sample Spearman (target)")
    ax.set_title("consensus direction from the other two cohorts")
    ax.legend(fontsize=7, frameon=False)
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/64d_consensus_direction.pdf")
    fig.savefig(f"{OUT_P}/64d_consensus_direction.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
