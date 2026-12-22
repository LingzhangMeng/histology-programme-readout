#!/usr/bin/env python3
"""
64b_combat_embeddings.py — ComBat (empirical-Bayes batch correction) on the Phikon embeddings.

Literature route (J Pathol Inform 2024, PMID 39398947): batch-correct PATCH EMBEDDINGS with ComBat
before fitting the downstream model. We tried z-score and CORAL on the embeddings (58a) — both
failed — but never the empirical-Bayes shrinkage version that is standard in computational
pathology.

Design (cached features only):
  * X = the 3 human cohorts' 768-d Phikon embeddings concatenated, batch = cohort
  * neuroCombat (parametric EB, no biological covariates) -> X_combat
  * diagnostics: cohort separability before/after (logistic-regression AUC, leave-one-donor-out)
                 and the 61d mean-shift statistic before/after
  * then the same transfer evaluations as 61d / 64a:
      - zero-shot  KPMP -> GSE250138 / GSE304669     (ComBat'd)
      - leave-one-cohort-out pooled training (ComBat'd), for comparison with 64a
  * in-run control: the raw (non-ComBat) zero-shot must reproduce 61c's 0.1998 / -0.0016

Outputs (prefix 64b_):
  Tables/64b_combat_diagnostics.csv
  Tables/64b_combat_transfer_summary.csv
  <DATA>/GSE183456/feats/…  (nothing written; features stay in memory)
Env : /home/meng/envs/sidish_env/bin/python (neuroCombat 0.2.12, numpy 1.26.4 pinned). Seeds = 0.
Parallelism: not needed - one neuroCombat call (single-threaded by design, ~2 min) plus a few ridge fits.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from neuroCombat import neuroCombat

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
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
                       sample=k.gsm.astype(str).to_numpy(), donor=k.donor.to_numpy(str))
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy(),
                            donor=g["sample"].str.split("_").str[0].to_numpy(str))
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy(),
                            donor=t.donor.astype(str).to_numpy())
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


def cohort_auc(E_by, donor_by):
    """Leave-one-donor-out AUC of a logistic regression that predicts cohort 0 vs 1."""
    X = np.concatenate([E_by[0], E_by[1]])
    yl = np.concatenate([np.zeros(len(E_by[0])), np.ones(len(E_by[1]))])
    grp = np.concatenate([donor_by[0], donor_by[1]])
    pr = np.empty(len(yl))
    for d in np.unique(grp):
        tr, te = grp != d, grp == d
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), yl[tr])
        pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(yl, pr))


def shift_stat(A, B):
    mu = A.mean(0) - B.mean(0)
    return float(np.linalg.norm(mu) / np.sqrt(0.5 * (A.var(0).sum() + B.var(0).sum())))


def main():
    t0 = time.time()
    co = load()

    X = np.concatenate([co[c]["E"] for c in COHORTS])
    batch = np.concatenate([[c] * len(co[c]["E"]) for c in COHORTS])
    print(f"[in] X {X.shape}, batches {pd.Series(batch).value_counts().to_dict()}", flush=True)

    covars = pd.DataFrame({"batch": batch})
    res = neuroCombat(dat=X.T, covars=covars, batch_col="batch", eb=True, parametric=True)
    Xc = np.asarray(res["data"]).T.astype(np.float32)      # back to samples x features
    print(f"[combat] done, X_combat {Xc.shape}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- diagnostics
    diag = []
    off = 0
    idx = {}
    for c in COHORTS:
        idx[c] = slice(off, off + len(co[c]["E"]))
        off += len(co[c]["E"])

    for tag, Xall in [("raw", X), ("combat", Xc)]:
        for i, a in enumerate(COHORTS):
            for b in COHORTS[i + 1:]:
                auc = cohort_auc([Xall[idx[a]], Xall[idx[b]]],
                                 [co[a]["donor"], co[b]["donor"]])
                sh = shift_stat(Xall[idx[a]], Xall[idx[b]])
                diag.append(dict(variant=tag, pair=f"{a}|{b}", cohort_auc=round(auc, 4),
                                 shift_stat=round(sh, 4)))
                print(f"[diag] {tag:7s} {a:10s}|{b:10s} cohort AUC {auc:.3f} shift {sh:.3f}",
                      flush=True)
    pd.DataFrame(diag).to_csv(f"{OUT_T}/64b_combat_diagnostics.csv", index=False)

    # ---- in-run control: raw zero-shot must reproduce 61c (0.1998 / -0.0016)
    sc = StandardScaler().fit(co["KPMP"]["E"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    ctrl = {}
    for c, exp in [("GSE250138", 0.1998), ("GSE304669", -0.0016)]:
        pred = m.predict(sc.transform(co[c]["E"]))
        ctrl[c] = float(np.median([spearmanr(co[c]["y"][co[c]["sample"] == s],
                                             pred[co[c]["sample"] == s]).statistic
                                   for s in np.unique(co[c]["sample"])]))
        print(f"[control] raw KPMP -> {c}: {ctrl[c]:+.4f} (61c {exp:+.4f})", flush=True)
        if abs(ctrl[c] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    # ---- ComBat'd transfer: zero-shot and leave-one-cohort-out pooled
    rows = []
    Ec = {c: Xc[idx[c]] for c in COHORTS}

    sc = StandardScaler().fit(Ec["KPMP"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ec["KPMP"]), co["KPMP"]["y"])
    for c in COHORTS[1:]:
        rows.append(dict(target=c, trained_on="KPMP", variant="combat_zeroshot",
                         **metrics(co[c]["y"], m.predict(sc.transform(Ec[c])), co[c]["sample"])))
        print(f"[zs  ] combat KPMP -> {c:10s} per-sample "
              f"{rows[-1]['spearman_per_sample_median']:+.3f}", flush=True)

    for target in COHORTS:
        train = [c for c in COHORTS if c != target]
        Etr = np.concatenate([Ec[c] for c in train])
        ytr = np.concatenate([co[c]["y"] for c in train])
        sc2 = StandardScaler().fit(Etr)
        m2 = RidgeCV(alphas=ALPHAS).fit(sc2.transform(Etr), ytr)
        rows.append(dict(target=target, trained_on="+".join(train), variant="combat_pool",
                         **metrics(co[target]["y"], m2.predict(sc2.transform(Ec[target])),
                                   co[target]["sample"])))
        print(f"[pool] combat {'+'.join(train):20s} -> {target:10s} per-sample "
              f"{rows[-1]['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["target", "trained_on", "variant", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median",
                             "between_sample"]]
    df["within_cohort_LODO_ceiling"] = df.target.map(LODO_CEILING)
    df.to_csv(f"{OUT_T}/64b_combat_transfer_summary.csv", index=False)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
