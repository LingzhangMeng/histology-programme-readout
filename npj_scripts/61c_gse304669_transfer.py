#!/usr/bin/env python3
"""
61c_gse304669_transfer.py — SECOND human external cohort: does the KPMP-trained
histology -> programme model transfer to GSE304669 (Visium CytAssist FFPE kidney-transplant
biopsies), and does one labelled donor repair it?

Design (identical protocol to 57c + 58a + 60c/60d):
  * features : Phikon ViT-B/16 CLS embeddings of the FOV-matched GSE304669 tiles (61b)
               + the 27-d colour descriptor as the baseline reference
  * zero-shot: the SAME KPMP model — StandardScaler + RidgeCV fitted on all 25,851 KPMP spots
               (phikon_raw -> score_full_resid). NO refit on GSE304669.
  * metrics  : per-sample Spearman (= per-donor: 1 slide per biopsy), pooled Spearman,
               AUC for top-quartile spots, between-sample correlation
  * ceiling  : leave-one-donor-out ridge inside GSE304669 (the cohort's own ceiling)
  * control  : within-sample label shuffle; PLUS an in-run positive control that reproduces
               57c's GSE250138 zero-shot (0.1998 per-sample / 0.5805 AUC) to 4 dp — abort if not
  * few-shot : KPMP + k GSE304669 donors, held-out donor scored, EVERY subset enumerated
               (C(3,k) = 3, 3, 1 for k = 1, 2, 3), Ridge alpha from the KPMP RidgeCV fit
  * parallel : Phikon forward pass batched on the GPU (BATCH = 64); the LODO folds and the
               few-shot fits run under joblib (N_JOBS = min(8, cpu_count))

Outputs (prefix 61c_):
  Tables/61c_gse304669_transfer_summary.csv
  Tables/61c_gse304669_transfer_persample.csv
  Tables/61c_gse304669_fewshot.csv
  Plots/61c_gse304669_transfer.{pdf,jpeg}
  feats : 0_Dataset/GSE304669/feats/{phikon_raw,colour_raw}.npy
Env : /home/meng/envs/spatial/bin/python (torch + transformers). Seeds = 0.
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModel

from sklearn.linear_model import RidgeCV, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
K_FEAT = f"{OBJ}/GSE183456/feats"
T_FEAT = f"{OBJ}/GSE304669/feats"
G_FEAT = f"{OBJ}/GSE250138/feats"
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
T_INDEX = f"{OUT_T}/61b_gse304669_tile_index.csv"
T_TILE = f"{OBJ}/GSE304669/tiles"

ALPHAS = np.logspace(-1, 4, 11)
BATCH = 64
MODEL_ID = "owkin/phikon"
N_JOBS = min(8, os.cpu_count() or 1)


def _lodo_fold(E, y, donor, d):
    """One leave-one-donor-out fold (module level so joblib can ship it)."""
    tr, te = donor != d, donor == d
    s = StandardScaler().fit(E[tr])
    mod = RidgeCV(alphas=ALPHAS).fit(s.transform(E[tr]), y[tr])
    return te, mod.predict(s.transform(E[te]))


def _fewshot_task(Ek, yk, Et, yt, donor, sel, held, alpha0):
    """One few-shot fit: KPMP + the `sel` donors, scored on the held-out donor."""
    msk = np.isin(donor, list(sel)) if sel else np.zeros(len(donor), bool)
    Xtr = np.concatenate([Ek, Et[msk]]) if sel else Ek
    ytr = np.concatenate([yk, yt[msk]]) if sel else yk
    sc = StandardScaler().fit(Xtr)
    mod = Ridge(alpha=alpha0).fit(sc.transform(Xtr), ytr)
    te = donor == held
    return held, spearmanr(yt[te], mod.predict(sc.transform(Et[te]))).statistic


def phikon_embed(idx, tile_dir, cache):
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 768), np.float32)
    t0 = time.time()
    for acc, g in idx.groupby("accession"):
        arr = np.load(os.path.join(tile_dir, f"tiles224_{acc}.npy"))
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon] {acc} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def colour_desc(a):
    rgb_mean = a.mean(axis=(1, 2))
    rgb_std = a.std(axis=(1, 2))
    gray = a.mean(axis=3)
    q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
    hist = hist / hist.sum(1, keepdims=True)
    return np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1).astype(np.float32)


def colour_for(idx, tile_dir, cache):
    if os.path.exists(cache):
        return np.load(cache)
    out = np.zeros((len(idx), 27), np.float32)
    for acc, g in idx.groupby("accession"):
        arr = np.load(os.path.join(tile_dir, f"tiles224_{acc}.npy"), mmap_mode="r")
        out[g.index.to_numpy()] = colour_desc(arr[g.tile_row.to_numpy()].astype(np.float32))
    np.save(cache, out)
    return out


def metrics(pred, y, sample, donor):
    per_s = []
    for s in np.unique(sample):
        m = sample == s
        if len(np.unique(y[m])) > 1:
            per_s.append(spearmanr(y[m], pred[m]).statistic)
    per_d = []
    for d in np.unique(donor):
        m = donor == d
        per_d.append(spearmanr(y[m], pred[m]).statistic)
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
                spearman_per_donor_median=round(float(np.median(per_d)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4)), per_s, per_d


def main():
    t0 = time.time()
    os.makedirs(T_FEAT, exist_ok=True)

    t = pd.read_csv(T_INDEX)
    sample = t.accession.to_numpy()
    donor = t.donor.to_numpy()
    yt = t.score_full_resid.to_numpy(float)
    print(f"[GSE304669] {len(t)} spots, {t.accession.nunique()} samples, {t.donor.nunique()} donors",
          flush=True)

    k = pd.read_csv(K_INDEX)
    yk = k.score_full_resid.to_numpy(float)
    Ek = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    Ck = np.load(os.path.join(K_FEAT, "colour_raw.npy")).astype(np.float32)

    Et = phikon_embed(t, T_TILE, os.path.join(T_FEAT, "phikon_raw.npy")).astype(np.float32)
    Ct = colour_for(t, T_TILE, os.path.join(T_FEAT, "colour_raw.npy"))

    # ---- in-run positive control: reproduce 57c's GSE250138 zero-shot to 4 dp -------------
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    Eg = np.load(os.path.join(G_FEAT, "phikon_raw.npy")).astype(np.float32)
    yg = g.score_full_resid.to_numpy(float)
    sg = g.accession.to_numpy()
    dg = g["sample"].str.split("_").str[0].to_numpy()
    sc0 = StandardScaler().fit(Ek)
    m0 = RidgeCV(alphas=ALPHAS).fit(sc0.transform(Ek), yk)
    met0, _, _ = metrics(m0.predict(sc0.transform(Eg)), yg, sg, dg)
    ok = (abs(met0["spearman_per_sample_median"] - 0.1998) < 1e-4
          and abs(met0["auc_topquartile_median"] - 0.5805) < 1e-4)
    print(f"[control] GSE250138 zero-shot reproduced: {met0['spearman_per_sample_median']:+.4f} "
          f"(57c 0.1998), AUC {met0['auc_topquartile_median']:.4f} (57c 0.5805) -> "
          f"{'OK' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        raise SystemExit("positive control failed — aborting")

    rows, ps_rows = [], []
    ps_sample = np.unique(sample)

    # ---- zero-shot (KPMP-trained model -> GSE304669)
    for tag, Ek_, Et_ in [("phikon_zeroshot", Ek, Et), ("colour_zeroshot", Ck, Ct)]:
        sc = StandardScaler().fit(Ek_)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Ek_), yk)
        pred = m.predict(sc.transform(Et_))
        met, per_s, per_d = metrics(pred, yt, sample, donor)
        met["model"] = tag
        rows.append(met)
        for i, s in enumerate(ps_sample):
            ps_rows.append(dict(model=tag, sample=s, spearman=round(float(per_s[i]), 4)))
        print(f"[{tag:20s}] pooled={met['spearman_pooled']:+.3f} "
              f"per-sample={met['spearman_per_sample_median']:+.3f} "
              f"per-donor={met['spearman_per_donor_median']:+.3f} "
              f"AUC={met['auc_topquartile_median']:.3f} between={met['between_sample']:+.3f}",
              flush=True)

    # ---- within-cohort ceiling: leave-one-donor-out inside GSE304669
    from joblib import Parallel, delayed
    folds = Parallel(n_jobs=N_JOBS)(delayed(_lodo_fold)(Et, yt, donor, d) for d in np.unique(donor))
    p = np.empty(len(yt))
    for te, pr in folds:
        p[te] = pr
    met, per_s, per_d = metrics(p, yt, sample, donor)
    met["model"] = "phikon_within_cohort_LODO"
    rows.append(met)
    for i, s in enumerate(ps_sample):
        ps_rows.append(dict(model="phikon_within_cohort_LODO", sample=s,
                            spearman=round(float(per_s[i]), 4)))
    print(f"[{'within LODO':20s}] pooled={met['spearman_pooled']:+.3f} "
          f"per-sample={met['spearman_per_sample_median']:+.3f} "
          f"AUC={met['auc_topquartile_median']:.3f}", flush=True)

    # ---- within-cohort ceiling, colour descriptor (baseline reference)
    p = np.empty(len(yt))
    for d in np.unique(donor):
        tr, te = donor != d, donor == d
        s = StandardScaler().fit(Ct[tr])
        mm = RidgeCV(alphas=ALPHAS).fit(s.transform(Ct[tr]), yt[tr])
        p[te] = mm.predict(s.transform(Ct[te]))
    met, _, _ = metrics(p, yt, sample, donor)
    met["model"] = "colour_within_cohort_LODO"
    rows.append(met)
    print(f"[{'colour LODO':20s}] pooled={met['spearman_pooled']:+.3f} "
          f"per-sample={met['spearman_per_sample_median']:+.3f}", flush=True)

    # ---- control: within-sample label shuffle
    rng = np.random.default_rng(SEED)
    ysh = yt.copy()
    for s in np.unique(sample):
        msk = sample == s
        ysh[msk] = rng.permutation(ysh[msk])
    pred = m0.predict(sc0.transform(Et))
    met, _, _ = metrics(pred, ysh, sample, donor)
    met["model"] = "phikon_zeroshot_shuffled"
    rows.append(met)
    print(f"[{'shuffled ctrl':20s}] pooled={met['spearman_pooled']:+.3f}", flush=True)

    summ = pd.DataFrame(rows)[["model", "spearman_pooled", "spearman_per_sample_median",
                               "spearman_per_donor_median", "auc_topquartile_median",
                               "between_sample"]]
    summ.to_csv(f"{OUT_T}/61c_gse304669_transfer_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/61c_gse304669_transfer_persample.csv", index=False)

    # ---- few-shot: KPMP + k GSE304669 donors (every subset enumerated)
    alpha0 = float(m0.alpha_)
    print(f"[alpha] KPMP RidgeCV alpha = {alpha0:.4g}", flush=True)
    donors = list(pd.unique(donor))
    fs = []
    for kk in [0, 1, 2, 3]:
        tasks = []
        for held in donors:
            others = [d for d in donors if d != held]
            subsets = [()] if kk == 0 else list(itertools.combinations(others, kk))
            tasks += [(sel, held) for sel in subsets]
        res = Parallel(n_jobs=N_JOBS)(delayed(_fewshot_task)(
            Ek, yk, Et, yt, donor, sel, held, alpha0) for sel, held in tasks)
        per_s = [r[1] for r in res]
        fs.append(dict(k_donors=kk, n_scores=len(per_s),
                       per_donor_rho_median=round(float(np.median(per_s)), 4),
                       per_donor_rho_min=round(float(np.min(per_s)), 4),
                       per_donor_rho_max=round(float(np.max(per_s)), 4)))
        print(f"[fewshot k={kk}] per-donor median {np.median(per_s):+.3f} "
              f"(min {np.min(per_s):+.3f}, max {np.max(per_s):+.3f}, n={len(per_s)})", flush=True)
    fsdf = pd.DataFrame(fs)
    fsdf.to_csv(f"{OUT_T}/61c_gse304669_fewshot.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ps = pd.DataFrame(ps_rows)
    names = list(summ.model)
    ax[0].boxplot([ps.query("model == @n").spearman.to_numpy() for n in names], tick_labels=names)
    ax[0].tick_params(axis="x", rotation=30, labelsize=7)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("per-sample Spearman")
    ax[0].set_title("a  GSE304669 (kidney transplant)")

    ax[1].scatter(m0.predict(sc0.transform(Et)), yt, s=1, alpha=0.15, color=CP["jama"][1],
                  rasterized=True)
    ax[1].set_xlabel("predicted (KPMP-trained Phikon ridge)")
    ax[1].set_ylabel("observed programme score (GSE304669)")
    ax[1].set_title("b  zero-shot predictions")

    ax[2].plot(fsdf.k_donors, fsdf.per_donor_rho_median, "o-", color=CP["jama"][1], lw=1.6, ms=6)
    ax[2].fill_between(fsdf.k_donors, fsdf.per_donor_rho_min, fsdf.per_donor_rho_max,
                       color=CP["jama"][1], alpha=0.15, lw=0)
    ceil = float(summ.set_index("model").loc["phikon_within_cohort_LODO",
                                              "spearman_per_sample_median"])
    ax[2].axhline(ceil, color="0.55", ls=":", lw=0.8)
    ax[2].text(0.03, ceil, f"within-cohort ceiling {ceil:.2f}", fontsize=7, color="0.4", va="bottom")
    ax[2].axhline(0, color="0.6", lw=0.7)
    ax[2].set_xlabel("labelled GSE304669 donors added to KPMP")
    ax[2].set_ylabel("held-out donor Spearman")
    ax[2].set_title("c  few-shot adaptation")
    ax[2].set_xticks(fsdf.k_donors)
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/61c_gse304669_transfer.pdf")
    fig.savefig(f"{OUT_P}/61c_gse304669_transfer.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
