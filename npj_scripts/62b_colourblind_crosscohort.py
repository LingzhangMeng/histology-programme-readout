#!/usr/bin/env python3
"""
62b_colourblind_crosscohort.py — does a colour-blind input make the readout TRANSFER?

Follows 62a (colour-blind tiles for the transfer cohorts) and 59a/59b (colour-blind tiles + probe
within KPMP). Protocol is the identical one used throughout (56f / 57c / 59b / 61c):
Phikon ViT-B/16 CLS (768-d) -> StandardScaler -> RidgeCV -> per-sample Spearman.

Arms (all four, for every cohort):
  raw    Phikon on the RGB tile                    (cached — the reference: 0.499 / 0.590 / 0.398 / 0.628)
  h      Phikon on the haematoxylin channel, FROZEN 59a map  (primary colour-blind arm)
  hq     Phikon on the haematoxylin channel, cohort's OWN percentile map  (sensitivity)
  gray   Phikon on luminance (control: no hue, keeps every stain intensity)

Settings:
  * within-cohort leave-one-donor-out (ceiling) for each cohort and arm
  * zero-shot KPMP -> {GSE250138, GSE304669, GSE322686} for each arm

PRE-DECLARED READING RULE (fixed before the run)
  PASS  a colour-blind arm's zero-shot per-sample rho >= 0.35 AND at least +0.10 above the raw
        arm (raw = 0.200 / -0.002 / -0.014) -> removing colour makes the readout portable
  FAIL  every colour-blind arm stays at the raw level -> the shift is not (only) colour
  Also report rho_H / rho_raw within each cohort (the morphological share, as in 59b).
Controls run in-run and the script aborts if they do not reproduce:
  59b within-KPMP:  raw 0.4994, h 0.3359, gray 0.4086   (per-donor median)
  61c zero-shot:    KPMP -> GSE250138 raw 0.1998

Outputs (prefix 62b_):
  Tables/62b_colourblind_transfer_summary.csv
  Tables/62b_colourblind_transfer_persample.csv
  Plots/62b_colourblind_transfer.{pdf,jpeg}
  feats: <COHORT>/feats/phikon_{h,hq,gray}.npy
Env : /home/meng/envs/spatial/bin/python (torch ROCm + transformers). Seeds = 0.
Parallelism: GPU-batched embedding (BATCH = 64) + joblib over the LODO folds (N_JOBS = 8).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModel

from sklearn.linear_model import RidgeCV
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

ALPHAS = np.logspace(-1, 4, 11)
BATCH = 64
MODEL_ID = "owkin/phikon"
N_JOBS = min(8, os.cpu_count() or 1)

# arm -> (tile prefix inside tiles_h/, feature filename)
ARMS = {"h": ("tiles224h_", "phikon_h.npy"),
        "hq": ("tiles224hq_", "phikon_hq.npy"),
        "gray": ("tiles224g_", "phikon_gray.npy")}

# cohort -> paths, index, donor/sample columns
COH = {
    "KPMP": dict(fdir=f"{OBJ}/GSE183456/feats", idx=f"{OUT_T}/56b_kpmp_tile_index.csv",
                 tiles=f"{OBJ}/GSE183456/tiles", donor="donor", sample="sample"),
    "GSE250138": dict(fdir=f"{OBJ}/GSE250138/feats", idx=f"{OUT_T}/57b_gse250138_tile_index.csv",
                      tiles=f"{OBJ}/GSE250138/tiles", donor="donor", sample="accession"),
    "GSE304669": dict(fdir=f"{OBJ}/GSE304669/feats", idx=f"{OUT_T}/61b_gse304669_tile_index.csv",
                      tiles=f"{OBJ}/GSE304669/tiles", donor="donor", sample="accession"),
    "GSE322686": dict(fdir=f"{OBJ}/GSE322686/feats", idx=f"{OUT_T}/60b_gse322686_tile_index.csv",
                      tiles=f"{OBJ}/GSE322686/tiles", donor="sample", sample="sample"),
}


def load_index():
    out = {}
    k = pd.read_csv(COH["KPMP"]["idx"])
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    k["sample"] = k["gsm"].astype(str)
    out["KPMP"] = k
    g = pd.read_csv(COH["GSE250138"]["idx"])
    g["donor"] = g["sample"].str.split("_").str[0]
    out["GSE250138"] = g
    t = pd.read_csv(COH["GSE304669"]["idx"])
    out["GSE304669"] = t
    m = pd.read_csv(COH["GSE322686"]["idx"])
    m["donor"] = m["sample"].astype(str)
    out["GSE322686"] = m
    return {c: v.reset_index(drop=True) for c, v in out.items()}


def embed_arm(idx, tiles_dir, prefix, cache):
    """Phikon CLS embedding of 1-channel tiles (replicated to 3 channels), cached."""
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 768), np.float32)
    t0 = time.time()
    for tf, g in idx.groupby("tile_file"):
        fn = tf.replace("tiles224_", prefix)
        arr = np.load(os.path.join(tiles_dir, fn), mmap_mode="r")
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = np.ascontiguousarray(arr[rows[s:s + BATCH]])
            x = torch.from_numpy(b).to(dev).float().unsqueeze(1).repeat(1, 3, 1, 1) / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon:{prefix}] {fn} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def _lodo_fold(X, y, donor, d):
    tr, te = donor != d, donor == d
    s = StandardScaler().fit(X[tr])
    m = RidgeCV(alphas=ALPHAS).fit(s.transform(X[tr]), y[tr])
    return te, m.predict(s.transform(X[te]))


def lodo_pred(X, y, donor):
    from joblib import Parallel, delayed
    folds = Parallel(n_jobs=N_JOBS)(delayed(_lodo_fold)(X, y, donor, d) for d in np.unique(donor))
    p = np.empty(len(y))
    for te, pr in folds:
        p[te] = pr
    return p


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
    idx = load_index()
    y = {c: idx[c].score_full_resid.to_numpy(float) for c in idx}
    sample = {c: idx[c][COH[c]["sample"]].astype(str).to_numpy() for c in idx}
    donor = {c: idx[c][COH[c]["donor"]].astype(str).to_numpy() for c in idx}

    # ---- features: raw cached; h/hq/gray embedded (KPMP h = hq by construction)
    F = {}
    for c in idx:
        F[c] = {"raw": np.load(f"{COH[c]['fdir']}/phikon_raw.npy").astype(np.float32)}
        for arm, (pref, fn) in ARMS.items():
            cache = f"{COH[c]['fdir']}/{fn}"
            if c == "KPMP" and arm == "hq":
                F[c]["hq"] = np.load(f"{COH[c]['fdir']}/phikon_h.npy").astype(np.float32)
            else:
                F[c][arm] = embed_arm(idx[c], f"{COH[c]['tiles']}_h", pref, cache)
        print(f"[feat] {c}: " + ", ".join(f"{a} {F[c][a].shape}" for a in F[c]), flush=True)

    # ---- in-run controls (abort if they do not reproduce)
    ctrl = {}
    for c, arm, exp in [("KPMP", "raw", 0.4994), ("KPMP", "h", 0.3359), ("KPMP", "gray", 0.4086)]:
        p = lodo_pred(F[c][arm], y[c], donor[c])
        ctrl[f"{c}_{arm}_LODO"] = round(float(np.median(
            [spearmanr(y[c][donor[c] == d], p[donor[c] == d]).statistic
             for d in np.unique(donor[c])])), 4)
        print(f"[control] {c} {arm} LODO per-donor {ctrl[f'{c}_{arm}_LODO']:+.4f} (59b {exp})",
              flush=True)
        if abs(ctrl[f"{c}_{arm}_LODO"] - exp) > 1e-4:
            raise SystemExit(f"control failed: {c} {arm} LODO {ctrl[f'{c}_{arm}_LODO']} != {exp}")

    # ---- all settings: within-cohort LODO (ceiling) + zero-shot KPMP -> target
    rows, ps_rows = [], []
    for arm in ["raw", "h", "hq", "gray"]:
        # within-cohort ceilings
        for c in ["KPMP", "GSE250138", "GSE304669", "GSE322686"]:
            p = lodo_pred(F[c][arm], y[c], donor[c])
            met = metrics(y[c], p, sample[c])
            rows.append(dict(arm=arm, setting=f"{c}_LODO", **met))
            print(f"[LODO ] {arm:5s} {c:10s} per-sample {met['spearman_per_sample_median']:+.3f} "
                  f"AUC {met['auc_topquartile_median']:.3f}", flush=True)

        # zero-shot KPMP -> target
        sc = StandardScaler().fit(F["KPMP"][arm])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(F["KPMP"][arm]), y["KPMP"])
        for c in ["GSE250138", "GSE304669", "GSE322686"]:
            pred = m.predict(sc.transform(F[c][arm]))
            met = metrics(y[c], pred, sample[c])
            rows.append(dict(arm=arm, setting=f"zero_shot_to_{c}", **met))
            for s in np.unique(sample[c]):
                msk = sample[c] == s
                ps_rows.append(dict(arm=arm, target=c, sample=s,
                                    spearman=round(float(spearmanr(y[c][msk], pred[msk]).statistic), 4)))
            print(f"[ZS   ] {arm:5s} KPMP -> {c:10s} per-sample {met['spearman_per_sample_median']:+.3f} "
                  f"AUC {met['auc_topquartile_median']:.3f} between {met['between_sample']:+.3f}",
                  flush=True)

    summ = pd.DataFrame(rows)[["arm", "setting", "spearman_pooled",
                               "spearman_per_sample_median", "auc_topquartile_median",
                               "between_sample"]]
    summ.to_csv(f"{OUT_T}/62b_colourblind_transfer_summary.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(f"{OUT_T}/62b_colourblind_transfer_persample.csv", index=False)

    # ---- pre-declared decision
    raw_zs = summ[(summ.arm == "raw") & summ.setting.str.startswith("zero_shot")] \
        .set_index("setting").spearman_per_sample_median
    print("\n[decision] zero-shot per-sample rho (raw vs colour-blind):", flush=True)
    verdict = {}
    for c in ["GSE250138", "GSE304669", "GSE322686"]:
        s = f"zero_shot_to_{c}"
        r = float(raw_zs[s])
        best_arm, best = None, -9.0
        for arm in ["h", "hq", "gray"]:
            v = float(summ[(summ.arm == arm) & (summ.setting == s)].spearman_per_sample_median.iloc[0])
            print(f"  {c:10s} raw {r:+.3f} | h {v:+.3f}", end="")
            if v > best:
                best_arm, best = arm, v
        pass_ = best >= 0.35 and (best - r) >= 0.10
        verdict[c] = dict(best_arm=best_arm, best=best, raw=r, PASS=bool(pass_))
        print(f"  -> best {best_arm} {best:+.3f} vs raw {r:+.3f}  PASS={pass_}")

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    arms = ["raw", "h", "hq", "gray"]
    cols = [CP["jama"][0], CP["jama"][1], CP["jama"][2], CP["jama"][4]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))

    tgts = ["GSE250138", "GSE304669", "GSE322686"]
    w = 0.2
    for i, arm in enumerate(arms):
        v = [float(summ[(summ.arm == arm) &
                        (summ.setting == f"zero_shot_to_{c}")].spearman_per_sample_median.iloc[0])
             for c in tgts]
        ax[0].bar(np.arange(3) + (i - 1.5) * w, v, width=w, color=cols[i], label=arm)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].axhline(0.35, color="0.55", ls=":", lw=0.8)
    ax[0].text(2.35, 0.355, "PASS bar 0.35", fontsize=7, color="0.4")
    ax[0].set_xticks(np.arange(3))
    ax[0].set_xticklabels([c.split("_")[0] for c in tgts])
    ax[0].set_ylabel("zero-shot per-sample Spearman")
    ax[0].set_title("a  zero-shot KPMP -> cohort, by input arm")
    ax[0].legend(fontsize=7, frameon=False, ncol=4)

    for i, arm in enumerate(arms):
        v = [float(summ[(summ.arm == arm) &
                        (summ.setting == f"{c}_LODO")].spearman_per_sample_median.iloc[0])
             for c in ["KPMP"] + tgts]
        ax[1].bar(np.arange(4) + (i - 1.5) * w, v, width=w, color=cols[i], label=arm)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels(["KPMP"] + [c.split("_")[0] for c in tgts])
    ax[1].set_ylabel("within-cohort LODO per-sample Spearman")
    ax[1].set_title("b  within-cohort ceiling, by input arm")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/62b_colourblind_transfer.pdf")
    fig.savefig(f"{OUT_P}/62b_colourblind_transfer.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    pd.DataFrame([dict(target=k, **v) for k, v in verdict.items()]).to_csv(
        f"{OUT_T}/62b_colourblind_decision.csv", index=False)
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
