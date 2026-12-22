#!/usr/bin/env python3
"""
59b_haematoxylin_phikon_probe.py — the colour-blind (haematoxylin-only) Phikon probe.

WHAT THIS DECIDES.  56g showed that Phikon's gain over a 27-number colour descriptor is a
colour-ORTHOGONAL "suppressor direction" — information the colour summary does not carry. That
could still be non-linear colour / stain texture. Here the input itself is made colour-blind
(59a): H channel only (raw), H channel of Reinhard-normalised tiles, H channel per-slide
standardised, and greyscale luminance — and the SAME protocol as 56f is re-run.

Protocol (identical to 56c/56d/56f): Phikon ViT-B/16 CLS embedding (768-d) -> RidgeCV ->
LEAVE-ONE-DONOR-OUT over the 22 KPMP donors -> per-donor Spearman (primary), pooled,
between-slide, AUC top-quartile. Tiles: 25,851 spot tiles, 224 px @ 0.641 um/px.

Features scored here
  phikon_raw     (in-run POSITIVE CONTROL — must reproduce 56f's 0.4994)
  phikon_h       H only, raw tiles
  phikon_hr      H only, Reinhard tiles (stain-normalised)
  phikon_hs      H only, per-slide standardised to the pooled H reference
  phikon_gray    luminance mean(RGB) — no hue, but keeps every stain intensity

References (quoted from the on-disk tables, never recomputed here)
  colour_raw 0.3869 (56d) · colour_slidenorm 0.3013 (56d) · hed_nuclei 0.3739 · hed_slidenorm 0.1852
  phikon_raw 0.4994 · phikon_reinhard 0.3781 (56f)

PRE-DECLARED READING RULE (fixed before the run)
  PASS    phikon_hr per-donor median >= 0.3013 (colour_slidenorm) AND paired Wilcoxon vs
          colour_slidenorm p < 0.05  ->  the colour-orthogonal signal is carried by nuclear
          morphology; the word "morphology" is earned.
  FAIL    phikon_h / phikon_hr at or below the colour baseline -> the gain is stain / colour,
          not morphology -> the claim must be rewritten.
  PARTIAL report rho_H / rho_raw as the morphological share; say "partly nuclear morphology,
          partly stain".

Outputs (prefix 59b_):
  Tables/59b_haematoxylin_summary.csv
  Tables/59b_haematoxylin_perfold.csv
  Tables/59b_haematoxylin_paired.csv
  Tables/59b_haematoxylin_colourr2.csv
  Plots/59b_haematoxylin_probe.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch ROCm + transformers). Seeds = 0.
Parallelism: GPU-bound embedding, no joblib needed (5 feature sets x ~1 min).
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
from scipy.stats import spearmanr, wilcoxon

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
H_DIR = f"{OBJ}/GSE183456/tiles_h"
FEAT_DIR = f"{OBJ}/GSE183456/feats"
INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"

ALPHAS = np.logspace(-1, 4, 11)
BATCH = 64
MODEL_ID = "owkin/phikon"

# new colour-blind feature sets: tag -> (tile-array prefix, embedding cache)
NEW = {
    "phikon_h": ("tiles224h", "phikon_h.npy"),
    "phikon_hr": ("tiles224hr", "phikon_hr.npy"),
    "phikon_hs": ("tiles224hs", "phikon_hs.npy"),
    "phikon_gray": ("tiles224g", "phikon_gray.npy"),
}

# reference per-donor values quoted from the on-disk tables (never recomputed here)
REF_TABLE = {
    "colour_raw": (f"{OUT_T}/56d_colour_diagnosis_perfold.csv", "colour_raw"),
    "colour_slidenorm": (f"{OUT_T}/56d_colour_diagnosis_perfold.csv", "colour_slidenorm"),
    "hed_nuclei": (f"{OUT_T}/56d_colour_diagnosis_perfold.csv", "hed_nuclei"),
    "hed_slidenorm": (f"{OUT_T}/56d_colour_diagnosis_perfold.csv", "hed_slidenorm"),
    "phikon_raw": (f"{OUT_T}/56f_phikon_perfold.csv", "phikon_raw"),
    "phikon_reinhard": (f"{OUT_T}/56f_phikon_perfold.csv", "phikon_reinhard"),
}


# ---------------------------------------------------------------- embedding (GPU)
def phikon_embed_gray(idx, prefix, cache):
    """Phikon CLS embedding of 1-channel tiles (replicated to 3 channels, ImageNet normalised)."""
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    out = np.empty((len(idx), 768), np.float32)
    t0 = time.time()
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(H_DIR, f"{prefix}_{gsm}.npy"))     # (n, 224, 224) uint8
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = np.ascontiguousarray(arr[rows[s:s + BATCH]])          # (m, 224, 224)
            x = torch.from_numpy(b).to(dev).float().unsqueeze(1).repeat(1, 3, 1, 1) / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon:{prefix}] {gsm} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


# ---------------------------------------------------------------- evaluation (identical to 56f)
def oof_ridge(X, y, groups):
    preds = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        sc = StandardScaler().fit(X[tr])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), y[tr])
        preds[te] = m.predict(sc.transform(X[te]))
    return preds


def summarise(tag, y, pred, groups, slides):
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if len(np.unique(y[m])) > 1:
            vals.append(spearmanr(y[m], pred[m]).statistic)
    vals = np.array(vals)
    sm_y = pd.Series(y).groupby(slides).mean()
    sm_p = pd.Series(pred).groupby(slides).mean()
    aucs = []
    for s in np.unique(slides):
        m = slides == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(feature=tag, spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_donor_median=round(float(np.median(vals)), 4),
                spearman_per_donor_q25=round(float(np.percentile(vals, 25)), 4),
                spearman_per_donor_q75=round(float(np.percentile(vals, 75)), 4),
                spearman_between_slide=round(float(spearmanr(sm_y, sm_p).statistic), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4)), vals


def colour_redundancy(E, C):
    """56g's descriptive test: how much of embedding E is linearly colour, and what is left."""
    Cs = StandardScaler().fit_transform(C)
    Es = E - E.mean(0)
    B, *_ = np.linalg.lstsq(Cs, Es, rcond=None)
    R = Es - Cs @ B
    r2 = 1.0 - R.var(0).sum() / Es.var(0).sum()
    return float(r2), R.astype(np.float32)


def main():
    t0 = time.time()
    idx = pd.read_csv(INDEX)
    sc = pd.read_csv(SCORES)[["gsm", "barcode", "title"]]
    idx = idx.merge(sc, on=["gsm", "barcode"], how="left")
    idx["donor"] = idx["title"].astype(str).str.split("/").str[0].str.strip()

    y = idx["score_full_resid"].to_numpy(float)
    groups = idx["donor"].to_numpy()
    slides = idx["gsm"].to_numpy()
    print(f"[in] {len(idx)} spots, {idx.gsm.nunique()} slides, {idx.donor.nunique()} donors", flush=True)

    # ---- embeddings: in-run positive control (phikon_raw, cached from 56f) + the 4 new sets
    F = {"phikon_raw": np.load(f"{FEAT_DIR}/phikon_raw.npy")}
    for tag, (prefix, cache) in NEW.items():
        F[tag] = phikon_embed_gray(idx, prefix, os.path.join(FEAT_DIR, cache))
    print(f"[feat] {', '.join(f'{k}={v.shape}' for k, v in F.items())}  {time.time() - t0:.0f}s", flush=True)

    rows, per = [], []
    for tag, X in F.items():
        p = oof_ridge(X, y, groups)
        s, vals = summarise(tag, y, p, groups, slides)
        s["n_features"] = X.shape[1]
        rows.append(s)
        for g, v in zip(np.unique(groups), vals):
            per.append(dict(feature=tag, donor=g, spearman=round(float(v), 4)))
        print(f"[{tag:16s}] pooled={s['spearman_pooled']:+.3f} perchdon={s['spearman_per_donor_median']:+.3f} "
              f"between={s['spearman_between_slide']:+.3f} AUC={s['auc_topquartile_median']:.3f}", flush=True)

    summary = pd.DataFrame(rows)
    perfold = pd.DataFrame(per)

    # ---- positive control: the re-scored phikon_raw must reproduce 56f's 0.4994
    ref56f = pd.read_csv(f"{OUT_T}/56f_phikon_summary.csv").set_index("feature")
    got = float(summary.loc[summary.feature == "phikon_raw", "spearman_per_donor_median"].iloc[0])
    want = float(ref56f.loc["phikon_raw", "spearman_per_donor_median"])
    if abs(got - want) > 5e-4:
        raise SystemExit(f"POSITIVE CONTROL FAILED: phikon_raw {got} vs 56f {want} — do not report")
    print(f"[control] phikon_raw reproduces 56f exactly: {got} == {want}", flush=True)

    summary.to_csv(f"{OUT_T}/59b_haematoxylin_summary.csv", index=False)
    perfold.to_csv(f"{OUT_T}/59b_haematoxylin_perfold.csv", index=False)

    # ---- colour redundancy of each colour-blind embedding (56g recipe)
    C = np.load(f"{FEAT_DIR}/colour_raw.npy")
    crow = []
    for tag, X in F.items():
        r2, R = colour_redundancy(X, C)
        rho_r = summarise(tag, y, oof_ridge(R, y, groups), groups, slides)[0]["spearman_per_donor_median"]
        rho_e = float(summary.loc[summary.feature == tag, "spearman_per_donor_median"].iloc[0])
        crow.append(dict(embedding=tag, colour_R2=round(r2, 4), rho_embedding=rho_e, rho_residual=rho_r))
        print(f"[colourR2] {tag:16s} R2={r2:.3f}  rho={rho_e:+.3f}  residual={rho_r:+.3f}", flush=True)
    pd.DataFrame(crow).to_csv(f"{OUT_T}/59b_haematoxylin_colourr2.csv", index=False)

    # ---- paired comparisons vs the references (per donor, Wilcoxon + sign counts)
    ref = {}
    for k, (p, f) in REF_TABLE.items():
        d = pd.read_csv(p)
        ref[k] = d.loc[d.feature == f].set_index("donor").spearman
    prow = []
    for tag in F:
        a = perfold.loc[perfold.feature == tag].set_index("donor").spearman
        for rname, rvals in ref.items():
            common = a.index.intersection(rvals.index)
            d = (a.loc[common] - rvals.loc[common]).to_numpy()
            pv = float(wilcoxon(d).pvalue) if len(d) else float("nan")
            prow.append(dict(feature=tag, reference=rname, n=len(d),
                             median_delta=round(float(np.median(d)), 4),
                             n_better=int((d > 0).sum()),
                             wilcoxon_p=round(pv, 5) if pv == pv else np.nan))
            print(f"[paired] {tag:16s} - {rname:17s} delta={np.median(d):+.3f} "
                  f"better {int((d > 0).sum())}/{len(d)} p={pv:.3g}", flush=True)
    pd.DataFrame(prow).to_csv(f"{OUT_T}/59b_haematoxylin_paired.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402

    names = ["colour_raw", "colour_slidenorm", "hed_nuclei", "hed_slidenorm",
             "phikon_raw", "phikon_reinhard", "phikon_h", "phikon_hr", "phikon_hs", "phikon_gray"]
    cols = {"colour_raw": CP["mixed_01"][1], "colour_slidenorm": CP["mixed_03"][0],
            "hed_nuclei": CP["mixed_03"][5], "hed_slidenorm": CP["mixed_02"][0],
            "phikon_raw": CP["jama"][1], "phikon_reinhard": CP["jama"][4],
            "phikon_h": CP["jama"][0], "phikon_hr": CP["jama"][3],
            "phikon_hs": CP["jama"][2], "phikon_gray": CP["nature"][3]}

    data, labels = [], []
    for n in names:
        if n in ref:
            data.append(ref[n].to_numpy())
        else:
            data.append(perfold.loc[perfold.feature == n].spearman.to_numpy())
        labels.append(n.replace("phikon_", "P:").replace("colour_", "col:"))

    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.4))
    bp = ax[0].boxplot(data, tick_labels=labels, patch_artist=True, widths=0.62,
                       medianprops=dict(color="0.15", lw=1.1),
                       flierprops=dict(marker="o", ms=2.5))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(cols[n])
        patch.set_alpha(0.55)
        patch.set_edgecolor(cols[n])
    ax[0].axhline(0.3013, color="0.35", ls="--", lw=0.8)
    ax[0].axhline(0.4994, color="0.55", ls=":", lw=0.8)
    ax[0].set_ylabel("per-donor Spearman (out-of-donor)")
    ax[0].set_title("a  colour-blind inputs vs colour / Phikon references")
    ax[0].tick_params(axis="x", rotation=40, labelsize=7)

    pr = perfold.loc[perfold.feature == "phikon_raw"].set_index("donor").spearman
    ph = perfold.loc[perfold.feature == "phikon_h"].set_index("donor").spearman
    common = pr.index.intersection(ph.index)
    ax[1].scatter(pr.loc[common], ph.loc[common], s=30, c=CP["jama"][3],
                  edgecolors="white", linewidths=0.5)
    ax[1].plot([0, 0.9], [0, 0.9], color="0.6", lw=0.7, ls="--")
    ax[1].set_xlabel("phikon_raw (per donor)")
    ax[1].set_ylabel("phikon_h — haematoxylin only (per donor)")
    ax[1].set_title("b  what survives when colour is removed")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/59b_haematoxylin_probe.pdf")
    fig.savefig(f"{OUT_P}/59b_haematoxylin_probe.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
