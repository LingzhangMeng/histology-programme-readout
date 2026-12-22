#!/usr/bin/env python3
"""
56e_stain_normalised_model.py — Phase 1 close-out: is there a LEARNED morphological signal
on stain-normalised tiles, and does the "stain" component still carry disease biology?

Three checks agreed after 56d (colour diagnosis: raw colour 0.387 -> Reinhard 0.301):

  1. ResNet-18 embeddings computed on the REINHARD-NORMALISED tiles (the missing cell of 56c):
     does a learned encoder beat the normalised colour baseline (0.301)?
     -> gate: median per-donor Spearman clearly > colour_reinhard AND paired Wilcoxon p < 0.05
  2. GLCM texture features on the normalised tiles (a second morphology featurisation).
  3. Disease decomposition: per-slide means by disease group (DKD / AKI / Reference) for the
     observed score and for each model's predictions -> does the disease ordering survive
     after stain normalisation?

Same protocol as 56c/56d: RidgeCV, leave-one-DONOR-out (22 donors), features z-scored in fold.

Outputs (prefix 56e_):
  Tables/56e_stainnorm_summary.csv
  Tables/56e_stainnorm_perfold.csv
  Tables/56e_disease_decomposition.csv
  Plots/56e_stainnorm.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch + skimage). Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from torchvision import models
from skimage.color import rgb2lab, lab2rgb
from skimage.feature import graycomatrix, graycoprops
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, kruskal, mannwhitneyu

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
TILE_DIR = f"{OBJ}/GSE183456/tiles"
NORM_DIR = f"{OBJ}/GSE183456/tiles_reinhard"
FEAT_DIR = f"{OBJ}/GSE183456/feats"
INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"

ALPHAS = np.logspace(-1, 4, 11)
CHUNK = 256
BATCH = 128


# ---------------------------------------------------------------- helpers
def slide_lab_stats(arr):
    n = arr.shape[0]
    s = np.zeros(3)
    ss = np.zeros(3)
    cnt = 0
    for i in range(0, n, CHUNK):
        a = arr[i:i + CHUNK].astype(np.float32) / 255.0
        lab = rgb2lab(a).reshape(-1, 3)
        s += lab.sum(0)
        ss += (lab ** 2).sum(0)
        cnt += lab.shape[0]
    mu = s / cnt
    sd = np.sqrt(np.maximum(ss / cnt - mu ** 2, 1e-8))
    return mu, sd


def colour_desc(a):
    """a: float32 (n,224,224,3) 0..255 -> 27-d colour/texture descriptor (same as 56c)."""
    rgb_mean = a.mean(axis=(1, 2))
    rgb_std = a.std(axis=(1, 2))
    gray = a.mean(axis=3)
    q = np.percentile(gray, [10, 50, 90], axis=(1, 2)).T
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    hist = np.stack([np.histogram(gv, bins=16, range=(0, 255))[0] for gv in gray], 0).astype(np.float32)
    hist = hist / hist.sum(1, keepdims=True)
    return np.concatenate([rgb_mean, rgb_std, q, gx[:, None], gy[:, None], hist], 1).astype(np.float32)


def glcm_desc(a):
    """GLCM texture on the grey image (16 levels, 3 distances x 4 angles -> 5 props x 12)."""
    props = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
    q = (a.mean(axis=3) / 256.0 * 16).astype(np.uint8)
    q = np.clip(q, 0, 15)
    out = np.zeros((q.shape[0], len(props) * 12), np.float32)
    for i in range(q.shape[0]):
        g = graycomatrix(q[i], distances=[1, 3, 6], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=16, symmetric=True, normed=True)
        out[i] = np.concatenate([graycoprops(g, p).ravel() for p in props])
    return out


# ---------------------------------------------------------------- step A: normalise + featurise (CPU)
def process_slide(gsm, rows, ref_mu, ref_sd):
    arr = np.load(os.path.join(TILE_DIR, f"tiles224_{gsm}.npy"), mmap_mode="r")[rows]
    n = arr.shape[0]
    mu_s, sd_s = slide_lab_stats(arr)

    norm = np.empty((n, 224, 224, 3), np.uint8)
    col = np.zeros((n, 27), np.float32)
    tex = []
    for i in range(0, n, CHUNK):
        a01 = arr[i:i + CHUNK].astype(np.float32) / 255.0
        lab = rgb2lab(a01)
        rgb_sn = np.clip(lab2rgb((lab - mu_s) / sd_s * ref_sd + ref_mu), 0, 1)
        u8 = (rgb_sn * 255).round().astype(np.uint8)
        norm[i:i + CHUNK] = u8
        col[i:i + CHUNK] = colour_desc(u8.astype(np.float32))
        tex.append(glcm_desc(u8.astype(np.float32)))
    np.save(os.path.join(NORM_DIR, f"tiles224r_{gsm}.npy"), norm)
    tex = np.concatenate(tex, 0)
    return gsm, col, tex


# ---------------------------------------------------------------- step B: ResNet on normalised tiles (GPU)
def resnet_on_norm(idx):
    cache = f"{FEAT_DIR}/resnet18_avgpool_reinhard.npy"
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((len(idx), 512), np.float32)
    t0 = time.time()
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(NORM_DIR, f"tiles224r_{gsm}.npy"))   # (n,224,224,3) uint8
        rows = g.tile_row.to_numpy()
        for s in range(0, len(rows), BATCH):
            b = arr[rows[s:s + BATCH]]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(x).float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[resnet-norm] {gsm} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


# ---------------------------------------------------------------- evaluation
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


def main():
    t0 = time.time()
    os.makedirs(NORM_DIR, exist_ok=True)
    os.makedirs(FEAT_DIR, exist_ok=True)

    idx = pd.read_csv(INDEX)
    sc = pd.read_csv(SCORES)[["gsm", "barcode", "title"]]
    idx = idx.merge(sc, on=["gsm", "barcode"], how="left")
    idx["donor"] = idx["title"].astype(str).str.split("/").str[0].str.strip()
    y = idx["score_full_resid"].to_numpy(float)
    groups = idx["donor"].to_numpy()
    slides = idx["gsm"].to_numpy()
    print(f"[in] {len(idx)} spots, {idx.gsm.nunique()} slides, {idx.donor.nunique()} donors", flush=True)

    # global Lab reference from 56d convention (40 tiles per slide)
    rng = np.random.default_rng(SEED)
    mus, sds = [], []
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(TILE_DIR, f"tiles224_{gsm}.npy"), mmap_mode="r")
        sub = arr[np.sort(rng.choice(len(g), size=min(40, len(g)), replace=False))]
        mu, sd = slide_lab_stats(sub)
        mus.append(mu)
        sds.append(sd)
    ref_mu, ref_sd = np.mean(mus, 0), np.mean(sds, 0)
    print("[ref] Lab", ref_mu.round(2), ref_sd.round(2), flush=True)

    # ---- step A: normalise + colour + GLCM (parallel over slides)
    from joblib import Parallel, delayed
    outs = Parallel(n_jobs=12)(delayed(process_slide)(gsm, g.tile_row.to_numpy(), ref_mu, ref_sd)
                               for gsm, g in idx.groupby("gsm"))
    col = np.zeros((len(idx), 27), np.float32)
    tex = None
    for (gsm, g), (_, c, t) in zip(idx.groupby("gsm"), outs):
        sel = g.index.to_numpy()
        col[sel] = c
        if tex is None:
            tex = np.zeros((len(idx), t.shape[1]), np.float32)
        tex[sel] = t
    print(f"[feat] colour {col.shape} + glcm {tex.shape}  {time.time() - t0:.0f}s", flush=True)

    # ---- step B: ResNet on the normalised tiles
    res = resnet_on_norm(idx)
    print(f"[feat] resnet-norm {res.shape}  {time.time() - t0:.0f}s", flush=True)

    F = {"resnet18_reinhard": res, "colour_reinhard": col, "glcm_reinhard": tex,
         "colour+glcm_reinhard": np.concatenate([col, tex], 1)}

    rows, per = [], []
    preds = {}
    for tag, X in F.items():
        p = oof_ridge(X, y, groups)
        preds[tag] = p
        s, vals = summarise(tag, y, p, groups, slides)
        s["n_features"] = X.shape[1]
        rows.append(s)
        for g in np.unique(groups):
            m = groups == g
            per.append(dict(feature=tag, donor=g,
                            spearman=round(float(spearmanr(y[m], p[m]).statistic), 4)))
        print(f"[{tag:22s}] pooled={s['spearman_pooled']:+.3f} perchdon={s['spearman_per_donor_median']:+.3f} "
              f"between={s['spearman_between_slide']:+.3f} AUC={s['auc_topquartile_median']:.3f}", flush=True)

    summary = pd.DataFrame(rows)
    perfold = pd.DataFrame(per)
    summary.to_csv(f"{OUT_T}/56e_stainnorm_summary.csv", index=False)
    perfold.to_csv(f"{OUT_T}/56e_stainnorm_perfold.csv", index=False)

    # ---- paired comparison resnet vs colour on the normalised tiles
    from scipy.stats import wilcoxon
    piv = perfold.pivot(index="donor", columns="feature", values="spearman")
    d = (piv["resnet18_reinhard"] - piv["colour_reinhard"]).to_numpy()
    w = wilcoxon(d)
    print(f"\n[paired] resnet_reinhard - colour_reinhard: median {np.median(d):+.3f} "
          f"better in {int((d > 0).sum())}/{len(d)} donors, Wilcoxon p={w.pvalue:.3g}", flush=True)

    # ---- disease decomposition
    obs = pd.Series(y).groupby(slides).mean()
    dis = pd.Series(idx.disease.to_numpy()).groupby(slides).first()
    dec_rows = [dict(model="observed", slide_mean_vs_disease_kw_p=np.nan)]
    # observed: kruskal over 3 disease groups
    grp = obs.groupby(dis).apply(lambda s: s.values)
    kw = kruskal(*grp)
    dec = pd.DataFrame({"slide": obs.index, "observed": obs.values})
    dec["disease"] = dis.values
    for tag, p in preds.items():
        dec[tag] = pd.Series(p).groupby(slides).mean().values
    dec.to_csv(f"{OUT_T}/56e_disease_decomposition.csv", index=False)

    print("\n[disease] slide means by disease (observed):")
    print(dec.groupby("disease")["observed"].agg(["mean", "count"]).round(4).to_string())
    print(f"  Kruskal-Wallis across diseases: p={kw.pvalue:.3g}")
    for tag in preds:
        g = dec.groupby("disease")[tag].mean()
        kw2 = kruskal(*[dec.loc[dec.disease == dd, tag].values for dd in dec.disease.unique()]).pvalue
        print(f"  {tag:22s} by disease: " + ", ".join(f"{dd[:4]}={v:+.4f}" for dd, v in g.items())
              + f"  | KW p={kw2:.3g}")

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    names = list(summary.feature)
    ax[0].boxplot([perfold.query("feature == @n").spearman.to_numpy() for n in names],
                  tick_labels=names)
    ax[0].tick_params(axis="x", rotation=35, labelsize=7)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].axhline(0.301, color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("per-donor Spearman (out-of-donor)")
    ax[0].set_title("a  stain-normalised features")
    ax[1].bar(np.arange(len(dec)), dec["observed"], label="observed", color="#999999")
    ax[1].bar(np.arange(len(dec)), dec["resnet18_reinhard"], width=0.4, label="resnet18_reinhard",
              color="#4c72b0")
    ax[1].set_xticks(np.arange(len(dec)))
    ax[1].set_xticklabels(dec.disease.str[:4], rotation=90, fontsize=5)
    ax[1].legend(fontsize=6)
    ax[1].set_ylabel("slide-mean programme score")
    ax[1].set_title("b  slide means: observed vs predicted (normalised)")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/56e_stainnorm.pdf")
    fig.savefig(f"{OUT_P}/56e_stainnorm.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
