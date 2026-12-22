#!/usr/bin/env python3
"""
66a_stain_augmentation.py — A2: does STAIN AUGMENTATION at training time make the readout transfer?

We tested stain *removal* (62b: colour-blind input — fails) and stain *normalisation* (58b: Reinhard
— fails). The standard stain-robustness recipe in the literature is neither: it is **train-time
stain augmentation** (RandStainNA/StainSAN-style random stain appearance; kidney proof-of-concept
PMID 36309103). This script builds HED-space stain-augmented KPMP training tiles, embeds them with
Phikon and re-runs the zero-shot protocol.

Augmentation (per tile, per HED channel H and E):
    c' = (c - mu_tile) / sd_tile * sd_profile + mu_profile
where the profile (mu_profile, sd_profile) is drawn at random from the POOLED slide-level HED
profiles of all three human cohorts (KPMP + GSE250138 + GSE304669), excluding the tile's own slide.
That is augmentation toward the cohort-level stain variability the model must survive — unsupervised
(no labels from the targets are used).

Phase 1  build the augmented tiles        -> GSE183456/tiles_aug/tiles224aug_<GSM>.npy
Phase 2  Phikon embed                      -> GSE183456/feats/phikon_aug.npy
Phase 3  evaluate                          -> within-KPMP LODO (signal preserved?) and zero-shot
                                              KPMP(aug) -> GSE250138 / GSE304669

Control (in-run): the raw-KPMP zero-shot must reproduce 61c (0.1998 / -0.0016) — recomputed here
from the cached raw features.

Outputs (prefix 66a_):
  Tables/66a_stain_augmentation_summary.csv
  Plots/66a_stain_augmentation.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (skimage 0.26, torch ROCm, transformers). Seeds = 0.
Parallelism: slides under joblib (N_JOBS = 12); GPU-batched embedding (BATCH = 64).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.color import rgb2hed, hed2rgb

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
N_JOBS = min(12, os.cpu_count() or 1)
BATCH = 64
MODEL_ID = "owkin/phikon"
CHUNK = 256
SUB_PER_SLIDE = 40

KPMP_TILES = f"{OBJ}/GSE183456/tiles"
AUG_DIR = f"{OBJ}/GSE183456/tiles_aug"
OTHER_TILES = {  # transfer cohorts' tiles, used ONLY to define the stain-profile pool
    "GSE250138": f"{OBJ}/GSE250138/tiles",
    "GSE304669": f"{OBJ}/GSE304669/tiles",
}


def hed_stats(tiles):
    """(n,224,224,3) uint8 -> per-channel HED mean/sd over the image."""
    a = tiles.astype(np.float32) / 255.0
    h = rgb2hed(a)                       # (n,224,224,3) optical densities
    return h.reshape(-1, 3).mean(0), h.reshape(-1, 3).std(0)


def slide_profile(files, seed):
    rng = np.random.default_rng(seed)
    mus, sds = [], []
    for f in files:
        arr = np.load(f, mmap_mode="r")
        sel = np.sort(rng.choice(len(arr), size=min(SUB_PER_SLIDE, len(arr)), replace=False))
        mu, sd = hed_stats(np.array(arr[sel]))
        mus.append(mu)
        sds.append(sd)
    return np.array(mus), np.array(sds)


def augment_slide(gsm, mu_pool, sd_pool, seed):
    """One KPMP slide: per-tile HED affine toward a randomly chosen donor-slide profile."""
    rng = np.random.default_rng(seed)
    arr = np.load(os.path.join(KPMP_TILES, f"tiles224_{gsm}.npy"), mmap_mode="r")
    n, T = arr.shape[0], arr.shape[1]
    out = np.empty((n, T, T, 3), np.uint8)
    for i in range(0, n, CHUNK):
        tiles = np.array(arr[i:i + CHUNK])
        a = tiles.astype(np.float32) / 255.0
        h = rgb2hed(a).astype(np.float32)                    # (m,224,224,3)
        flat = h.reshape(len(h), -1, 3)
        mu_t = flat.mean(1)                                   # (m,3)
        sd_t = flat.std(1) + 1e-6
        idx = rng.integers(0, len(mu_pool), size=len(h))
        mu_p, sd_p = mu_pool[idx], sd_pool[idx]
        h2 = h.copy()
        for c in (0, 1):                                      # H and E channels only; D untouched
            h2[..., c] = (h[..., c] - mu_t[:, c, None, None]) / sd_t[:, c, None, None] \
                          * sd_p[:, c, None, None] + mu_p[:, c, None, None]
        rgb = np.clip(hed2rgb(np.clip(h2, 0, None)), 0, 1)
        out[i:i + CHUNK] = np.rint(rgb * 255).astype(np.uint8)
    np.save(os.path.join(AUG_DIR, f"tiles224aug_{gsm}.npy"), out)
    print(f"[aug] {gsm} n={n}", flush=True)
    return n


def phikon_embed(idx, tiles_dir, prefix, cache):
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
            x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[g.index[s:s + BATCH]] = f
        print(f"[phikon:{prefix}] {fn} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def metrics(y, pred, sample):
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
             if len(np.unique(y[sample == s])) > 1]
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4))


def _lodo_fold(X, y, donor, d):
    tr, te = donor != d, donor == d
    s = StandardScaler().fit(X[tr])
    m = RidgeCV(alphas=ALPHAS).fit(s.transform(X[tr]), y[tr])
    return te, m.predict(s.transform(X[te]))


def main():
    t0 = time.time()
    os.makedirs(AUG_DIR, exist_ok=True)
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    k["donor"] = k["title"].astype(str).str.split("/").str[0].str.strip()
    y = k.score_full_resid.to_numpy(float)

    # ---- stain-profile pool: every human slide of every cohort
    files = ([os.path.join(KPMP_TILES, f) for f in sorted(k.tile_file.unique())]
             + [os.path.join(d, f) for d in OTHER_TILES.values()
                for f in sorted(os.listdir(d))])
    mu_pool, sd_pool = slide_profile(files, SEED)
    pd.DataFrame(np.hstack([mu_pool, sd_pool]),
                 columns=["muH", "muE", "muD", "sdH", "sdE", "sdD"]).to_csv(
        f"{OUT_T}/66a_stain_profiles.csv", index=False)
    print(f"[profiles] {len(mu_pool)} slides; muH range {mu_pool[:, 0].min():.3f}-{mu_pool[:, 0].max():.3f}",
          flush=True)

    # ---- phase 1: augment every KPMP slide
    gsms = sorted(k.gsm.unique())
    n = Parallel(n_jobs=N_JOBS)(delayed(augment_slide)(g, mu_pool, sd_pool, SEED + i)
                                for i, g in enumerate(gsms))
    print(f"[aug] {sum(n)} tiles in {time.time() - t0:.0f}s", flush=True)

    # ---- phase 2: embed
    idx = k.reset_index(drop=True)
    Eaug = phikon_embed(idx, AUG_DIR, "tiles224aug_", f"{OBJ}/GSE183456/feats/phikon_aug.npy")
    Eraw = np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32)

    # ---- phase 3: evaluate
    rows = []

    # control: raw zero-shot reproduces 61c
    for b, exp, fdir, npy, idxfile in [
        ("GSE250138", 0.1998, f"{OBJ}/GSE250138/feats", "phikon_raw.npy",
         f"{OUT_T}/57b_gse250138_tile_index.csv"),
        ("GSE304669", -0.0016, f"{OBJ}/GSE304669/feats", "phikon_raw.npy",
         f"{OUT_T}/61b_gse304669_tile_index.csv"),
    ]:
        d = pd.read_csv(idxfile)
        Eb = np.load(f"{fdir}/{npy}").astype(np.float32)
        yb = d.score_full_resid.to_numpy(float)
        samb = (d["accession"] if "accession" in d else d["sample"]).astype(str).to_numpy()
        sc = StandardScaler().fit(Eraw)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Eraw), y)
        pred = m.predict(sc.transform(Eb))
        met = metrics(yb, pred, samb)
        rows.append(dict(setting=f"control_raw_to_{b}", **met))
        print(f"[ctrl] raw KPMP -> {b}: {met['spearman_per_sample_median']:+.4f} (61c {exp:+.4f})",
              flush=True)
        if abs(met["spearman_per_sample_median"] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    # within-KPMP LODO on the augmented tiles (is the signal preserved?)
    folds = Parallel(n_jobs=N_JOBS)(delayed(_lodo_fold)(Eaug, y, k.donor.to_numpy(str), dd)
                                    for dd in np.unique(k.donor.to_numpy(str)))
    p = np.empty(len(y))
    for te, pr in folds:
        p[te] = pr
    met = metrics(y, p, k.gsm.astype(str).to_numpy())
    rows.append(dict(setting="within_KPMP_LODO_augmented", **met))
    print(f"[LODO] augmented KPMP per-sample {met['spearman_per_sample_median']:+.3f} "
          f"(raw Phikon 0.4987)", flush=True)

    # zero-shot from augmented KPMP
    for tag, Xtr in [("aug_only", Eaug), ("raw_plus_aug", np.concatenate([Eraw, Eaug]))]:
        ytr = y if tag == "aug_only" else np.concatenate([y, y])
        sc = StandardScaler().fit(Xtr)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), ytr)
        for b, idxfile, fdir in [
            ("GSE250138", f"{OUT_T}/57b_gse250138_tile_index.csv", f"{OBJ}/GSE250138/feats"),
            ("GSE304669", f"{OUT_T}/61b_gse304669_tile_index.csv", f"{OBJ}/GSE304669/feats"),
        ]:
            d = pd.read_csv(idxfile)
            Eb = np.load(f"{fdir}/phikon_raw.npy").astype(np.float32)
            yb = d.score_full_resid.to_numpy(float)
            samb = (d["accession"] if "accession" in d else d["sample"]).astype(str).to_numpy()
            met = metrics(yb, m.predict(sc.transform(Eb)), samb)
            rows.append(dict(setting=f"{tag}_to_{b}", **met))
            print(f"[xfer] {tag:12s} -> {b}: per-sample {met['spearman_per_sample_median']:+.3f}",
                  flush=True)

    df = pd.DataFrame(rows)[["setting", "spearman_pooled", "spearman_per_sample_median",
                             "auc_topquartile_median", "between_sample"]]
    df.to_csv(f"{OUT_T}/66a_stain_augmentation_summary.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    keys = ["control_raw_to_GSE250138", "aug_only_to_GSE250138", "raw_plus_aug_to_GSE250138",
            "control_raw_to_GSE304669", "aug_only_to_GSE304669", "raw_plus_aug_to_GSE304669"]
    vals = [float(df.set_index("setting").loc[k_, "spearman_per_sample_median"]) for k_ in keys]
    cols = [CP["jama"][1]] * 3 + [CP["jama"][2]] * 3
    ax.bar(range(len(keys)), vals, color=cols)
    ax.axhline(0.35, color="0.55", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["raw\n→GSE250138", "aug\n→GSE250138", "raw+aug\n→GSE250138",
                        "raw\n→GSE304669", "aug\n→GSE304669", "raw+aug\n→GSE304669"], fontsize=7)
    ax.set_ylabel("zero-shot per-sample Spearman")
    ax.set_title("stain augmentation (66a)")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/66a_stain_augmentation.pdf")
    fig.savefig(f"{OUT_P}/66a_stain_augmentation.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
