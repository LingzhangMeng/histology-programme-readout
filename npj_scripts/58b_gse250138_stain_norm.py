#!/usr/bin/env python3
"""
58b_gse250138_stain_norm.py — cross-cohort STAIN normalisation (Reinhard) for the external cohort.

GSE250138 is FFPE (different stain/chemistry than KPMP) — the colour-based model transfers at ~0
(57c). This script Reinhard-normalises the GSE250138 tiles to the KPMP Lab reference (the same
reference used for the KPMP reinhard embeddings in 56d/56e), re-embeds with Phikon, and re-runs
the zero-shot transfer:

  reference Lab : recomputed exactly as in 56e (40 random tiles per KPMP slide; SEED=0)
  transform     : lab_sn = (lab - mu_slide)/sd_slide * ref_sd + ref_mu  (Reinhard)
  models        : KPMP phikon_reinhard  (trained on the 56e normalised KPMP tiles)
                  KPMP phikon_raw       (trained on raw KPMP)
  target        : GSE250138 phikon_reinhard (new) vs phikon_raw (57c: 0.200 per-sample)

Outputs (prefix 58b_):
  Tables/58b_gse250138_stainnorm_summary.csv
  Plots/58b_gse250138_stainnorm.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch+skimage). Seeds = 0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from transformers import AutoModel
from skimage.color import rgb2lab, lab2rgb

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
K_TILE = f"{OBJ}/GSE183456/tiles"
K_FEAT = f"{OBJ}/GSE183456/feats"
G_TILE = f"{OBJ}/GSE250138/tiles"
G_FEAT = f"{OBJ}/GSE250138/feats"
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
K_SCORES = f"{OUT_T}/56a_kpmp_spot_scores.csv"
G_INDEX = f"{OUT_T}/57b_gse250138_tile_index.csv"

ALPHAS = np.logspace(-1, 4, 11)
BATCH = 64
CHUNK = 256
MODEL_ID = "owkin/phikon"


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


def kpmp_reference():
    """Exactly the 56e reference: 40 random tiles per KPMP slide, SEED=0."""
    idx = pd.read_csv(K_INDEX)
    rng = np.random.default_rng(SEED)
    mus, sds = [], []
    for gsm, g in idx.groupby("gsm"):
        arr = np.load(os.path.join(K_TILE, f"tiles224_{gsm}.npy"), mmap_mode="r")
        sub = arr[np.sort(rng.choice(len(g), size=min(40, len(g)), replace=False))]
        mu, sd = slide_lab_stats(sub)
        mus.append(mu)
        sds.append(sd)
    return np.mean(mus, 0), np.mean(sds, 0)


def phikon_embed_tiles(tiles_iter, n_total, cache):
    if os.path.exists(cache):
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.empty((n_total, 768), np.float32)
    t0 = time.time()
    for acc, arr, idx_rows in tiles_iter:
        for s in range(0, len(idx_rows), BATCH):
            b = arr[s:s + BATCH]
            x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad():
                f = model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
            out[idx_rows[s:s + BATCH]] = f
        print(f"[phikon-reinhard] {acc} {time.time() - t0:.0f}s", flush=True)
    np.save(cache, out)
    return out


def main():
    t0 = time.time()
    ref_mu, ref_sd = kpmp_reference()
    print("[ref] KPMP Lab mean", ref_mu.round(2), "sd", ref_sd.round(2), flush=True)

    g = pd.read_csv(G_INDEX)
    g["donor"] = g["sample"].str.split("_").str[0]
    yg = g.score_full_resid.to_numpy(float)
    sg = g.accession.to_numpy()
    dg = g.donor.to_numpy()

    cache = os.path.join(G_FEAT, "phikon_reinhard.npy")

    def gen():
        for acc, gg in g.groupby("accession"):
            arr = np.load(os.path.join(G_TILE, f"tiles224_{acc}.npy")).astype(np.float32)
            mu_s, sd_s = slide_lab_stats(arr)
            out = np.empty_like(arr)
            for i in range(0, len(arr), CHUNK):
                lab = rgb2lab(arr[i:i + CHUNK] / 255.0)
                rgb = np.clip(lab2rgb((lab - mu_s) / sd_s * ref_sd + ref_mu), 0, 1)
                out[i:i + CHUNK] = (rgb * 255).round().astype(np.float32)
            yield acc, out.astype(np.uint8), gg.index.to_numpy()

    Eg_re = phikon_embed_tiles(gen(), len(g), cache).astype(np.float32)
    print(f"[feat] GSE250138 reinhard embeddings {Eg_re.shape} ({time.time() - t0:.0f}s)", flush=True)

    k = pd.read_csv(K_INDEX)
    ks = pd.read_csv(K_SCORES)[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    yk = k.score_full_resid.to_numpy(float)

    Ek_raw = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    Ek_re = np.load(os.path.join(K_FEAT, "phikon_reinhard.npy")).astype(np.float32)
    Eg_raw = np.load(os.path.join(G_FEAT, "phikon_raw.npy")).astype(np.float32)

    def met(pred):
        per_s = [spearmanr(yg[sg == s], pred[sg == s]).statistic for s in np.unique(sg)]
        per_d = [spearmanr(yg[dg == d], pred[dg == d]).statistic for d in np.unique(dg)]
        aucs = []
        for s in np.unique(sg):
            m = sg == s
            thr = np.quantile(yg[m], 0.75)
            if (yg[m] > thr).sum() > 3:
                aucs.append(roc_auc_score(yg[m] > thr, pred[m]))
        return dict(per_sample_rho=round(float(np.median(per_s)), 4),
                    per_donor_rho=round(float(np.median(per_d)), 4),
                    auc_topq=round(float(np.median(aucs)), 4),
                    pooled=round(float(spearmanr(yg, pred).statistic), 4))

    rows = []
    for name, Xtr, Xte in [
        ("KPMP_raw -> GSE_raw (baseline)", Ek_raw, Eg_raw),
        ("KPMP_reinhard -> GSE_reinhard", Ek_re, Eg_re),
        ("KPMP_reinhard -> GSE_raw", Ek_re, Eg_raw),
        ("KPMP_raw -> GSE_reinhard", Ek_raw, Eg_re),
    ]:
        sc = StandardScaler().fit(Xtr)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), yk)
        pred = m.predict(sc.transform(Xte))
        d = met(pred)
        d["setting"] = name
        rows.append(d)
        print(f"[{name:32s}] sample {d['per_sample_rho']:+.3f} donor {d['per_donor_rho']:+.3f} AUC {d['auc_topq']:.3f}", flush=True)

    out = pd.DataFrame(rows)[["setting", "per_sample_rho", "per_donor_rho", "auc_topq", "pooled"]]
    out.to_csv(f"{OUT_T}/58b_gse250138_stainnorm_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(len(out)), out.per_sample_rho, color="#4c72b0")
    ax.set_xticks(range(len(out)))
    ax.set_xticklabels(out.setting, rotation=20, ha="right", fontsize=7)
    ax.axhline(0.200, color="r", ls="--", lw=0.8)
    ax.set_ylabel("median per-sample Spearman")
    ax.set_title("cross-cohort stain normalisation (zero-shot transfer)")
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/58b_gse250138_stainnorm.pdf")
    fig.savefig(f"{OUT_P}/58b_gse250138_stainnorm.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + out.to_string(index=False), flush=True)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
