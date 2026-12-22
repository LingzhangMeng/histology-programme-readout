#!/usr/bin/env python3
"""
71a_occlusion_interpretation.py — what does the Phikon readout actually look at?

Occlusion sensitivity for the programme readout: a tile is divided into a 6x6 grid; each cell is
replaced by the tile's mean colour, the occluded tile is re-embedded with Phikon and the ridge
prediction is compared with the un-occluded tile. Averaging |Δpred| over ~120 tiles per cohort
gives a 6x6 importance map per cohort.

Questions answered:
  * is the readout focused on the tile centre, on nuclei-dense regions, or spread over the tissue?
  * are the importance maps the same across the three cohorts?
  * how do they compare to the nuclei-density map of the same tiles?

Outputs (prefix 71a_):
  Tables/71a_occlusion_map.csv           6x6 importance map per cohort (+ nuclei density map)
  Tables/71a_occlusion_summary.csv       centre vs border, corr with nuclei density, cross-cohort similarity
  Plots/71a_occlusion.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch ROCm, transformers). Seeds = 0.
Parallelism: not needed - GPU-batched occlusion forwards (BATCH = 16, with a miopen retry).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from skimage.color import rgb2hed

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModel

from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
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
GRID = 6
N_TILES = 120
BATCH = 16
MODEL_ID = "owkin/phikon"

COH = {
    "KPMP": dict(fdir=f"{OBJ}/GSE183456/feats", tdir=f"{OBJ}/GSE183456/tiles",
                 idx=f"{OUT_T}/56b_kpmp_tile_index.csv"),
    "GSE250138": dict(fdir=f"{OBJ}/GSE250138/feats", tdir=f"{OBJ}/GSE250138/tiles",
                      idx=f"{OUT_T}/57b_gse250138_tile_index.csv"),
    "GSE304669": dict(fdir=f"{OBJ}/GSE304669/feats", tdir=f"{OBJ}/GSE304669/tiles",
                      idx=f"{OUT_T}/61b_gse304669_tile_index.csv"),
}


def sample_tiles(cohort, seed=SEED):
    """Return (tiles uint8 (n,224,224,3), y, sample_labels) for a random subset."""
    rng = np.random.default_rng(seed)
    cfg = COH[cohort]
    idx = pd.read_csv(cfg["idx"])
    own = []
    for tf in idx.tile_file.unique():
        d = np.load(os.path.join(cfg["tdir"], tf), mmap_mode="r")
        k = int(round(N_TILES / idx.tile_file.nunique()))
        rows = np.sort(rng.choice(len(d), size=min(k, len(d)), replace=False))
        own.append((tf, rows, np.array(d[rows])))
    out = [x[2] for x in own]
    return np.concatenate(out)


def _forward(model, x, tries=4):
    """Forward with retry: the iGPU occasionally raises miopenStatusUnknownError mid-run."""
    for t in range(tries):
        try:
            with torch.no_grad():
                return model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu().numpy()
        except RuntimeError as e:
            if "miopen" not in str(e).lower() or t == tries - 1:
                raise
            print(f"[retry] miopen error, clearing cache ({t + 1}/{tries})", flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception as exc:          # loud, never silent
                print(f"[warn] empty_cache failed: {exc}", flush=True)
            time.sleep(2)


def phikon_embed(tiles, model, mean, std, dev):
    out = []
    for s in range(0, len(tiles), BATCH):
        b = np.ascontiguousarray(tiles[s:s + BATCH])
        x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        out.append(_forward(model, x))
    return np.concatenate(out)


def occlusion_maps(cohort, model, mean, std, dev):
    cfg = COH[cohort]
    idx = pd.read_csv(cfg["idx"])
    E = np.load(os.path.join(cfg["fdir"], "phikon_raw.npy")).astype(np.float32)
    y = idx.score_full_resid.to_numpy(float)
    sc = StandardScaler().fit(E)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(E), y)

    tiles = sample_tiles(cohort)
    n = len(tiles)
    pred0 = m.predict(sc.transform(phikon_embed(tiles, model, mean, std, dev)))

    # occlusion: one cell at a time, replaced by the tile's mean colour
    side = 224 // GRID
    imp = np.zeros((n, GRID, GRID), np.float32)
    nuc = np.zeros((n, GRID, GRID), np.float32)
    for i, t in enumerate(tiles):
        tf = t.astype(np.float32)
        mean_col = tf.reshape(-1, 3).mean(0)
        variants = np.repeat(t[None], GRID * GRID, 0)
        for g in range(GRID * GRID):
            r, c = divmod(g, GRID)
            variants[g, r * side:(r + 1) * side, c * side:(c + 1) * side] = mean_col
        pv = m.predict(sc.transform(phikon_embed(variants, model, mean, std, dev)))
        imp[i] = np.abs(pv - pred0[i]).reshape(GRID, GRID)
        # nuclei density per cell from the H channel
        h = rgb2hed(t.astype(np.float32) / 255.0)[..., 0]
        mask = h > np.quantile(h, 0.75)                    # top-quartile H = nuclei-rich
        for g in range(GRID * GRID):
            r, c = divmod(g, GRID)
            nuc[i, r, c] = mask[r * side:(r + 1) * side, c * side:(c + 1) * side].mean()
        if (i + 1) % 20 == 0:
            print(f"[occ] {cohort} {i + 1}/{n}", flush=True)
    return imp.mean(0), nuc.mean(0), imp


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    maps, nucs, rows = {}, {}, []
    for cohort in ["KPMP", "GSE250138", "GSE304669"]:
        imp, nuc, _ = occlusion_maps(cohort, model, mean, std, dev)
        maps[cohort] = imp
        nucs[cohort] = nuc
        c = slice(GRID // 2 - 1, GRID // 2 + 1)
        centre = float(imp[c, c].mean())
        border = float(np.concatenate([imp[0], imp[-1], imp[:, 0], imp[:, -1]]).mean())
        r_nuc = spearmanr(imp.ravel(), nuc.ravel()).statistic
        rows.append(dict(cohort=cohort, centre=round(centre, 4), border=round(border, 4),
                         centre_over_border=round(centre / (border + 1e-9), 3),
                         spearman_with_nuclei=round(float(r_nuc), 3), map_similarity=np.nan))
        print(f"[71a] {cohort:10s} centre {centre:.4f} border {border:.4f} "
              f"ratio {centre / border:.2f} | rho with nuclei {r_nuc:+.2f}", flush=True)

    # cross-cohort similarity of the importance maps
    keys = list(maps)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = maps[keys[i]].ravel(), maps[keys[j]].ravel()
            r = spearmanr(a, b).statistic
            rows_by = dict(cohort=f"{keys[i]}|{keys[j]}", centre=np.nan, border=np.nan,
                           centre_over_border=np.nan, spearman_with_nuclei=np.nan,
                           map_similarity=round(float(r), 3))
            rows.append(rows_by)
            print(f"[sim] {keys[i]} vs {keys[j]}: map Spearman {r:+.2f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/71a_occlusion_summary.csv", index=False)

    mrows = []
    for c in maps:
        for r in range(GRID):
            for cc in range(GRID):
                mrows.append(dict(cohort=c, r=r, c=cc,
                                  importance=round(float(maps[c][r, cc]), 5),
                                  nuclei=round(float(nucs[c][r, cc]), 4)))
    pd.DataFrame(mrows).to_csv(f"{OUT_T}/71a_occlusion_map.csv", index=False)

    # ---- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for a, cohort in zip(ax, keys):
        im = a.imshow(maps[cohort], cmap="magma")
        a.set_title(f"{cohort} — mean |Δpred| (occlusion)")
        a.set_xticks(range(GRID)); a.set_yticks(range(GRID))
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/71a_occlusion.pdf")
    fig.savefig(f"{OUT_P}/71a_occlusion.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
