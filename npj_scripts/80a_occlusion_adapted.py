#!/usr/bin/env python3
"""
80a_occlusion_adapted.py — what does the ADAPTED model read? (occlusion on GSE307817)

71a asked what the within-cohort Phikon readout looks at (ridge inside a cohort). Here the same
occlusion probe is applied to the FIXED RECIPE on the external cohort GSE307817:

  * 6x6 occlusion grid, each cell replaced by the tile mean colour, re-embedded with Phikon;
  * |Δpred| averaged over 120 random tiles gives a 6x6 importance map;
  * three models are compared on the same tiles:
      - zero_shot_kpmp  : the KPMP ridge (unadapted)
      - dan_d256        : the fixed recipe (DAN d=256, λ=1.0, 5-seed ensemble, source = the
                          three known cohorts)
      - within_LODO     : the GSE307817 leave-one-block-out ridge (the cohort ceiling model)
  * summary: centre vs border importance, Spearman with nuclei density (H top-quartile),
    and pairwise map similarity (do the adapted model and the cohort model read the same cells?)

Outputs (prefix 80a_):
  Tables/80a_dan_occlusion_summary.csv
  Tables/80a_dan_occlusion_map.csv
  Plots/80a_dan_occlusion.{pdf,jpeg}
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
GRID = 6
N_TILES = 120
BATCH = 16
MODEL_ID = "owkin/phikon"
ALPHAS = np.logspace(-1, 4, 11)
D = 256
LAM = 1.0
SEEDS = [0, 1, 2, 3, 4]
NEW = "GSE307817"
SRC = ["KPMP", "GSE250138", "GSE304669"]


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


def mmd_rbf(xs, xt, sigmas=(1.0, 2.0, 4.0, 8.0)):
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    return k(xs, xs).mean() + k(xt, xt).mean() - 2 * k(xs, xt).mean()


def train_dan(Xs, ys, Xt, lam=LAM, d=D, epochs=30, bs=1024, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.nn.Sequential(
        torch.nn.Linear(Xs.shape[1], d), torch.nn.ReLU(), torch.nn.Dropout(0.1),
        torch.nn.Linear(d, d), torch.nn.ReLU(), torch.nn.Linear(d, 1)).to(dev)

    def enc(x):
        h = net[0](x); h = net[1](h); h = net[2](h); h = net[3](h); h = net[4](h)
        return net[5](h).squeeze(-1), h

    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xs_t = torch.tensor(Xs, device=dev); ys_t = torch.tensor(ys, device=dev)
    Xt_t = torch.tensor(Xt, device=dev)
    ns, nt = len(Xs), len(Xt)
    for ep in range(epochs):
        net.train()
        ps = torch.randperm(ns, device=dev)
        for i in range(0, ns, bs):
            ib = ps[i:i + bs]
            jb = torch.randint(0, nt, (min(bs, nt),), device=dev)
            py, fs = enc(Xs_t[ib])
            _, ft = enc(Xt_t[jb])
            loss = torch.nn.functional.mse_loss(py, ys_t[ib]) + lam * mmd_rbf(fs, ft)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def dan_predict(net, X, dev):
    with torch.no_grad():
        x = torch.tensor(X, device=dev)
        h = net[0](x); h = net[1](h); h = net[2](h); h = net[3](h); h = net[4](h)
        return net[5](h).squeeze(-1).cpu().numpy()


def load_known():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    out["KPMP"] = (np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                   k.score_full_resid.to_numpy(float))
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = (np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                        g.score_full_resid.to_numpy(float))
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = (np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                        t.score_full_resid.to_numpy(float))
    return out


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    # --- the new cohort tiles: random sample of spots across sections
    idx = pd.read_csv(f"{OUT_T}/77b_gse307817_tile_index.csv")
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(idx), size=min(N_TILES, len(idx)), replace=False)
    pick.sort()
    tiles = []
    for acc, g in idx.iloc[pick].groupby("accession"):
        arr = np.load(os.path.join(f"{OBJ}/GSE307817/tiles", f"tiles224_{acc}.npy"),
                      mmap_mode="r")
        tiles.append(np.asarray(arr[g.tile_row.to_numpy()]))
    tiles = np.concatenate(tiles)
    n = len(tiles)
    print(f"[in] {n} tiles from {idx.iloc[pick].accession.nunique()} GSE307817 sections", flush=True)

    # --- occlusion variants
    side = 224 // GRID
    variants = np.zeros((n, GRID * GRID, 224, 224, 3), np.uint8)
    nuc = np.zeros((n, GRID, GRID), np.float32)
    for i, t in enumerate(tiles):
        tf = t.astype(np.float32)
        mc = tf.reshape(-1, 3).mean(0)
        for g_ in range(GRID * GRID):
            r, c = divmod(g_, GRID)
            v = t.copy()
            v[r * side:(r + 1) * side, c * side:(c + 1) * side] = mc
            variants[i, g_] = v
        h = rgb2hed(tf / 255.0)[..., 0]
        mask = h > np.quantile(h, 0.75)
        for g_ in range(GRID * GRID):
            r, c = divmod(g_, GRID)
            nuc[i, r, c] = mask[r * side:(r + 1) * side, c * side:(c + 1) * side].mean()
    nuc_map = nuc.mean(0)

    # --- embeddings of the un-occluded and the occluded tiles
    E0 = phikon_embed(tiles, model, mean, std, dev)
    print(f"[phikon] originals {E0.shape} ({time.time() - t0:.0f}s)", flush=True)
    Ev = np.zeros((n, GRID * GRID, E0.shape[1]), np.float32)
    for g_ in range(GRID * GRID):
        Ev[:, g_, :] = phikon_embed(variants[:, g_], model, mean, std, dev)
        if (g_ + 1) % 6 == 0:
            print(f"[phikon] occlusion cell {g_ + 1}/{GRID * GRID} ({time.time() - t0:.0f}s)",
                  flush=True)

    # --- models
    co = load_known()
    Xs_all = np.concatenate([co[c][0] for c in SRC])
    ys_all = np.concatenate([co[c][1] for c in SRC])
    sc = StandardScaler().fit(Xs_all)
    Xs = sc.transform(Xs_all).astype(np.float32)
    yz = ((ys_all - ys_all.mean()) / ys_all.std()).astype(np.float32)
    Xt = sc.transform(np.load(f"{OBJ}/GSE307817/feats/phikon_raw.npy").astype(np.float32)) \
        .astype(np.float32)

    # zero-shot KPMP ridge
    sk = StandardScaler().fit(co["KPMP"][0])
    rk = RidgeCV(alphas=ALPHAS).fit(sk.transform(co["KPMP"][0]), co["KPMP"][1])

    def pred_ridge(rk, sk, E):
        return rk.predict(sk.transform(E))

    # within-cohort LODO ridge on GSE307817
    E_new = np.load(f"{OBJ}/GSE307817/feats/phikon_raw.npy").astype(np.float32)
    y_new = idx.score_full_resid.to_numpy(float)
    dn = idx.donor.astype(str).to_numpy()
    pred_lodo = np.empty(len(y_new))
    for b in np.unique(dn):
        tr, te = dn != b, dn == b
        sb = StandardScaler().fit(E_new[tr])
        mb = RidgeCV(alphas=ALPHAS).fit(sb.transform(E_new[tr]), y_new[tr])
        pred_lodo[te] = mb.predict(sb.transform(E_new[te]))

    nets = [train_dan(Xs, yz, Xt, seed=sd) for sd in SEEDS]
    print(f"[dan] {len(nets)} adapters trained ({time.time() - t0:.0f}s)", flush=True)

    def maps(pred_fn):
        p0 = pred_fn(E0)
        imp = np.zeros((n, GRID, GRID), np.float32)
        for i in range(n):
            pv = pred_fn(Ev[i])
            imp[i] = np.abs(pv - p0[i]).reshape(GRID, GRID)
        return imp.mean(0)

    m_kpmp = maps(lambda E: pred_ridge(rk, sk, E))
    m_dan = maps(lambda E: np.mean([dan_predict(nt, sc.transform(E).astype(np.float32), dev)
                                    for nt in nets], 0))

    # the cohort reference is a whole-cohort ridge on GSE307817 (same probe, same tiles)
    s_co = StandardScaler().fit(E_new)
    m_co = RidgeCV(alphas=ALPHAS).fit(s_co.transform(E_new), y_new)
    m_lodo = maps(lambda E: m_co.predict(s_co.transform(E)))

    rows = []
    for name, mp in [("zero_shot_kpmp", m_kpmp), ("dan_d256", m_dan), ("within_cohort_ridge",
                                                                     m_lodo)]:
        c = slice(GRID // 2 - 1, GRID // 2 + 1)
        centre = float(mp[c, c].mean())
        border = float(np.concatenate([mp[0], mp[-1], mp[:, 0], mp[:, -1]]).mean())
        r_nuc = float(spearmanr(mp.ravel(), nuc_map.ravel()).statistic)
        rows.append(dict(model=name, centre=round(centre, 5), border=round(border, 5),
                         centre_over_border=round(centre / (border + 1e-9), 3),
                         spearman_with_nuclei=round(r_nuc, 3)))
        print(f"[80a] {name:20s} centre {centre:.4f} border {border:.4f} "
              f"ratio {centre / border:.2f} | rho(nuclei) {r_nuc:+.2f}", flush=True)

    sims = {}
    ks = ["zero_shot_kpmp", "dan_d256", "within_cohort_ridge"]
    mp_list = [m_kpmp, m_dan, m_lodo]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            r = float(spearmanr(mp_list[i].ravel(), mp_list[j].ravel()).statistic)
            sims[f"{ks[i]}|{ks[j]}"] = r
            print(f"[80a] map similarity {ks[i]} vs {ks[j]}: {r:+.2f}", flush=True)

    pd.DataFrame(rows).to_csv(f"{OUT_T}/80a_dan_occlusion_summary.csv", index=False)
    mrows = []
    for name, mp in zip(ks, mp_list):
        mrows.append(pd.DataFrame({"model": name, "cell": [f"{r}_{c}" for r in range(GRID)
                                                            for c in range(GRID)],
                                   "importance": mp.ravel()}))
    mrows.append(pd.DataFrame({"model": "nuclei_density", "cell": [f"{r}_{c}" for r in range(GRID)
                                                                    for c in range(GRID)],
                               "importance": nuc_map.ravel()}))
    pd.DataFrame(sims, index=[0]).to_csv(f"{OUT_T}/80a_dan_occlusion_similarity.csv", index=False)
    pd.concat(mrows).to_csv(f"{OUT_T}/80a_dan_occlusion_map.csv", index=False)

    # --- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(1, 4, figsize=(14.4, 3.8))
    for a, (nm, mp) in zip(ax[:3], zip(ks, mp_list)):
        im = a.imshow(mp / mp.max(), cmap="magma")
        a.set_title(f"80a — {nm}")
        a.set_xticks([]); a.set_yticks([])
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].bar(range(3), [r["centre_over_border"] for r in rows], color=CP["jama"][:3])
    ax[3].set_xticks(range(3))
    ax[3].set_xticklabels(["zero-shot", "DAN", "within"], rotation=20, fontsize=7)
    ax[3].set_ylabel("centre / border importance")
    ax[3].set_title("80a — focus on tile centre")
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/80a_dan_occlusion.pdf")
    fig.savefig(f"{OUT_P}/80a_dan_occlusion.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
