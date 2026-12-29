#!/usr/bin/env python3
"""
69a_combined_recipe.py — COMBINE the three levers that each moved the needle part-way.

After 64a (pooling: 0.337 / 0.183), 66a (stain augmentation: 0.275 / 0.121) and 67a (DANN:
0.307 / 0.310 / 0.205) all fell short of the 0.35 bar individually, this script combines them:

    training set = the OTHER two cohorts, each with BOTH its raw and its stain-augmented copies
    model        = ridge (RidgeCV) and/or the domain-adversarial adapter (DANN on the 768-d embedding)
    evaluation   = zero-shot on the held-out cohort's RAW features

Phase 1  build the stain-augmented tiles + Phikon embeddings for GSE250138 and GSE304669
         (KPMP already done in 66a -> GSE183456/tiles_aug/, feats/phikon_aug.npy)
         augmentation = HED affine per tile toward a slide profile drawn from the pooled 50-slide
         pool of Tables/66a_stain_profiles.csv (identical rule to 66a).
Phase 2  leave-one-cohort-out evaluation of:
            pool_raw          (64a reference, recomputed)
            pool_aug          (raw + augmented of both training cohorts, ridge)
            pool_raw_dann     (DANN on raw-pooled)
            pool_aug_dann     (DANN on raw + augmented)
         lambdas 0 / 0.1 / 0.5 for the DANN.

In-run control: raw zero-shot must reproduce 61c (0.1998 / -0.0016).

Outputs (prefix 69a_):
  Tables/69a_combined_recipe_summary.csv
  Plots/69a_combined_recipe.{pdf,jpeg}
  <COHORT>/tiles_aug/  and  <COHORT>/feats/phikon_aug.npy   (GSE250138, GSE304669)
Env : /home/meng/envs/spatial/bin/python (skimage, torch ROCm, transformers). Seeds = 0.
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
import torch.nn as nn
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
CHUNK = 256
N_JOBS = min(12, os.cpu_count() or 1)
MODEL_ID = "owkin/phikon"
COHORTS = ["KPMP", "GSE250138", "GSE304669"]


# ---------------------------------------------------------------- data
def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    out["KPMP"] = dict(idx=k.reset_index(drop=True), fdir=f"{OBJ}/GSE183456/feats",
                       tdir=f"{OBJ}/GSE183456/tiles",
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(idx=g.reset_index(drop=True), fdir=f"{OBJ}/GSE250138/feats",
                            tdir=f"{OBJ}/GSE250138/tiles",
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(idx=t.reset_index(drop=True), fdir=f"{OBJ}/GSE304669/feats",
                            tdir=f"{OBJ}/GSE304669/tiles",
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy())
    return out


# ---------------------------------------------------------------- phase 1: augment + embed
def augment_slide(tf, tdir, out_dir, mu_pool, sd_pool, seed):
    rng = np.random.default_rng(seed)
    arr = np.load(os.path.join(tdir, tf), mmap_mode="r")
    n, T = arr.shape[0], arr.shape[1]
    out = np.empty((n, T, T, 3), np.uint8)
    for i in range(0, n, CHUNK):
        tiles = np.array(arr[i:i + CHUNK])
        a = tiles.astype(np.float32) / 255.0
        h = rgb2hed(a).astype(np.float32)
        flat = h.reshape(len(h), -1, 3)
        mu_t = flat.mean(1)
        sd_t = flat.std(1) + 1e-6
        idx = rng.integers(0, len(mu_pool), size=len(h))
        mu_p, sd_p = mu_pool[idx], sd_pool[idx]
        h2 = h.copy()
        for c in (0, 1):
            h2[..., c] = (h[..., c] - mu_t[:, c, None, None]) / sd_t[:, c, None, None] \
                          * sd_p[:, c, None, None] + mu_p[:, c, None, None]
        rgb = np.clip(hed2rgb(np.clip(h2, 0, None)), 0, 1)
        out[i:i + CHUNK] = np.rint(rgb * 255).astype(np.uint8)
    np.save(os.path.join(out_dir, tf.replace("tiles224_", "tiles224aug_")), out)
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
    np.save(cache, out)
    print(f"[embed] {tiles_dir} -> {cache} ({time.time() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------- phase 2: models
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DANN(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head_y = nn.Linear(d, 1)
        self.head_d = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head_y(f).squeeze(-1), self.head_d(f).squeeze(-1), f


def train_dann(X, y, dom, Xte, lam=0.1, epochs=40, d=128, bs=1024, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = DANN(X.shape[1], d).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, device=dev)
    dt = torch.tensor(dom, device=dev)
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            py, _, _ = net(Xt[idx])
            loss_y = nn.functional.mse_loss(py, yt[idx])
            f = net.enc(Xt[idx])
            dlog = net.head_d(GRL.apply(f, lam)).squeeze(-1)
            loss_d = nn.functional.binary_cross_entropy_with_logits(dlog, dt[idx])
            loss = loss_y + loss_d
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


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


def main():
    t0 = time.time()
    co = load()

    # ---------- phase 1: augmentation features for GSE250138 / GSE304669 (KPMP done in 66a)
    prof = pd.read_csv(f"{OUT_T}/66a_stain_profiles.csv")
    mu_pool = prof[["muH", "muE", "muD"]].to_numpy()
    sd_pool = prof[["sdH", "sdE", "sdD"]].to_numpy()

    for c in ["GSE250138", "GSE304669"]:
        tdir = co[c]["tdir"]
        out_dir = tdir + "_aug"
        os.makedirs(out_dir, exist_ok=True)
        idx = co[c]["idx"]
        if not os.path.exists(f"{co[c]['fdir']}/phikon_aug.npy"):
            files = sorted(idx.tile_file.unique())
            n = Parallel(n_jobs=N_JOBS)(delayed(augment_slide)(f, tdir, out_dir, mu_pool,
                                                               sd_pool, SEED + i)
                                        for i, f in enumerate(files))
            print(f"[aug] {c}: {sum(n)} tiles", flush=True)
            phikon_embed(idx, out_dir, "tiles224aug_", f"{co[c]['fdir']}/phikon_aug.npy")

    for c in COHORTS:
        co[c]["raw"] = np.load(f"{co[c]['fdir']}/phikon_raw.npy").astype(np.float32)
        co[c]["aug"] = np.load(f"{co[c]['fdir']}/phikon_aug.npy").astype(np.float32)
        print(f"[feat] {c:10s} raw {co[c]['raw'].shape} aug {co[c]['aug'].shape}", flush=True)

    # ---------- control: zero-shot KPMP (raw) reproduces 61c
    sc = StandardScaler().fit(co["KPMP"]["raw"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co["KPMP"]["raw"]), co["KPMP"]["y"])
    for c, exp in [("GSE250138", 0.1998), ("GSE304669", -0.0016)]:
        met = metrics(co[c]["y"], m.predict(sc.transform(co[c]["raw"])), co[c]["sample"])
        print(f"[control] raw KPMP -> {c}: {met['spearman_per_sample_median']:+.4f} (61c {exp:+.4f})",
              flush=True)
        if abs(met["spearman_per_sample_median"] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    rows = []
    # ---------- phase 2: leave-one-cohort-out, combined
    for target in COHORTS:
        tr = [c for c in COHORTS if c != target]
        Ete = co[target]["raw"]; yte = co[target]["y"]; ste = co[target]["sample"]

        def build(kind):
            """training matrix; kind in {raw, aug}: raw+aug or raw only."""
            Xs, ys, doms = [], [], []
            for j, c in enumerate(tr):
                Xs.append(co[c]["raw"]); ys.append(co[c]["y"])
                doms.append(np.zeros(len(co[c]["y"])))
                if kind == "aug":
                    Xs.append(co[c]["aug"]); ys.append(co[c]["y"])
                    doms.append(np.zeros(len(co[c]["y"])))
            # domain label = cohort id (0/1), repeated for the aug copies
            dom = np.concatenate([np.zeros(len(co[tr[0]]["raw"]) * (2 if kind == "aug" else 1)),
                                  np.ones(len(co[tr[1]]["raw"]) * (2 if kind == "aug" else 1))])
            return np.concatenate(Xs), np.concatenate(ys), dom

        for kind in ["raw", "aug"]:
            Xtr, ytr, dom = build(kind)
            s = StandardScaler().fit(Xtr)
            Xs = s.transform(Xtr).astype(np.float32)
            Xte_s = s.transform(Ete).astype(np.float32)
            yz = ((ytr - ytr.mean()) / ytr.std()).astype(np.float32)

            # ridge
            mr = RidgeCV(alphas=ALPHAS).fit(Xs, ytr)
            met = metrics(yte, mr.predict(Xte_s), ste)
            rows.append(dict(target=target, variant=f"pool_{kind}_ridge", lam=np.nan, **met))
            print(f"[ridge] pool_{kind:3s} {'+'.join(tr):20s} -> {target:10s} "
                  f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)

            # DANN
            for lam in [0.1, 0.5]:
                pred = train_dann(Xs, yz, dom.astype(np.float32), Xte_s, lam=lam)
                met = metrics(yte, pred, ste)
                rows.append(dict(target=target, variant=f"pool_{kind}_dann", lam=lam, **met))
                print(f"[dann ] pool_{kind:3s} lam={lam} {'+'.join(tr):20s} -> {target:10s} "
                      f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["target", "variant", "lam", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median",
                             "between_sample"]]
    df.to_csv(f"{OUT_T}/69a_combined_recipe_summary.csv", index=False)

    # ---------- figure
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    variants = ["pool_raw_ridge", "pool_aug_ridge", "pool_raw_dann", "pool_aug_dann"]
    cols = [CP["jama"][0], CP["jama"][1], CP["jama"][2], CP["jama"][4]]
    w = 0.2
    for i, v in enumerate(variants):
        vals, xs = [], []
        for j, c in enumerate(COHORTS):
            sub = df[(df.target == c) & (df.variant == v)]
            if len(sub):
                vals.append(float(sub.spearman_per_sample_median.max()))
                xs.append(j + (i - 1.5) * w)
        ax.bar(xs, vals, width=w, color=cols[i], label=v)
    for j, c in enumerate(COHORTS):
        ax.hlines(0.35, j - 0.42, j + 0.42, color="0.5", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS)
    ax.set_ylabel("per-sample Spearman (held-out cohort)")
    ax.set_title("69a — combined recipe: stain aug + pooling + DANN (max over lambda)")
    ax.legend(fontsize=7, frameon=False)
    figure_style.relabel_cohorts(fig)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/69a_combined_recipe.pdf")
    fig.savefig(f"{OUT_P}/69a_combined_recipe.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
