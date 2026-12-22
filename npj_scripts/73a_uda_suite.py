#!/usr/bin/env python3
"""
73a_uda_suite.py — the STANDARD unsupervised-domain-adaptation suite, run properly.

`72a` only ran the adversarial DANN (source vs unlabeled target). This script runs the other
textbook UDA methods on the same cached embeddings (Phikon, 768-d) and the same protocol
(leave-one-cohort-out; source labelled, target UNLABELED), each with a small trainable adapter:

  dan        deep adaptation network: MSE(source) + λ·MK-MMD(source features, target features)
  deepcoral  MSE(source) + λ·DeepCORAL loss (second-order feature statistics alignment)
  wdgrl      Wasserstein domain-adversarial: a clipped critic estimates the Wasserstein distance
  ot         optimal-transport alignment: discrete OT maps the target embeddings onto the source
             distribution (Sinkhorn, on a subsample), then the source ridge is applied
  noda       control: the same adapter architecture trained on the source only (λ = 0)

Settings: source = KPMP (classic single-source UDA) and source = the two other cohorts (multi-source
— every leave-one-cohort-out fold). λ ∈ {0.1, 1.0}.

In-run control: the raw zero-shot reproduces 61c (0.1998 / −0.0016).
Outputs (prefix 73a_):
  Tables/73a_uda_suite_summary.csv
  Plots/73a_uda_suite.{pdf,jpeg}
Env : /home/meng/envs/spatial/bin/python (torch; POT optional for OT). Seeds = 0.
Parallelism: not needed — the adapters train on the GPU.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn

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
COHORTS = ["KPMP", "GSE250138", "GSE304669"]


def load():
    out = {}
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")
    ks = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_scores.csv")[["gsm", "barcode", "title"]]
    k = k.merge(ks, on=["gsm", "barcode"], how="left")
    out["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                       y=k.score_full_resid.to_numpy(float),
                       sample=k.gsm.astype(str).to_numpy())
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    out["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                            y=g.score_full_resid.to_numpy(float),
                            sample=g.accession.astype(str).to_numpy())
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")
    out["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                            y=t.score_full_resid.to_numpy(float),
                            sample=t.accession.astype(str).to_numpy())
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


# ---------------------------------------------------------------- losses
def mmd_rbf(xs, xt, sigmas=(1.0, 2.0, 4.0, 8.0)):
    """Multi-kernel MMD between two feature batches (x: n x d)."""
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    kxx, kyy, kxy = k(xs, xs), k(xt, xt), k(xs, xt)
    return kxx.mean() + kyy.mean() - 2 * kxy.mean()


def coral_loss(fs, ft):
    d = fs.shape[1]
    fs = fs - fs.mean(0)
    ft = ft - ft.mean(0)
    cs = fs.T @ fs / (len(fs) - 1)
    ct = ft.T @ ft / (len(ft) - 1)
    return ((cs - ct) ** 2).sum() / (4 * d * d)


class Enc(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f).squeeze(-1), f


class Critic(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_adapter(Xs, ys, Xt, Xte, method="noda", lam=0.0, epochs=30, d=128, bs=1024,
                  lr=1e-3, seed=SEED):
    """Train encoder+head on labelled source; alignment term depends on `method`."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Enc(Xs.shape[1], d).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    critic = None
    if method == "wdgrl":
        critic = Critic(d).to(dev)
        opt_c = torch.optim.RMSprop(critic.parameters(), lr=lr)
    Xs_t = torch.tensor(Xs, device=dev); ys_t = torch.tensor(ys, device=dev)
    Xt_t = torch.tensor(Xt, device=dev)
    ns, nt = len(Xs), len(Xt)
    for ep in range(epochs):
        net.train()
        ps = torch.randperm(ns, device=dev)
        for i in range(0, ns, bs):
            ib = ps[i:i + bs]
            jb = torch.randint(0, nt, (min(bs, nt),), device=dev)
            py, fs = net(Xs_t[ib])
            _, ft = net(Xt_t[jb])
            loss = nn.functional.mse_loss(py, ys_t[ib])
            if method == "dan" and lam > 0:
                loss = loss + lam * mmd_rbf(fs, ft)
            elif method == "deepcoral" and lam > 0:
                loss = loss + lam * coral_loss(fs, ft)
            elif method == "wdgrl" and lam > 0:
                # encoder minimises the critic's Wasserstein estimate
                loss = loss + lam * (critic(fs).mean() - critic(ft).mean())
            opt.zero_grad(); loss.backward(); opt.step()
            if method == "wdgrl" and lam > 0:
                # critic step on detached features (no in-place edit inside a live graph)
                with torch.no_grad():
                    _, fsd = net(Xs_t[ib])
                    _, ftd = net(Xt_t[jb])
                opt_c.zero_grad()
                lc = -(critic(fsd).mean() - critic(ftd).mean())
                lc.backward()
                for pp in critic.parameters():
                    pp.data.clamp_(-0.01, 0.01)
                opt_c.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte, device=dev))[0].cpu().numpy()


def ot_align(Xs, Xt, n_sub=2500, seed=SEED):
    """Discrete Sinkhorn OT: map a target subsample onto a source subsample, then kNN-interpolate."""
    rng = np.random.default_rng(seed)
    i_s = rng.choice(len(Xs), size=min(n_sub, len(Xs)), replace=False)
    i_t = rng.choice(len(Xt), size=min(n_sub, len(Xt)), replace=False)
    A, B = Xs[i_s].astype(np.float64), Xt[i_t].astype(np.float64)
    C = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    np.maximum(C, 0.0, out=C)                                  # squared distance, no NxD tensor
    eps = C.max() * 0.05
    K = np.exp(-C / eps)
    u = np.ones(len(A)); v = np.ones(len(B))
    for _ in range(60):
        u = K.sum(1) ** -1 * (len(A) / (K @ v))
        v = K.sum(0) ** -1 * (len(B) / (K.T @ u))
    P = (u[:, None] * K) * v[None, :] * len(A)                  # transport plan
    # barycentric map: each target sample -> weighted average of source samples
    W = P.T / np.maximum(P.sum(0), 1e-12)                        # n_t x n_s
    T = W @ A                                                    # n_t x d (aligned target)
    return T, i_t


def main():
    t0 = time.time()
    co = load()

    # ---- control
    sc = StandardScaler().fit(co["KPMP"]["E"])
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(co["KPMP"]["E"]), co["KPMP"]["y"])
    for c, exp in [("GSE250138", 0.1998), ("GSE304669", -0.0016)]:
        met = metrics(co[c]["y"], m.predict(sc.transform(co[c]["E"])), co[c]["sample"])
        print(f"[control] raw KPMP -> {c}: {met['spearman_per_sample_median']:+.4f} (61c {exp:+.4f})",
              flush=True)
        if abs(met["spearman_per_sample_median"] - exp) > 1e-4:
            raise SystemExit("positive control failed")

    rows = []

    # ---- setting A: single source = KPMP
    for tgt in ["GSE250138", "GSE304669"]:
        s = StandardScaler().fit(co["KPMP"]["E"])
        Xs = s.transform(co["KPMP"]["E"]).astype(np.float32)
        Xt = s.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((co["KPMP"]["y"] - co["KPMP"]["y"].mean()) / co["KPMP"]["y"].std()).astype(np.float32)
        for method in ["noda", "dan", "deepcoral", "wdgrl"]:
            for lam in ([0.0] if method == "noda" else [0.1, 1.0]):
                pred = train_adapter(Xs, yz, Xt, Xt, method=method, lam=lam)
                met = metrics(co[tgt]["y"], pred, co[tgt]["sample"])
                rows.append(dict(source="KPMP", target=tgt, method=method, lam=lam, **met))
                print(f"[A] {method:10s} lam={lam} KPMP -> {tgt:10s} "
                      f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)

    # ---- setting B: multi-source (the two other cohorts)
    for tgt in COHORTS:
        src = [c for c in COHORTS if c != tgt]
        X = np.concatenate([co[c]["E"] for c in src])
        y = np.concatenate([co[c]["y"] for c in src])
        s = StandardScaler().fit(X)
        Xs = s.transform(X).astype(np.float32)
        Xt = s.transform(co[tgt]["E"]).astype(np.float32)
        yz = ((y - y.mean()) / y.std()).astype(np.float32)
        for method in ["noda", "dan", "deepcoral", "wdgrl"]:
            for lam in ([0.0] if method == "noda" else [0.1, 1.0]):
                pred = train_adapter(Xs, yz, Xt, Xt, method=method, lam=lam)
                met = metrics(co[tgt]["y"], pred, co[tgt]["sample"])
                rows.append(dict(source="+".join(src), target=tgt, method=method, lam=lam, **met))
                print(f"[B] {method:10s} lam={lam} {'+'.join(src):20s} -> {tgt:10s} "
                      f"per-sample {met['spearman_per_sample_median']:+.3f}", flush=True)

    # ---- OT alignment (single source = KPMP, and multi-source)
    for tgt in ["GSE250138", "GSE304669"]:
        for srcname, srcs in [("KPMP", ["KPMP"]),
                              ("multi", [c for c in COHORTS if c != tgt])]:
            X = np.concatenate([co[c]["E"] for c in srcs])
            y = np.concatenate([co[c]["y"] for c in srcs])
            # OT on the subsample -> aligned target rows -> ridge trained on source
            s0 = StandardScaler().fit(X)
            Xs0 = s0.transform(X).astype(np.float64)
            Xt0 = s0.transform(co[tgt]["E"]).astype(np.float64)
            T, i_t = ot_align(Xs0, Xt0)
            sc = StandardScaler().fit(Xs0)
            mm = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xs0), y)
            pred_sub = mm.predict(sc.transform(T))
            # fill: use the OT-aligned prediction for the subsample, and the plain zero-shot
            # prediction for the rest (to score all spots)
            pred_all = mm.predict(sc.transform(Xt0))
            pred_all[i_t] = pred_sub
            met = metrics(co[tgt]["y"], pred_all, co[tgt]["sample"])
            rows.append(dict(source=srcname, target=tgt, method="ot", lam=np.nan, **met))
            print(f"[OT] {'+'.join(srcs):20s} -> {tgt:10s} per-sample "
                  f"{met['spearman_per_sample_median']:+.3f}", flush=True)

    df = pd.DataFrame(rows)[["source", "target", "method", "lam", "spearman_pooled",
                             "spearman_per_sample_median", "auc_topquartile_median",
                             "between_sample"]]
    df.to_csv(f"{OUT_T}/73a_uda_suite_summary.csv", index=False)

    # ---- figure: best per target x method (multi-source setting)
    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    best = df.groupby(["target", "method"], as_index=False).spearman_per_sample_median.max()
    methods = ["noda", "dan", "deepcoral", "wdgrl", "ot"]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    w = 0.16
    for i, mt in enumerate(methods):
        vals, xs = [], []
        for j, t in enumerate(COHORTS):
            sub = best[(best.target == t) & (best.method == mt)]
            vals.append(float(sub.spearman_per_sample_median.iloc[0]) if len(sub) else np.nan)
            xs.append(j + (i - 2) * w)
        ax.bar(xs, vals, width=w, color=CP["jama"][i % 5], label=mt)
    ax.axhline(0.35, color="0.5", ls=":", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(COHORTS)
    ax.set_ylabel("per-sample Spearman (target)")
    ax.set_title("73a — standard UDA suite (best over λ / source setting)")
    ax.legend(fontsize=7, frameon=False, ncol=5)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/73a_uda_suite.pdf")
    fig.savefig(f"{OUT_P}/73a_uda_suite.jpeg", dpi=300, facecolor="white")
    plt.close(fig)

    print("\n" + df.to_string(index=False))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
