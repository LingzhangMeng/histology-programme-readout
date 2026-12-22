#!/usr/bin/env python3
"""
60d_gse322686_fewshot.py — can the cross-species zero-shot failure be repaired with a few
labelled MOUSE sections?

60c showed: KPMP-trained Phikon ridge predicts the mouse LN programme at per-section rho ~0.0,
while within-mouse leave-one-section-out reaches 0.63 — so the programme IS readable from mouse
H&E, the human-trained model just does not transfer. This is the cross-species analogue of the
human cross-cohort result (`57c` 0.20 zero-shot -> `58a` few-shot, 1 donor -> 0.445).

Design (identical to 58a's few-shot arm):
  * train = KPMP (25,851 spots) + k GSE322686 sections;  test = the held-out section
  * every subset of k sections is enumerated exhaustively (C(3,k) = 3, 3, 1 for k = 1, 2, 3),
    so k = 3 is exactly "KPMP + the other 3 mouse sections" and k = 0 is 60c's zero-shot
  * Ridge with the alpha chosen by the KPMP RidgeCV fit (as 58a), StandardScaler refit on train
  * metric: per-section Spearman of the held-out section (median over folds/subsets)

Outputs (prefix 60d_):
  Tables/60d_gse322686_fewshot.csv
  Plots/60d_gse322686_fewshot.{pdf,jpeg}
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.preprocessing import StandardScaler

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
K_FEAT = f"{OBJ}/GSE183456/feats"
M_FEAT = f"{OBJ}/GSE322686/feats"
K_INDEX = f"{OUT_T}/56b_kpmp_tile_index.csv"
M_INDEX = f"{OUT_T}/60b_gse322686_tile_index.csv"

ALPHAS = np.logspace(-1, 4, 11)


def main():
    t0 = time.time()
    k = pd.read_csv(K_INDEX)
    m = pd.read_csv(M_INDEX)
    yk = k.score_full_resid.to_numpy(float)
    ym = m.score_full_resid.to_numpy(float)
    Ek = np.load(os.path.join(K_FEAT, "phikon_raw.npy")).astype(np.float32)
    Em = np.load(os.path.join(M_FEAT, "phikon_raw.npy")).astype(np.float32)
    sm = m["sample"].to_numpy()
    sections = list(pd.unique(sm))
    print(f"[in] KPMP {len(yk)} spots | mouse {len(ym)} spots, {len(sections)} sections", flush=True)

    # alpha from the KPMP-only fit (same convention as 58a)
    sc0 = StandardScaler().fit(Ek)
    alpha0 = float(RidgeCV(alphas=ALPHAS).fit(sc0.transform(Ek), yk).alpha_)
    print(f"[alpha] KPMP RidgeCV alpha = {alpha0:.4g}", flush=True)

    rows = []
    for kk in [0, 1, 2, 3]:
        per_s = []
        for held in sections:
            others = [s for s in sections if s != held]
            subsets = [()] if kk == 0 else list(itertools.combinations(others, kk))
            for sel in subsets:
                msk = np.isin(sm, sel) if sel else np.zeros(len(sm), bool)
                Xtr = np.concatenate([Ek, Em[msk]]) if sel else Ek
                ytr = np.concatenate([yk, ym[msk]]) if sel else yk
                sc = StandardScaler().fit(Xtr)
                mod = Ridge(alpha=alpha0).fit(sc.transform(Xtr), ytr)
                te = sm == held
                p = mod.predict(sc.transform(Em[te]))
                per_s.append(spearmanr(ym[te], p).statistic)
        rows.append(dict(k_sections=kk, n_scores=len(per_s),
                         per_section_rho_median=round(float(np.median(per_s)), 4),
                         per_section_rho_min=round(float(np.min(per_s)), 4),
                         per_section_rho_max=round(float(np.max(per_s)), 4)))
        print(f"[fewshot k={kk}] per-section median {np.median(per_s):+.3f} "
              f"(min {np.min(per_s):+.3f}, max {np.max(per_s):+.3f}, n={len(per_s)})", flush=True)

    fs = pd.DataFrame(rows)
    fs.to_csv(f"{OUT_T}/60d_gse322686_fewshot.csv", index=False)

    _sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
    from color_panels import CP  # noqa: E402
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(fs.k_sections, fs.per_section_rho_median, "o-", color=CP["jama"][1], lw=1.6, ms=6)
    ax.fill_between(fs.k_sections, fs.per_section_rho_min, fs.per_section_rho_max,
                    color=CP["jama"][1], alpha=0.15, lw=0)
    ceil = float(pd.read_csv(f"{OUT_T}/60c_gse322686_crossspecies_summary.csv")
                 .set_index("model").loc["phikon_mouse_LOSO", "spearman_per_section_median"])
    ax.axhline(ceil, color="0.55", ls=":", lw=0.8)
    ax.text(0.03, ceil, f"within-mouse ceiling {ceil:.2f}", fontsize=7, color="0.4", va="bottom")
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xlabel("labelled mouse sections added to KPMP")
    ax.set_ylabel("held-out section Spearman")
    ax.set_title("few-shot cross-species adaptation (GSE322686)")
    ax.set_xticks(fs.k_sections)
    fig.tight_layout()
    fig.savefig(f"{OUT_P}/60d_gse322686_fewshot.pdf")
    fig.savefig(f"{OUT_P}/60d_gse322686_fewshot.jpeg", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
