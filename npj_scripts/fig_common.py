#!/usr/bin/env python3
"""
fig_common.py — shared layout contract for the composed npjDM MAIN figures (82a … 82e).

Every main-figure script imports this so the five figures share one visual grammar:

  * Arial (journal font), small type (7 pt base), no grid, top/right spines off;
  * double-column width 7.2 in — `save()` refuses anything wider;
  * one colour per cohort (CP["jama"]) and one per model family (CP["science"] / grey),
    always taken from Prof. Meng's colour library (~/.reasonix/assets/color-panels);
  * panels lettered a, b, c … in bold, top-left;
  * every number comes from an npj_tables/*.csv — no literal measurement in a plotting script
    (only the pre-declared 0.35 pass bar and axis cosmetics are literal).

Written by 82a–82e only; it holds no data and draws nothing by itself.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
import figure_style  # noqa: F401  headless vector-PDF contract (fonttype 42, no grid)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: F401  (schematic)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE, SEED  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/.reasonix/assets/color-panels"))
from color_panels import CP, as_cmap  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"

MAX_W = 7.2          # npj Digital Medicine double-column width (inches)
BAR = 0.35           # the pre-declared pass bar (76b)
BAR_COL = "0.45"

# --- one colour per cohort (fixed across all five figures) -----------------
COHORT_ORDER = ["KPMP", "GSE250138", "GSE304669", "GSE307817"]
COH_COL = {c: CP["jama"][i] for i, c in enumerate(COHORT_ORDER)}
COH_LAB = {"KPMP": "KPMP", "GSE250138": "ANCA", "GSE304669": "Transplant",
           "GSE307817": "External-1", "GSE317226": "T2D-HD", "GSE206306": "Papilla",
           "GSE300895": "NS-HD", "GSE211785": "FFPE"}

# --- one colour per model family ------------------------------------------
M_ZERO = "0.62"                 # zero-shot baseline (grey)
M_POOL = CP["science"][4]       # pooled-source zero-shot
M_FIX = CP["science"][1]        # the fixed recipe (DAN d=256, λ=1.0, 5-seed ensemble)
M_CEIL = CP["science"][0]       # within-cohort leave-one-donor-out ceiling
M_SEED = CP["science"][3]       # an individual seed
COL_GRID = "0.88"


def journal_style(base=7.0):
    """Arial + small type + no grid (called by every 82x figure script)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base,
        "axes.labelsize": base,
        "xtick.labelsize": base - 1,
        "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def panel(ax, letter, x=-0.13, y=1.06, size=9.0):
    """Bold panel label, top-left, outside the axes — journal style `a)`, `b)`, `c)`."""
    ax.text(x, y, f"{letter})", transform=ax.transAxes, fontweight="bold", va="bottom",
            ha="left", fontsize=size)


def bar_line(ax, x0=None, x1=None, horiz=False, label=None, lw=0.8):
    """The pre-declared 0.35 pass bar (dotted, grey)."""
    if horiz:
        ax.axvline(BAR, color=BAR_COL, ls=(0, (1, 1.6)), lw=lw, zorder=0)
    else:
        ax.axhline(BAR, color=BAR_COL, ls=(0, (1, 1.6)), lw=lw, zorder=0)
    if label:
        ax.annotate(label, xy=(BAR, 1.0) if horiz else (1.0, BAR),
                    xycoords=("data", "axes fraction") if horiz else ("axes fraction", "data"),
                    xytext=(2, -2), textcoords="offset points", fontsize=6, color=BAR_COL,
                    ha="left", va="top")


def nice_axes(ax, left=True, bottom=True):
    ax.tick_params(length=2.5, width=0.6, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
    if not bottom:
        ax.spines["bottom"].set_visible(False)
    return ax


def save(fig, stem, tight=True, title=None):
    """Verify the double-column width, then write the vector PDF + the 300-dpi JPEG."""
    figure_style.relabel_cohorts(fig)
    if title:
        width, height = fig.get_size_inches()
        fig.set_size_inches(width, height + 0.65)
        top = getattr(fig.subplotpars, "top", None)
        if top is not None:
            fig.subplots_adjust(top=top - 0.06)
        fig.suptitle(title, x=0.085, y=0.985, ha="left", fontsize=8.2, fontweight="bold")
    if tight:
        fig.tight_layout()
    w, h = fig.get_size_inches()
    if w > MAX_W + 1e-6:
        raise ValueError(f"{stem}: figure width {w:.2f} in > {MAX_W} in double-column limit")
    fig.savefig(f"{OUT_P}/{stem}.pdf")
    fig.savefig(f"{OUT_P}/{stem}.jpeg", dpi=300, facecolor="white")
    print(f"[saved] {stem}.pdf/.jpeg  {w:.2f} x {h:.2f} in", flush=True)
    qa(stem)
    plt.close(fig)


def qa(stem):
    """Mechanical layout QA on the saved PDF: embedded TrueType only, no Type-3, no
    overlapping words, no word outside the page box.  Prints one line per figure."""
    import re
    import subprocess

    pdf = f"{OUT_P}/{stem}.pdf"
    run = lambda c: subprocess.run(c, capture_output=True, text=True, timeout=180).stdout
    info = run(["pdfinfo", pdf])
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
    pw, ph = float(m.group(1)), float(m.group(2))
    fonts = [l for l in run(["pdffonts", pdf]).splitlines()[2:] if l.strip()]
    t3 = sum("Type 3" in l for l in fonts)
    txt = run(["pdftotext", "-bbox", pdf, "-"])
    ws = re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>',
                    txt)
    if not ws:
        print(f"[qa] {stem}: no text found", flush=True)
        return
    b = np.array([[float(x) for x in r[:4]] for r in ws])
    lab = [r[4] for r in ws]
    ix0 = np.maximum(b[:, None, 0], b[None, :, 0]); iy0 = np.maximum(b[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(b[:, None, 2], b[None, :, 2]); iy1 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area = np.minimum((b[:, 2] - b[:, 0])[:, None] * (b[:, 3] - b[:, 1])[:, None],
                      (b[:, 2] - b[:, 0])[None, :] * (b[:, 3] - b[:, 1])[None, :])
    np.fill_diagonal(inter, 0)
    bad = ((inter > 0.3 * np.maximum(area, 1e-9)).any(1))
    out = (b[:, 0] < 0) | (b[:, 1] < 0) | (b[:, 2] > pw) | (b[:, 3] > ph)
    flag = ""
    if t3:
        flag += f" TYPE3={t3}"
    if bad.any():
        flag += f" OVERLAP={bad.mean():.3f} {[lab[i] for i in np.flatnonzero(bad)][:8]}"
    if out.any():
        flag += f" OUTSIDE={int(out.sum())} {[lab[i] for i in np.flatnonzero(out)][:8]}"
    print(f"[qa] {stem}: {pw / 72:.2f}x{ph / 72:.2f} in, {len(fonts)} fonts, "
          f"{len(ws)} words{flag if flag else ' — clean'}", flush=True)



def read(name):
    """Read an npj_tables CSV by file name."""
    return pd.read_csv(f"{OUT_T}/{name}")


def despine_legend(ax, **kw):
    kw.setdefault("frameon", False)
    kw.setdefault("handlelength", 1.2)
    kw.setdefault("borderpad", 0.2)
    kw.setdefault("labelspacing", 0.3)
    return ax.legend(**kw)
