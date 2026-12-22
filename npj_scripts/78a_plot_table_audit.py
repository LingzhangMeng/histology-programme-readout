#!/usr/bin/env python3
"""
78a_plot_table_audit.py — mechanical quality audit of the npjDM AI-study outputs.

Scans every figure (Plots/<prefix>_*.pdf + .jpeg) and table (Tables/<prefix>_*.csv) produced by
the histology-AI arm (scripts 56a .. 77d) and records, per file:

  figure : PDF page size (inches), font count, Type-3 fonts, all fonts embedded,
           raster images inside the PDF, character count, word-box overlap fraction
           (colliding text — crowded tick labels/legends), JPEG pixel size + dpi
  table  : rows, columns, NaN cells, file size

A `flags` column marks the concrete issues that need a look.

Outputs (prefix 78a_):
  Tables/78a_figure_audit.csv
  Tables/78a_table_audit.csv
  Tables/78a_audit_summary.csv
Env : /home/meng/envs/sidish_env/bin/python (PIL). Uses poppler-utils (pdfinfo, pdffonts,
      pdfimages, pdftotext) via subprocess. Parallelism: joblib over files.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess

import numpy as np
import pandas as pd
from PIL import Image
from joblib import Parallel, delayed

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
PLOTS = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
N_JOBS = 8
PREFIX_RE = re.compile(r"^(5[6-9]|6[0-9]|7[0-7])[a-z]?_")


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    except Exception as exc:                      # loud, never silent
        print(f"[warn] {cmd}: {exc}", flush=True)
        return ""


def word_overlap(pdf):
    """Fraction of words whose bbox overlaps another word's bbox by >30% of the smaller box."""
    out = run(["pdftotext", "-bbox", pdf, "-"])
    words = re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">',
                       out)
    if not words:
        return 0.0
    b = np.array(words, dtype=float)
    n = len(b)
    bad = np.zeros(n, bool)
    for i in range(n):
        ix0 = np.maximum(b[i, 0], b[:, 0]); iy0 = np.maximum(b[i, 1], b[:, 1])
        ix1 = np.minimum(b[i, 2], b[:, 2]); iy1 = np.minimum(b[i, 3], b[:, 3])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        area = np.minimum((b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]),
                          (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
        bad |= (inter > 0.3 * np.maximum(area, 1e-9)) & (np.arange(n) != i)
    return round(float(bad.mean()), 3)


def audit_figure(pdf):
    stem = os.path.basename(pdf)[:-4]
    prefix = stem.split("_")[0]
    info = run(["pdfinfo", pdf])
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
    w_in = round(float(m.group(1)) / 72, 2) if m else np.nan
    h_in = round(float(m.group(2)) / 72, 2) if m else np.nan
    fonts = run(["pdffonts", pdf]).splitlines()[2:]
    fonts = [f for f in fonts if f.strip()]
    type3 = sum("Type 3" in f for f in fonts)
    emb = sum(" yes " in f for f in fonts)
    imgs = max(0, len(run(["pdfimages", "-list", pdf]).splitlines()) - 2)
    txt = run(["pdftotext", pdf, "-"])
    n_chars = len(txt.strip())
    jpg = pdf[:-4] + ".jpeg"
    if os.path.exists(jpg):
        im = Image.open(jpg)
        jw, jh = im.size
        dpi = im.info.get("dpi", (0, 0))
        dpi = int(round(dpi[0])) if dpi else 0
    else:
        jw = jh = dpi = 0
    ov = word_overlap(pdf)

    flags = []
    if type3:
        flags.append("type3_font")
    if emb < len(fonts):
        flags.append("unembedded_font")
    if dpi and dpi < 300:
        flags.append(f"dpi_{dpi}")
    if not os.path.exists(jpg):
        flags.append("no_jpeg")
    if ov > 0.02:
        flags.append(f"text_overlap_{ov:.2f}")
    if n_chars < 50:
        flags.append("little_text")
    if w_in < 3.5 or h_in < 2.0:
        flags.append("small_figure")
    return dict(prefix=prefix, figure=stem, w_in=w_in, h_in=h_in, n_fonts=len(fonts),
                type3=type3, emb_yes=emb, n_images=imgs, n_chars=n_chars,
                jpeg_w=jw, jpeg_h=jh, jpeg_dpi=dpi, text_overlap=ov,
                flags=";".join(flags) or "ok")


def audit_table(csv_):
    stem = os.path.basename(csv_)[:-4]
    prefix = stem.split("_")[0]
    try:
        d = pd.read_csv(csv_)
        rows, cols = d.shape
        nan = int(d.isna().sum().sum())
    except Exception as exc:                      # loud, never silent
        print(f"[warn] {csv_}: {exc}", flush=True)
        rows = cols = nan = -1
    kb = round(os.path.getsize(csv_) / 1024, 1)
    flags = []
    if nan > 0:
        flags.append(f"nan_{nan}")
    if rows == 0:
        flags.append("empty")
    if kb > 5000:
        flags.append("large")
    return dict(prefix=prefix, table=stem, rows=rows, cols=cols, n_nan=nan, size_kb=kb,
                flags=";".join(flags) or "ok")


def main():
    pdfs = sorted(p for p in glob.glob(f"{PLOTS}/*.pdf")
                  if PREFIX_RE.match(os.path.basename(p)))
    csvs = sorted(p for p in glob.glob(f"{OUT_T}/*.csv")
                  if PREFIX_RE.match(os.path.basename(p)))
    print(f"[in] {len(pdfs)} figure PDFs, {len(csvs)} tables", flush=True)

    figs = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(audit_figure)(p) for p in pdfs))
    tabs = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(audit_table)(p) for p in csvs))
    figs.to_csv(f"{OUT_T}/78a_figure_audit.csv", index=False)
    tabs.to_csv(f"{OUT_T}/78a_table_audit.csv", index=False)

    summ = pd.DataFrame([
        dict(item="figures", n=len(figs),
             ok=int((figs["flags"] == "ok").sum()),
             flagged=int((figs["flags"] != "ok").sum())),
        dict(item="tables", n=len(tabs),
             ok=int((tabs["flags"] == "ok").sum()),
             flagged=int((tabs["flags"] != "ok").sum())),
    ])
    summ.to_csv(f"{OUT_T}/78a_audit_summary.csv", index=False)

    print("\n" + summ.to_string(index=False))
    print("\n-- figures: flag counts --")
    print(figs["flags"].str.split(";").explode().value_counts().to_string())
    print("\n-- figures: flagged --")
    print(figs[figs["flags"] != "ok"][["figure", "w_in", "h_in", "n_images", "text_overlap",
                                    "flags"]].to_string(index=False))
    print("\n-- tables: flagged --")
    print(tabs[tabs["flags"] != "ok"][["table", "rows", "cols", "n_nan", "flags"]].to_string(index=False))
    print("\n-- figure size distribution (inches) --")
    print(figs[["w_in", "h_in"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
