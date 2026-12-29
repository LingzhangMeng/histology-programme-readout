#!/usr/bin/env python3
"""
94a_build_si_pdf.py — the Supplementary Information PDF for the 4-figure SI.

`85a_supplementary_information.pdf` still carries the old 47 individual SI figures (S1-S47).
After the trim to 4 combined SI figures (2026-12-22, duplication-pruned) the manuscript cites
S1-S4; this script builds the matching single merged SI PDF:

    npj_submission/Supplementary_Information_S1-S4.pdf
        cover    title, the four Supplementary Figures with their titles, the 54
                 human-only Supplementary Data tables (T-number -> file -> contents), notes
        following pages: the four combined SI figures (vector, copied from
                 `2026.12.22_manuscript/figures/supplementary/SupplementaryFigure_S*.pdf`)

Env : /home/meng/envs/spatial/bin/python (PyMuPDF).
"""
from __future__ import annotations

import ast
import os
import sys
import textwrap

import pymupdf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE  # noqa: E402

NPJ = f"{BASE}/npj_digital_medicine_manuscript"
FIGDIR = f"{NPJ}/2026.12.22_manuscript/figures/supplementary"
OUT = f"{NPJ}/npj_submission/Supplementary_Information_S1-S4.pdf"
ARIAL = "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"
ARIAL_B = "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"


def tables():
    src = open(f"{NPJ}/npj_scripts/85a_build_supplementary.py", encoding="utf-8").read()
    return next(ast.literal_eval(n.value) for n in ast.parse(src).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TABLES")


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("m93", f"{NPJ}/npj_scripts/93a_compose_manuscript_figures.py")
    m93 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m93)
    groups = m93.GROUPS
    tabs = tables()

    doc = pymupdf.open()
    W, H, M = 595.44, 841.89, 40.0
    cover = doc.new_page(width=W, height=H)
    y = M
    cover.insert_text((M, y + 12), "Supplementary Information", fontsize=16,
                      fontname="arialbd", fontfile=ARIAL_B); y += 24
    cover.insert_text((M, y + 11), "Matched evaluation of transductive deep adaptation networks",
                      fontsize=10, fontname="arial", fontfile=ARIAL)
    y += 13
    cover.insert_text((M, y + 11), "for cross cohort kidney histology programme readout", fontsize=10,
                      fontname="arial", fontfile=ARIAL)
    y += 26
    cover.insert_text((M, y + 10), "Supplementary Figures", fontsize=11,
                      fontname="arialbd", fontfile=ARIAL_B); y += 16
    for label, title, stems in groups:
        cover.insert_text((M, y + 10), f"Supplementary Figure {label} | {title}  ({len(stems)} panels)",
                          fontsize=8.5, fontname="arial", fontfile=ARIAL)
        y += 13
    y += 10
    cover.insert_text((M, y + 10), "Supplementary Data (files delivered separately as CSV)",
                      fontsize=11, fontname="arialbd", fontfile=ARIAL_B); y += 16
    def write_wrapped(text, width, fontsize):
        nonlocal cover, y
        for part in textwrap.wrap(text, width=width, break_long_words=True):
            if y > H - 60:
                cover = doc.new_page(width=W, height=H); y = M
            cover.insert_text((M, y + 9), part, fontsize=fontsize, fontname="arial", fontfile=ARIAL)
            y += 11

    for tnum, fn, desc in tabs:
        line = f"Supplementary Data {tnum[1:]}  |  {desc}  ({tnum}_{fn})"
        write_wrapped(line, 118, 7.2)
    y += 12
    if y > H - 60:
        cover = doc.new_page(width=W, height=H); y = M
    cover.insert_text((M, y + 10), "Notes", fontsize=11, fontname="arialbd", fontfile=ARIAL_B); y += 15
    for note in [
        "Each Supplementary Figure is one page composed from the vector source figures of the analysis diagnostics.",
        "Panel letters a), b), c) ... are added at the top-left of each panel; the panels keep their internal sub-panel letters.",
        "All figures are vector PDF; the figures are also supplied as individual files under figures/supplementary/.",
        "Figures and captions were rebuilt from the current evidence-reviewed revision; no Supplementary Methods are included (all Methods are in the main text).",
    ]:
        write_wrapped(note, 128, 7.5)

    # the four combined SI figures (vector)
    for label, title, stems in groups:
        f = [p for p in os.listdir(FIGDIR) if p.startswith(f"SupplementaryFigure_{label}_") and p.endswith(".pdf")]
        assert len(f) == 1, (label, f)
        src = pymupdf.open(f"{FIGDIR}/{f[0]}")
        doc.insert_pdf(src)
        src.close()

    doc.set_metadata({"title": "Supplementary Information - npj Digital Medicine submission",
                      "author": "histology-AI arm"})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT, garbage=3, deflate=True)
    n = len(doc)
    doc.close()
    print(f"[saved] {OUT}  ({n} pages, {os.path.getsize(OUT) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
