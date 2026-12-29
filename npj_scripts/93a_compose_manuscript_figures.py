#!/usr/bin/env python3
"""
93a_compose_manuscript_figures.py — the manuscript figure folder for the npj DM submission.

Collects the SIX combined main figures and builds the FOUR combined supplementary figures
(current diagnostics regrouped by argument role; see
`npj_docs/FIGURE_PLAN_COMBINED_NPJDM.md` §3 + addendum), all vector, into

    2026.12.22_manuscript/figures/
        main/           Figure1..Figure6  (.pdf + 300-dpi .jpeg)
        supplementary/  SupplementaryFigure_S1..S4 (.pdf + .jpeg)
        Combined_Supplementary_Figures_S1-S4.pdf    (the 4 on one file)
        README_figures.md
        LEGENDS_combined_supplementary_figures.md

Rules followed
  * **vector composition** — every combined SI figure is assembled from the SOURCE VECTOR PDFs
    with PyMuPDF `show_pdf_page` (never rasterised); a JPEG preview is also written at 300 dpi;
  * page width starts at **A4 width (595.44 pt = 8.27 in)** and widens when needed to preserve
    source text at ≥5 pt; height fits the content; Arial;
  * every panel is labelled **a), b), c)** in bold at its top-left, followed by the one-line
    panel caption (taken from the 85a caption list — never hand-typed);
  * nothing is downscaled below the width fit; a per-figure scale factor is reported;
  * `81a_evidence_figure` is retired (superseded by main Figure 2) — it is not composed.

Env : /home/meng/envs/spatial/bin/python (PyMuPDF).
"""
from __future__ import annotations

import ast
import os
import shutil
import sys

import pymupdf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE  # noqa: E402

NPJ = f"{BASE}/npj_digital_medicine_manuscript"
PLOTS = f"{NPJ}/npj_plots"
OUT = f"{NPJ}/2026.12.22_manuscript/figures"
ARIAL = "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"
ARIAL_B = "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"

# ---------------------------------------------------------------- main figures (copied)
MAIN = [
    (1, "82a_fig1_problem_cohorts_zeroshot", "problem_and_zero_shot"),
    (2, "82b_fig2_fixed_recipe", "fixed_recipe"),
    (3, "82c_fig3_remedy_ladder_uda", "remedy_ladder_uda"),
    (4, "82d_fig4_what_the_readout_is", "what_the_readout_is"),
    (5, "82e_fig5_scope", "scope"),
    (6, "82f_fig6_clinical_endpoint", "clinical_endpoint"),
]

# ---------------------------------------------------------------- combined supplementary
# (label, title, [source stems]) — the UNIQUE diagnostics only (2026-12-22 duplication audit:
# the 23 diagnostics that re-plot main-figure data were pruned); `81a_evidence_figure` retired.
GROUPS = [
    ("S1", "Readout and baseline controls",
     ["56f_phikon_probe", "56c_baseline", "56e_stainnorm", "56g_colour_redundancy",
      "57c_gse250138_zeroshot", "61c_gse304669_transfer", "57d_resolution_matched",
      "58a_cohort_adaptation", "58b_gse250138_stainnorm"]),
    ("S2", "Alternative transfer variants and the UDA search detail",
     ["65a_phikon2_transfer", "64d_consensus_direction", "69a_combined_recipe",
      "73b_dan_robustness", "74b_dan_aug", "75b_dan_single_source", "75c_dan_aug_fraction"]),
    ("S3", "Calibration, failure analysis and label cost",
     ["84d_calibration", "84e_failure_analysis", "84f_label_cost"]),
    ("S4", "Second encoder and prospective extensions",
     ["86c_phikon2_fixed_recipe", "86e_phikon2_sweep", "91a_new_cohorts",
      "109e_gse333529_external_validation", "112d_gse226533_external_validation",
      "113a_gse333529_external_clinical"]),
]

W = 595.44                      # A4 width in pt (8.27 in)
MARGIN = 18.0
USABLE = W - 2 * MARGIN
GAP = 10.0
CAP_H = 16.0                    # height reserved for the panel label + one-line caption
LETTERS = "abcdefghijklmnop"


def captions():
    """stem -> one-line caption, read from the 85a builder (single source of truth)."""
    src = open(f"{NPJ}/npj_scripts/85a_build_supplementary.py", encoding="utf-8").read()
    FIGS = next(ast.literal_eval(n.value) for n in ast.parse(src).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FIGS")
    return {stem: cap for _, stem, cap in FIGS}


def compose(label, title, stems, caps):
    """One combined SI figure -> (doc, page_width_pt, page_height_pt, rows, scale_min)."""
    srcs = []
    for s in stems:
        path = f"{PLOTS}/{s}.pdf"
        assert os.path.exists(path), f"missing source figure: {path}"
        d = pymupdf.open(path)
        assert len(d) == 1, f"{s}: source has {len(d)} pages"
        srcs.append((s, d, d[0].rect.width, d[0].rect.height))

    # Widen a supplementary page when necessary to preserve the source's rendered font sizes.
    page_w = max(W, max(w for _, _, w, _ in srcs) + 2 * MARGIN)
    usable = page_w - 2 * MARGIN

    # ---- first pass: layout (scale each panel to the usable width, never upscale)
    y = MARGIN
    y += 16.0                                    # figure title line
    rows, scale_min = [], 1.0
    for i, (s, d, w, h) in enumerate(srcs):
        sc = min(1.0, usable / w)
        scale_min = min(scale_min, sc)
        rows.append((i, s, d, sc, w * sc, h * sc))
        y += CAP_H + h * sc + GAP
    H = y + MARGIN

    doc = pymupdf.open()
    page = doc.new_page(width=page_w, height=H)
    page.insert_text((MARGIN, MARGIN + 11), f"Supplementary Figure {label} | {title}",
                     fontsize=10, fontname="arialbd", fontfile=ARIAL_B)
    yy = MARGIN + 16.0 + 4
    for i, s, d, sc, w, h in rows:
        # panel letter (bold) + one-line caption (wrapped in the remaining width)
        page.insert_text((MARGIN, yy + 9.5), f"{LETTERS[i]})", fontsize=9,
                         fontname="arialbd", fontfile=ARIAL_B)
        rc = pymupdf.Rect(MARGIN + 18, yy + 0.5, page_w - MARGIN, yy + CAP_H - 1)
        body = caps.get(s, s)
        left = page.insert_textbox(rc, body, fontsize=7.5, fontname="arial", fontfile=ARIAL)
        if left < 0:                              # does not fit at 7.5 pt -> 6.5 pt
            n = page.insert_textbox(rc, body, fontsize=6.5, fontname="arial", fontfile=ARIAL)
            assert n >= 0, f"{s}: caption does not fit even at 6.5 pt"
        y0 = yy + CAP_H
        x0 = MARGIN
        page.show_pdf_page(pymupdf.Rect(x0, y0, x0 + w, y0 + h), d, 0)
        yy = y0 + h + GAP
        d.close()
    return doc, page_w, H, rows, scale_min


def main():
    os.makedirs(f"{OUT}/main", exist_ok=True)
    os.makedirs(f"{OUT}/supplementary", exist_ok=True)
    for f in os.listdir(f"{OUT}/supplementary"):          # clear a previous grouping
        if f.startswith("SupplementaryFigure_"):
            os.remove(os.path.join(f"{OUT}/supplementary", f))
    for f in os.listdir(OUT):                              # ... and a previous combined file
        if f.startswith("Combined_Supplementary_Figures_") and f.endswith(".pdf"):
            os.remove(os.path.join(OUT, f))
    caps = captions()

    # ---- main figures: copy the composed 82a-82f (vector PDF + 300-dpi JPEG)
    for num, stem, slug in MAIN:
        for ext in ("pdf", "jpeg"):
            src = f"{PLOTS}/{stem}.{ext}"
            assert os.path.exists(src), src
            shutil.copy2(src, f"{OUT}/main/Figure{num}_{slug}.{ext}")
        print(f"[main] Figure{num}_{slug}  <- {stem}")

    # ---- combined supplementary figures
    info, legends = [], []
    comp = pymupdf.open()
    for label, title, stems in GROUPS:
        doc, w, h, rows, sc = compose(label, title, stems, caps)
        fn = f"{OUT}/supplementary/SupplementaryFigure_{label}_{title.split(':')[0].split(',')[0]}"
        fn = fn.replace(" ", "_").replace("(", "").replace(")", "")
        doc.save(f"{fn}.pdf", garbage=3, deflate=True)
        pix = doc[0].get_pixmap(dpi=300)
        pix.save(f"{fn}.jpeg")
        comp.insert_pdf(doc)
        info.append((label, title, w / 72, h / 72, len(stems), sc, fn))
        legend_bits = [f"({LETTERS[i]}) {caps[s]}" for i, s in enumerate(stems)]
        legends.append((label, title, stems, legend_bits))
        print(f"[SI {label}] {len(stems)} panels, page {w / 72:.2f} x {h / 72:.2f} in, "
              f"min scale {sc:.2f} -> {os.path.basename(fn)}.pdf")
        doc.close()
    comp.set_metadata({"title": f"Combined supplementary figures S1-S{len(GROUPS)} (npj DM)",
                       "author": "histology-AI arm"})
    compname = f"Combined_Supplementary_Figures_S1-S{len(GROUPS)}.pdf"
    comp.save(f"{OUT}/{compname}", garbage=3, deflate=True)
    comp.close()

    write_readme(info, legends, caps)
    print(f"[out] {OUT}")


def write_readme(info, legends, caps):
    lines = ["# npj Digital Medicine — manuscript figures (2026-12-22)", "",
             "Built by `npj_scripts/93a_compose_manuscript_figures.py` "
             "(env: `/home/meng/envs/spatial/bin/python`, PyMuPDF). All figures are vector PDFs "
             "with a 300-dpi JPEG preview.", "",
             "## Main figures (combined) — `main/` — copied from the composed `82a`–`82f`", "",
             "| fig | file | source script |", "|---|---|---|"]
    for num, stem, slug in MAIN:
        lines.append(f"| Figure {num} | `main/Figure{num}_{slug}.pdf` (+`.jpeg`) | `{stem}` |")
    lines += ["", "## Combined supplementary figures — `supplementary/`", "",
              "Each is ONE page composed from the SOURCE VECTOR PDFs of the analysis diagnostics "
              "(PyMuPDF `show_pdf_page`, never rasterised); page width starts at A4 (8.27 in) and "
              "widens when needed to preserve ≥5-pt source text; height fits the content; panel letters a), b), c) are added at the top-left of each "
              "panel with its one-line caption.", "",
              "| new SI | title | panels | file | page (in) | panel scale |", "|---|---|---:|---|---|---|"]
    for label, title, w, h, n, sc, fn in info:
        lines.append(f"| {label} | {title} | {n} | `supplementary/{os.path.basename(fn)}.pdf` | "
                     f"{w:.1f} x {h:.1f} | {sc:.2f} |")
    lines += ["", "## Panel map (new S-figure panel -> source diagnostic)", ""]
    for label, title, stems, _ in legends:
        lines.append(f"- **{label} — {title}**: " +
                     "; ".join(f"{LETTERS[i]}) `{s}`" for i, s in enumerate(stems)))
    lines += ["", "## Retired / not included", "",
              "- `81a_evidence_figure` — retired (superseded by main Figure 2).",
              "- `77d_gse307817_validation`, `86f_kpmp_clinical_endpoint` — never in the SI; "
              "their content sits inside main Figures 2 and 6 (per-seed detail is in `77e`).",
              "- the Supplementary Data tables are not figures: `npj_submission/supplementary_tables/` "
              "(numbered **Supplementary Data** per the journal's SI rule).", "",
              "## Notes", "",
              "- the source diagnostics keep their own internal sub-panel letters; the combined "
              "figure adds the outer a), b), c) letters and the one-line panel caption;",
              "- each combined figure carries a draft legend in "
              "`LEGENDS_combined_supplementary_figures.md` (title + per-panel line, ≤350 words);",
              "the combined file (convenience copy; the journal SI will also carry the index pages).", ""]
    open(f"{OUT}/README_figures.md", "w").write("\n".join(lines) + "\n")

    leg = ["# Legends — combined supplementary figures (draft, 2026-12-22)", ""]
    for label, title, stems, bits in legends:
        leg += [f"**Supplementary Figure {label} | {title}.** " +
                " ".join(bits), "",
                f"*(panels: {len(stems)}; {sum(len(b.split()) for b in bits)} words — limit 350)*", ""]
    open(f"{OUT}/LEGENDS_combined_supplementary_figures.md", "w").write("\n".join(leg) + "\n")


if __name__ == "__main__":
    main()
