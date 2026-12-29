"""figure_style.py — one place for the headless / vector-PDF figure contract.

Importing this module applies the project's figure contract before any pyplot figure is created:

  * headless Agg backend (a batch script must never depend on a display);
  * ``pdf.fonttype = 42`` / ``ps.fonttype = 42`` — text embedded as **TrueType**, which is what
    journals require for vector figures (matplotlib's default Type-3 is rejected by many submission
    systems);
  * no grid lines (standing personal preference — legacy scripts also do this per-axes);
  * white figure background, so a preview never renders black in a viewer;
  * **Arial everywhere** (journal requirement: Arial / Helvetica), including mathtext — the
    mathtext custom fontset maps every math glyph to Arial, so no DejaVu Sans (Oblique) is
    embedded when a label carries a subscript, a superscript or a Greek letter.

Deliberately **appearance-neutral**: font families, font sizes, line widths and figure dimensions stay
with each script, so importing this cannot change what a figure looks like — only how its text is
encoded in the PDF.

Usage (side-effect import, one line per plotting script):

    import figure_style  # noqa: F401 - headless vector-PDF style (fonttype 42, no grid)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow use("Agg"))

plt.rcParams.update({
    "pdf.fonttype": 42,          # embed TrueType, never Type-3
    "ps.fonttype": 42,
    "axes.grid": False,          # standing preference: no grid lines
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    # journal font: Arial for text AND for mathtext (no DejaVu Sans / -Oblique left in any PDF)
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.default": "regular",
})

COHORT_LABELS = {
    "GSE250138": "ANCA",
    "GSE304669": "Transplant",
    "GSE307817": "External-1",
    "GSE317226": "T2D-HD",
    "GSE206306": "Papilla",
    "GSE300895": "NS-HD",
    "GSE211785": "FFPE",
    "GSE_raw": "ANCA_raw",
    "GSE_reinhard": "ANCA_reinhard",
    "GSE2": "ANCA",
    "GSE3": "Transplant",
}


def relabel_cohorts(fig):
    import re

    fig.canvas.draw()
    pattern = re.compile(r"\b(?:" + "|".join(sorted(COHORT_LABELS, key=len, reverse=True)) + r")\b")
    def replace(text):
        current = text.get_text()
        updated = pattern.sub(lambda match: COHORT_LABELS[match.group(0)], current)
        if updated != current:
            text.set_text(updated)

    for text in fig.findobj(matplotlib.text.Text):
        replace(text)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = [tick.get_text() for tick in axis.get_ticklabels()]
            updated = [pattern.sub(lambda match: COHORT_LABELS[match.group(0)], label)
                       for label in labels]
            if updated != labels:
                axis.set_ticklabels(updated)
