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
