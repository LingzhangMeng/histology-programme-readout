"""config.py — paths and parameters for the npj Digital Medicine histology-AI arm.

This is the config for the **56 histology-AI scripts (`56a` … `81a`)** that now live in
``npj_digital_medicine_manuscript/npj_scripts/``.  It is a sibling of the Paper-1
``script_Python/config.py`` and keeps the same parameter names, so the scripts need no
other change.

Layout resolved from THIS file (``…/Paper_1/npj_digital_medicine_manuscript/npj_scripts/config.py``)::

    ROOT        Paper_1/                          (the git repo)
    NPJ         Paper_1/npj_digital_medicine_manuscript/
    NPJ_SCRIPTS …/npj_scripts/    the 56 scripts
    NPJ_TABLES  …/npj_tables/     OUT_T — every 56a…81a table
    NPJ_PLOTS   …/npj_plots/      OUT_P — every 56a…81a figure (PDF + JPEG)
    NPJ_OBJ     …/npj_obj/        OBJ   — generated arrays: feats/ + tiles*/ per cohort
    NPJ_DOCS    …/npj_docs/       the AI-paper documents (PLAN / STATUS / REVIEW / PROVISIONING)
    DATASET     ../0_Dataset/     DATA  — raw inputs (GEO/Visium files, histology .tif), NOT moved

Paper-1 outputs the AI arm reads — ``31c_conserved_program.csv`` (the 760-gene programme) and
``49e_kpmp_spatial_samples.csv`` — stay in ``Paper_1/Tables/`` and are reached as
``f"{BASE}/Tables/<name>"`` (BASE is still the Paper_1 root).

Override the roots when needed::

    PAPER1_ROOT=/some/other/Paper_1 PAPER1_DATASET=/some/other/0_Dataset python 56a_kpmp_spot_scores.py
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
# npj_scripts/config.py -> parents[0]=npj_scripts, [1]=npj_digital_medicine_manuscript, [2]=Paper_1
_here = Path(__file__).resolve()
# working copy:  Paper_1/npj_digital_medicine_manuscript/npj_scripts/config.py
# public repo :  <repo>/npj_scripts/config.py  (repo root holds npj_scripts/, Tables/, docs/)
_default = _here.parents[2] if (_here.parents[2] / "npj_digital_medicine_manuscript").is_dir() else _here.parents[1]
ROOT = Path(os.environ.get("PAPER1_ROOT", _default)).resolve()

NPJ = ROOT / "npj_digital_medicine_manuscript" if (ROOT / "npj_digital_medicine_manuscript").is_dir() else ROOT

NPJ_SCRIPTS = NPJ / "npj_scripts"

NPJ_TABLES = NPJ / "npj_tables"

NPJ_PLOTS = NPJ / "npj_plots"

NPJ_OBJ = NPJ / "npj_obj"

NPJ_DOCS = NPJ / "npj_docs"

DATASET = Path(os.environ.get("PAPER1_DATASET", ROOT.parent / "0_Dataset")).resolve()

# Paper-1 (biology) outputs — read-only for the AI arm
P1_TABLES = ROOT / "Tables"

P1_PLOTS = ROOT / "Plots"

P1_DOCS = ROOT / "Docs"

GPL_ANNOT = DATASET / "GPL_annot"

# str aliases used by the scripts
BASE = str(ROOT)  # Paper_1 root — `f"{BASE}/Tables"` is the Paper-1 table dir

DATA = str(DATASET)  # raw inputs (0_Dataset)

OBJ = str(NPJ_OBJ)  # generated arrays (npj_obj/<cohort>/{feats,tiles*})

LUPUS = str(ROOT.parent)

OUT_T = str(NPJ_TABLES)

OUT_P = str(NPJ_PLOTS)

OUT_D = str(NPJ_DOCS)

# ----------------------------------------------------------------- parameters
# identical values to script_Python/config.py so the two arms share one definition
SEED = 0  # every randomised estimator seeds from here (determinism)

MAXRANK = 1500  # UCell rank cap (UCell default); the maxU bound is k*MAXRANK

UCELL_CHUNK = 4000  # cells per scoring chunk (memory, not statistics)

MIN_GENES = 200  # minimum genes detected per cell

MIN_COUNTS = 500  # minimum UMI counts per cell

MAX_GENES = 5000  # upper gene cut (doublet / ambient-RNA guard)

MITO_MAX = 20.0  # % mitochondrial cut

MIN_CELLS = 3  # minimum cells per gene

SCRUBLET_CAP = 10000  # cells/sample subsampled for the doublet simulation (speed)

HVG_MOUSE = 2000  # highly-variable genes for the mouse-arm PCA/Harmony graph

KNN_K_COSMX = 15  # CosMx: sub-cellular resolution, dense cells -> 15-NN

KNN_K_VISIUM = 6  # Visium: 55-um hex lattice -> 6 first-ring neighbours

N_PERM_MORAN = 5000  # spatial autocorrelation / neighbourhood nulls -> p-floor 2e-4

N_PERM_LABEL = 5000  # label-permutation AUC / association nulls -> p-floor 2e-4

N_PERM_GENE = 10000  # gene-level null with full FDR recompute -> p-floor 1e-4

N_PERM_SMALL = 1000  # generic default for cheap secondary nulls -> p-floor 1e-3


def rel(*parts: object) -> str:
    """Join parts under ROOT (convenience for scripts)."""
    return str(ROOT.joinpath(*[str(p) for p in parts]))


if __name__ == "__main__":  # manual smoke check
    print(f"ROOT    = {ROOT}")
    print(f"NPJ     = {NPJ}")
    print(f"OUT_T   = {OUT_T}  (exists={Path(OUT_T).is_dir()})")
    print(f"OUT_P   = {OUT_P}  (exists={Path(OUT_P).is_dir()})")
    print(f"OBJ     = {OBJ}  (exists={Path(OBJ).is_dir()})")
    print(f"DATA    = {DATA}  (exists={Path(DATA).is_dir()})")
    print(f"P1 tables = {P1_TABLES}  (exists={P1_TABLES.is_dir()})")
