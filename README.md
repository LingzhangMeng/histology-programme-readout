# Histology programme readout — analysis package

Code, tables and figure scripts for predicting a **conserved kidney-injury gene programme from
routine H&E histology**.

The package asks one question: can a **frozen** histology foundation model (Phikon, no fine-tuning)
read a pre-declared, cross-species conserved 760-gene kidney-injury programme from H&E sections;
does that readout travel to a new cohort **without labels**; and, if it does not, which
interventions make it travel. It contains the complete pipeline — spot scoring, tile cutting,
embedding, ~20 baseline and adaptation experiments, a fixed domain-adaptation recipe, per-slide
and donor-level evaluation, calibration and failure analysis — over **10 public human spatial
transcriptomics datasets**, plus the derived tables and the figure scripts.

---

## Contents

```
npj_scripts/           the pipeline, in numbered order (see "Pipeline")
  config.py            paths + every parameter (seeds, UCell settings, permutation counts)
  fig_common.py        shared plotting helpers (Arial, no grid, 0.35 pass bar, panel letters)
  figure_style.py      headless / vector-PDF contract (TrueType embedding, Arial mathtext)
  geo_meta.py          GEO series-matrix reader
  color_panels.py      palette library used by the figures
Tables/
  31c_conserved_program.csv   the 760-gene programme (466 up / 294 down) — the prediction target
  31a_orthologs.tsv           human → mouse ortholog map (mouse cohorts)
supplementary_data/   54 human-only summary tables (CSV) + INDEX.md — per-section, donor/subject and prospective summaries
docs/FIGURE_MAP.md    every figure panel → the result table it plots
README.md  LICENSE  CITATION.cff  requirements.txt  .gitignore  ZENODO_UPLOAD.md
```

## Input data

All raw data are public on NCBI GEO and are **not** re-hosted here.

| accession | species | platform | role |
|---|---|---|---|
| GSE183456 (KPMP) | human | Visium | primary development cohort |
| GSE250138 | human | Visium | development cohort |
| GSE304669 | human | Visium | development cohort |
| GSE307817 | human | Visium | held-out validation cohort |
| GSE317226 | human | Visium HD | held-out validation, second platform |
| GSE206306 | human | Visium | further cohort (one capture unit pools two donor kidneys) |
| GSE300895 | human | Visium HD | further cohort |
| GSE211785 | human | Visium | independent boundary cohort (13 image-paired donors) |
| GSE333529 | human | Visium CytAssist | prospective four-donor lupus-nephritis evaluation |
| GSE226533 | human | Visium | prospective two-donor AKI evaluation |

The datasets supply a spatial transcriptomics matrix plus an H&E image per section; everything
else (scores, tiles, embeddings, predictions) is derived here.

## The label — the programme score

* **Genes**: `Tables/31c_conserved_program.csv` — the 760-gene programme, 466 up and 294 down.
* **Score**: the UCell signed score per spot (`MAXRANK = 1500`, random tie-breaking seeded at 0,
  the UCell maxU bound `n × MAXRANK`); per-spot score = up-score − down-score.
* **Depth**: removed with a slope-only correction on centred log counts (the score residual, mean
  preserved); the depth–score Spearman is reported per section.
* **Visium HD**: 8-µm bins are aggregated on a 7 × 7 grid (56 µm, the nearest integer grid to a
  55-µm Visium spot; 2-µm bins of GSE300895 on a 28 × 28 grid) — counts summed, the pseudo-spot
  centre taken as the mean bin centre, a pseudo-spot kept if its summed count ≥ 200.

## The readout

* **Tiles** — a 224-px H&E crop covering the same physical field for every spot
  (224 px × 0.641 µm/px = 143.6 µm), pixel size taken from the platform scale factors
  (`tissue_hires_scalef`, or `microns_per_pixel` for Visium HD), centred on the spot, resized
  bicubically. Per-section tile geometry is reported in the `*b`/`83c`/`89a` geometry tables.
* **Embedding** — frozen Phikon (ViT-B/16 iBOT, `owkin/phikon`), CLS token of the last hidden
  state, 768-d, ImageNet mean/std, batch 16, no fine-tuning.
* **Colour baseline** — a 27-number descriptor per tile (RGB mean and SD, 10th/50th/90th
  percentile of grey, mean |x| and |y| gradient, 16-bin grey histogram).
* **The fixed adaptation recipe** — (i) pool the raw Phikon features of the source cohorts;
  (ii) StandardScaler fitted on the source rows; (iii) a domain-adapter network
  `Linear(768→256) → ReLU → dropout 0.1 → Linear(256→256) → ReLU → Linear(256→1)`, trained with
  MSE on the z-scored source labels plus λ × MK-MMD between source and unlabelled target hidden
  features (RBF kernels σ ∈ {1, 2, 4, 8}, averaged), λ = 1.0, Adam lr 1e-3, weight decay 1e-4,
  30 epochs, batch 1024, seeds 0–4; (iv) predictions averaged over the five seeds. Source =
  KPMP + GSE250138 + GSE304669; **target labels are never used**.
* **Comparators** — zero-shot RidgeCV (α ∈ logspace(−1, 4, 11)) on raw Phikon features;
  within-cohort leave-one-donor-out ridge (an empirical reference); pooling across cohorts; ComBat on
  embeddings; stain augmentation; a DANN adapter; a nuclei-morphology baseline; unsupervised
  adaptation on the unlabelled target; the standard UDA suite (DAN, DeepCORAL, WDGRL, optimal
  transport); nine adapter variants and ensembles; a second foundation model (Phikon-v2); a
  second gene programme (an 11-gene immune signature).

## Metrics

* **Primary**: per-slide (per-section) Spearman correlation between the predicted and the
  molecular programme score; the cohort value is the **median over slides**.
* **Secondary**: pooled Spearman; AUC for top-quartile spots within a slide; between-sample
  correlation. Spot-level AUC is secondary because tiles overlap and spots are spatially
  autocorrelated.
* **Nesting**: slides are nested in donors, so the headline evidence is also derived at the donor
  level (a donor's value = the mean of its slides; donor medians, exact sign tests, a hierarchical
  bootstrap resampling donors then slides; the between-donor share of slide-level variance).
* **Pass bar**: 0.35, pre-declared, equal to 36–38 % of the count-thinning reference
  (split-half reliability, √rel).
* **Nulls**: within-section marginal label shuffle (200 permutations; not a spatial null); bootstrap
  CIs use 10,000 resamples of sections.

## Pipeline

Scripts are numbered in the order they were run. Every `NNx_name.py` writes
`npj_tables/NNx_*.csv` and/or `npj_plots/NNx_*.pdf` — outputs carry the generating script's
prefix, so any table or figure can be traced back to one script.

| stage | scripts | what it does |
|---|---|---|
| **1 · labels & spot scores** | `56a 57a 60a 61a 77a 83b 88a 88b 88c 88d 88e` | UCell signed programme score per spot (depth residual) |
| **2 · tiles & embeddings** | `56b 57b 59a 60b 61b 62a 77b 83c 89a` → `77c 83d 86b 90a` | 224-px tiles → frozen Phikon CLS (768-d) |
| **3 · the problem** | `56c–56g 57c 57d 58a 58b 59b 61c 61d 62b` | baselines (ResNet-18, colour, nuclei), zero-shot transfer, the cohort gap, colour-blind controls |
| **4 · remedies** | `64a–64d 65a 66a 67a 68a 69a 70a 71a 72a 73a 73b 74a 74b 75a 75b 75c 76a 76b` | every remedy family, the UDA suite, adapter variants, λ and seed robustness, label reliability, occlusion |
| **5 · the fixed recipe** | `77d 77e 78a 78b 79a 80a 81a 84a 84b 84c 84d 84e 84f` | the recipe, external validation, donor-level inference, calibration, failure analysis, label cost |
| **6 · scope** | `86b–86g 88d 88e 89a 90a 90b 91a` | second encoder (Phikon-v2), a second programme and later human cohorts |
| **7 · figures & tables** | `82a–82f 85a 92a 93a 94a 95a` | figure composition, supplementary assembly, reference formatting |
| **8 · independent extension** | `96a 96b 97a 98a–98d 100a 101a–101d 102a 102b` | GEO discovery/retrieval, development-only tuning, external validation and spatial/rank-aligned candidate evaluation |
| **9 · prospective and P0 integration** | `104a–126a` | feasibility, prospective LN/AKI evaluation, subject correction, clinical extension, cohort search, source integration, planning-only power analysis and metadata-only supplement gating |
| **number check** | `84c_draft_number_check.py` | checks 253 registered quantitative claims in both manuscript sources; direct prose and figure inspection remains separate |

## Quick start

```bash
pip install -r requirements.txt

# tell the config where your checkout and the raw data live
export PAPER1_ROOT=/path/to/this/repo
export PAPER1_DATASET=/path/to/0_Dataset     # GEO data: <accession>/tiles, <accession>/feats, ...

python npj_scripts/config.py                 # prints the resolved paths
python npj_scripts/56a_kpmp_spot_scores.py   # stage 1, KPMP
python npj_scripts/56b_kpmp_tiles.py         # stage 2
python npj_scripts/82b_fig2_fixed_recipe.py  # a figure, from tables only
```

Expected inputs under `PAPER1_DATASET`: the extracted GEO matrices and H&E images per accession;
the tile arrays (`tiles224_<section>.npy`) and, once computed, the feature arrays
(`phikon_raw.npy`, …) under `npj_obj/<cohort>/`. Outputs are written to `npj_tables/` and
`npj_plots/` next to the scripts.

## Requirements

Two environments were used:

* **analysis (CPU)** — Python 3.12: numpy 1.26.4, pandas 2.2.3, scipy 1.14.1,
  scikit-learn 1.5.2, matplotlib 3.9.2, scanpy 1.10.4, anndata 0.11.1, scikit-image 0.26.0,
  joblib 1.5.3, h5py 3.12.1, tifffile 2024.8.30, Pillow 12.3.0, neuroCombat 0.2.12
* **embeddings / adapters (GPU)** — Python 3.11: torch 2.14.0 (ROCm build on an AMD Radeon 8060S
  iGPU; a CUDA build works identically), torchvision 0.21.0, transformers 5.27.1, PyMuPDF 2.2

Pins are in `requirements.txt`. The scripts pick their device themselves; no CUDA-only code path.

## What is, and is not, in this repository

* **In**: all analysis code, the 760-gene programme and its ortholog map, the 54 human-only summary
  tables (`supplementary_data/`), the figure map.
* **For the separate Zenodo data/figure deposit** (built from the working copy, see
  `ZENODO_UPLOAD.md`): the full derived-table dump (316 files: per-spot scores, tile indices and
  geometry, every internal sweep, the master results table) and the figures (vector PDF +
  300-dpi JPEG). This deposit and its DOI are still pending.
* **Not deposited**: the frozen-embedding and tile arrays (`npj_obj/`, ≈ 45 GB). They are
  regenerated deterministically from the public GEO data by the `*b_*tiles`, `*c_*embeddings`
  and `90a` scripts (seed 0); plan for on the order of a day of GPU time on one workstation.

## Reproducibility notes

* Every randomised step is seeded (`SEED = 0`); the five-seed ensembles use seeds 0–4.
* Re-running the adapter scripts reproduces the on-disk numbers to the printed precision, with
  one known exception: the two floating-point-sensitive DAN sweeps (`69a`, `73b`) can move by
  ~0.05 between GPU runs. They are exploratory sweeps; no headline result depends on them.
* Figures are vector PDFs with a 300-dpi JPEG preview, Arial only (TrueType, no Type 3).
* All tables are plain CSV with a header row and one row per unit (spot, slide, donor, or
  dataset × model).

## License and contact

* Code: MIT (`LICENSE`). Derived tables: CC-BY 4.0.
* Code archive: [Zenodo concept DOI 10.5281/zenodo.25560752](https://doi.org/10.5281/zenodo.25560752);
  the archived release is [10.5281/zenodo.25560753](https://doi.org/10.5281/zenodo.25560753).
* Correspondence: Prof. Dr. rer. nat. Lingzhang Meng — Research Center for Medical Big Data and
  Artificial Intelligence, The People's Hospital of Guangxi Zhuang Autonomous Region (Guangxi
  Academy of Medical Sciences), Nanning, China — `lzmeng@gxams.org.cn` — ORCID 0009-0005-4155-192X
* Citation metadata: `CITATION.cff`.
