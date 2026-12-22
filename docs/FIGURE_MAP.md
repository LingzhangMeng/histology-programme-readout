# Main figures — npj Digital Medicine histology-AI arm

**Status:** composed 2026-12-20 (`82a`–`82e`), F6 added 2026-12-21 (`82f`). Every panel reads
**only** `npj_tables/*.csv`; no number in a plotting script is a measurement. All six are
**double-column 7.2 in** wide,
vector PDF + 300-dpi JPEG, Arial, no grid, colours from
`~/.reasonix/assets/color-panels` (`CP["jama"]` per cohort, `CP["science"]` per model family).

| fig | script | plot stem | panels | source tables |
|---|---|---|---|---|
| F1 | `npj_scripts/82a_fig1_problem_cohorts_zeroshot.py` | `npj_plots/82a_fig1_problem_cohorts_zeroshot.{pdf,jpeg}` | a–f | see §F1 |
| F2 | `npj_scripts/82b_fig2_fixed_recipe.py` | `npj_plots/82b_fig2_fixed_recipe.{pdf,jpeg}` | a–e | see §F2 |
| F3 | `npj_scripts/82c_fig3_remedy_ladder_uda.py` | `npj_plots/82c_fig3_remedy_ladder_uda.{pdf,jpeg}` | a–d | see §F3 |
| F4 | `npj_scripts/82d_fig4_what_the_readout_is.py` | `npj_plots/82d_fig4_what_the_readout_is.{pdf,jpeg}` | a–d | see §F4 |
| F5 | `npj_scripts/82e_fig5_scope.py` | `npj_plots/82e_fig5_scope.{pdf,jpeg}` | a–d | see §F5 |
| F6 | `npj_scripts/82f_fig6_clinical_endpoint.py` | `npj_plots/82f_fig6_clinical_endpoint.{pdf,jpeg}` | a–c | see §F6 |

Shared layout code: `npj_scripts/fig_common.py` (Arial, 7.2-in guard, cohort/model colours,
panel letters, the 0.35 pass bar, and `qa()` — the mechanical layout check run on every save).
`npj_scripts/figure_style.py` was copied from `../script_Python/` because
`import figure_style` failed from `npj_scripts/` (the module only existed in the Paper-1 tree).

---

## F1 — the problem, the cohorts, the zero-shot gap

| panel | what it shows | table(s) |
|---|---|---|
| a | study schematic: routine H&E tile → frozen Phikon → DAN adapter → per-spot UCell score; five cohorts as evenly spaced labels (name · slides · spots · role) | `56a_kpmp_spot_summary`, `57a_gse250138_sample_summary`, `61a_gse304669_sample_summary`, `77a_gse307817_sample_summary`, `60a_gse322686_sample_summary`, `61b_…_tile_index`, `77b_…_tile_index` |
| b | cohort map: spots per cohort + slides and programme-gene coverage (`n_up+n_down` / 760) | same five sample summaries |
| c | zero-shot transfer matrix, per-sample Spearman, 3 × 3; **the diagonal is the within-cohort ceiling, not a transfer number** | `61d_transfer_matrix` |
| d | embedding shift vs its matched-size null (log axis); colour \|Δ\| per slide and colour cohort AUC printed on each bar | `61d_cohort_shift_summary` |
| e | direction agreement cos(w_KPMP, w_cohort) in the **standardised** space, with the KPMP split-half reference 0.166 | `61d_cohort_shift_summary` |
| f | colour-blind input does not rescue zero-shot transfer: raw / haematoxylin H / per-cohort H / luminance | `62b_colourblind_transfer_summary` |

**Draft caption.** **Figure 1 | A histology foundation model reads a conserved kidney-injury
programme, but does not transfer between cohorts.** (a) A 224-px H&E tile (143.6 µm field) is
embedded with the frozen pathology foundation model Phikon; a domain-adapter maps the embedding
to a per-spot score of the 760-gene conserved human–mouse injury programme (UCell). Cohorts:
KPMP (training, 23 slides / 22 donors / 25,851 spots), GSE250138 (23 / 22,715), GSE304669
(4 / 4,074), GSE307817 (12 sections / 5 blocks / 21,738, never used in development) and mouse
GSE322686 (4 sections / 12,192). (b) Spots and programme-gene coverage per cohort.
(c) Cross-cohort zero-shot transfer (per-sample Spearman); the diagonal gives the cohort's own
leave-one-donor-out ceiling (0.50 / 0.59 / 0.40) for reference — the off-diagonal values are the
transfer numbers, and none exceeds 0.20. (d) Cohort shift measured against a matched-size null
(126×, 58×, 79×), with the colour distance per slide (median |Δ| 0.94 / 1.39 / 2.59). (e) The
label-relevant direction does not transfer: cos(w_KPMP, w_cohort) in standardised space is
−0.017 / +0.022 / +0.004 against a KPMP split-half reference of 0.166. (f) Removing colour does
not repair transfer: the colour-blind arms stay below the pre-declared 0.35 bar in all three
cohorts (best 0.223). Dotted line: the pre-declared pass bar (0.35).

---

## F2 — one fixed recipe clears the bar in four cohorts

| panel | what it shows | table(s) |
|---|---|---|
| a | per-cohort median per-slide Spearman of the fixed recipe (DAN d=256, λ=1.0, 5-seed ensemble) with bootstrap 95 % CI and the within-cohort LODO ceiling (the zero-shot baseline is Fig. 1c, not re-plotted) | `81a_master_results`, `62b_colourblind_transfer_summary` (raw/LODO rows), `77d_gse307817_validation_summary` |
| b | the same per-slide distribution (dot strips, 62 slides in four cohorts), median line, n/N > 0 | `76b_dan_wide_per_slide`, `77d_gse307817_validation_persample` |
| c | GSE307817, never used in development: paired per-section zero-shot vs fixed recipe (Wilcoxon p from 78b) | `77d_…_persample`, `78b_paired_validation` |
| d | single seed (mean ± sd) vs the 5-seed ensemble per cohort | `76b_dan_wide_confirm_summary`, `77e_gse307817_perseed` |
| e | the fixed recipe and the zero-shot baseline against a within-section label-shuffle null (95th percentile) | `77e_gse307817_robustness_summary` |

**Draft caption.** **Figure 2 | One fixed recipe reads the programme across four cohorts.**
(a) Per-slide Spearman on each cohort (median, bootstrap 95 % CI): **0.378** KPMP,
**0.403** GSE250138, **0.358** GSE304669 and **0.598** GSE307817, against a KPMP-trained
zero-shot baseline (0.200 / −0.002 / 0.241) and the cohort's own leave-one-donor-out ceiling
(0.499 / 0.591 / 0.398 / 0.616). The recipe is fixed everywhere: pooled raw Phikon features →
DAN adapter (hidden 256, λ = 1.0, MK-MMD) → 5-seed prediction ensemble; no per-target tuning.
(b) The per-slide distribution (62 slides): 23/23, 23/23, 3/4 and 12/12 slides above zero.
(c) In GSE307817 — a cohort never used in development — every section improves over zero-shot
(median +0.291, paired Wilcoxon p = 4.9 × 10⁻⁴). (d) The 5-seed ensemble exceeds the mean
individual seed in every cohort. (e) Both models sit far above a within-section label-shuffle
null (95th percentile 0.013; empirical p = 0.005 at the 200-permutation floor). Dotted line:
0.35 pass bar. Note the CI of the per-slide median touches 0.35 for GSE250138 (0.339) and KPMP
(0.304): the claim is on the ensemble median, not a guaranteed per-slide floor.

---

## F3 — every cheap remedy tested, and the UDA search

| panel | what it shows | table(s) |
|---|---|---|
| a | **remedy ladder**: one row per remedy family, each row plotted at that family's **own best single setting** (most cohorts over the bar, then highest median); right column = n/N cohorts over 0.35; the zero-shot baseline (Fig. 1c), the standard UDA suite (panel b) and the fixed recipe (Fig. 2a) are NOT re-plotted | `64a_multicohort_transfer_summary` (pooling) · `64b_combat_transfer_summary` (ComBat) · `66a_stain_augmentation_summary` (stain augmentation) · `67a_adapter_summary` (DANN) · `68a_nuclei_baseline_summary` (nuclei morphology) · `72a_uda_summary` (UDA on the unlabeled target) · `75a_dan_ensemble_summary` (DAN ensembles) |
| b | the standard UDA suite, method by method (best source/λ per target) | `73a_uda_suite_summary` |
| c | nine adapter variants at λ = 1.0 — d=256 is the only variant over the bar in all three cohorts | `76a_dan_variant_sweep` |
| d | λ is fixed, not tuned: the 4-seed ensemble against λ for each cohort | `74a_dan_lambda_rule_summary` |

**Draft caption.** **Figure 3 | Every fixable nuisance is closed; a domain-adapter is the one
lever that clears the bar in every cohort.** (a) Each remedy family at its own best single
setting (best = most cohorts over 0.35, then highest median; the source table of each family is
listed in `FIGURES_NPJDM_MAIN.md`). Zero-shot 0.200/−0.002; pooling 0.246/0.282/0.121; ComBat
0.129/0.341/0.159; stain augmentation 0.275/0.121; DANN adapter 0.307/0.305/0.205; nuclei
morphology 0.390/0.001/0.242; UDA on the unlabeled target 0.341/0.103; the standard UDA suite
0.302/0.339/0.370; DAN + stain-augmentation ensemble 0.388/0.396/0.229. Only the final row —
the fixed recipe (0.378 / 0.403 / 0.358) — clears the bar in all three development cohorts.
(b) Method by method, DAN/MMD is the only member of the standard UDA suite that approaches the
bar. (c) Of nine adapter variants at λ = 1.0 only the wide adapter (d = 256) is over the bar in
all three cohorts. (d) λ = 1.0 is used for every cohort; no unsupervised λ selector ranked λ
correctly. Dotted line: 0.35 pass bar.

---

## F4 — what the readout is

| panel | what it shows | table(s) |
|---|---|---|
| a | colour-blind probe (KPMP, n = 22 donors): raw RGB vs luminance vs haematoxylin H variants vs the 27-number colour descriptor and a 9-number nuclei descriptor | `59b_haematoxylin_summary`, `56d_colour_diagnosis_summary` |
| b | the same arms paired per donor against the two colour baselines (median Δ, stars = Wilcoxon p) | `59b_haematoxylin_paired` |
| c | occlusion: centre/border importance ratio per cohort; ρ with nuclei density; importance-map similarity of the adapted and zero-shot models with the cohort's own model | `71a_occlusion_summary`, `80a_dan_occlusion_similarity` |
| d | split-half label reliability ceiling √rel vs the observed within-cohort ρ (percentage = observed/ceiling) | `70a_label_reliability_summary` |

**Draft caption.** **Figure 4 | The readout is partly nuclear morphology, partly stain.**
(a) Colour-blind input keeps most of the signal — luminance 0.409, haematoxylin variants
0.336–0.362 against 0.499 for the raw tile — but never beats the 27-number colour descriptor
(0.387); the descriptor baselines are the honest comparison. (b) Paired per-donor differences:
the Reinhard-haematoxylin arm beats the stain-normalised colour baseline (+0.075, p = 0.011)
yet loses to the raw colour descriptor (−0.067, p = 0.030); the haematoxylin-only arm ties raw
colour (−0.005, p = 0.75). (c) Occlusion is not centre-focused (centre/border 0.79–0.93) and not
nuclei-density driven (ρ −0.46 / +0.08 / +0.22); the adapted model's importance map agrees with
the cohort's own model at 0.90 (zero-shot 0.92, adapted vs zero-shot 0.78). (d) The
within-cohort ceiling is set by the model, not by label noise: split-half reliability gives
√rel = 0.915 / 0.970 / 0.959 while the observed ρ is 55 % / 61 % / 42 % of it.

---

## F5 — how far the result reaches

| panel | what it shows | table(s) |
|---|---|---|
| a | a second, 11-gene immune programme under the identical protocol: zero-shot, fixed recipe, ceiling | `79a_second_programme_summary` |
| b | cross-species (mouse LN GSE322686): few-shot curve (median, min–max band) and the within-mouse LOSO reference | `60c_gse322686_crossspecies_summary`, `60d_gse322686_fewshot` |
| c | disease contrasts: AUC of the molecular vs the predicted score with permutation p | `63a_disease_contrast_molecular_vs_predicted` |
| d | slide-level molecular vs predicted score, coloured by disease group, with the within-group Spearman computed from the slide table | `63a_slide_level_scores` |

**Draft caption.** **Figure 5 | Scope: programme-specific, cross-species, and only partly
clinical.** (a) The recipe is specific to the conserved injury programme: a second 11-gene
immune programme fails under the identical protocol in all four cohorts (ceilings 0.15–0.37,
DAN does not clear the bar). (b) In mouse lymph node the human-trained model transfers at zero
(−0.014) while the within-mouse ceiling is 0.628; one labelled mouse section repairs it to
0.524. (c) Disease contrasts: KPMP DKD vs Reference AUC 0.879 predicted (0.900 at donor level),
permutation p = 0.0096 and 0.0063; the AKI vs Reference predicted AUC of 1.000 is a
**disease-class cue, not a faithful readout** (within-AKI ρ = 0.03); the GSE250138 ANCA contrast
is attenuated (0.683, p = 0.27). (d) Slide-level agreement within disease group: DKD ρ = +0.89,
ANCA +0.42, AKI +0.03, Reference −0.60.

---

## F6 — the participant-level clinical anchor (added 2026-12-21)

Script `82f_fig6_clinical_endpoint.py`; every number is read from `npj_tables`.

| panel | what it shows | table(s) |
|---|---|---|
| a | baseline eGFR vs the PREDICTED programme score, 15 KPMP donors (6 AKI, 9 DKD), with ρ, bootstrap 95 % CI and p from the association table | `86f_kpmp_clinical_donor_table`, `86f_kpmp_clinical_association` |
| b | the same donors, eGFR vs the MOLECULAR programme score | same |
| c | proteinuria bin (ordinal) vs the predicted score, 11 donors, with the bin means | same |

**Draft caption.** **Figure 6 | A participant-level clinical anchor for the predicted score.**
(a) Baseline eGFR versus the predicted programme score in the 15 KPMP donors that have an eGFR
(6 AKI, 9 DKD; the six healthy references have no eGFR in the open-access clinical table),
annotated with the two-sided Spearman ρ, the bootstrap 95 % CI and the p-value. (b) The same
donors, eGFR versus the molecular programme score the model is trained on. (c) Proteinuria
(mg/g creatinine, binned) versus the predicted score in the 11 donors with a value; the line
joins the bin means. All statistics come from the association table
`86f_kpmp_clinical_association.csv`, the donors from `86f_kpmp_clinical_donor_table.csv`.
Exploratory by construction: one baseline timepoint, two disease ontologies, 15 donors; the AKI
arm alone is null (n = 6, ρ = +0.26) and the predicted score separates DKD from AKI where the
molecular score does not.

**Source of the clinical variables:** the KPMP Atlas v2 open-access table (MIT repo
`KPMP-Scientific/KPMP-Atlas-v2`, pinned commit `bca48da6`, sha256 `b0b8d8df…`) — no DUA; audit
in `CLINICAL_ENDPOINT_PUBLIC_KPMP.md`. What the DUA would still add: reference-donor eGFR,
unbinned proteinuria, pathology severity scores.

---

## What is deliberately **not** in these figures

- **No per-donor/per-sample pooled ρ** is quoted as a result (pooled Spearman across slides is
  confounded; the within-sample shuffled control gave 0.237).
- **No raw-space weight cosine** (cos ±0.996 is a stain artefact) — F1e uses standardised space.
- **The transfer matrix diagonal (F1c) is the ceiling**, not a transfer number.
- **The AKI predicted AUC (F5c) is flagged as a class cue** in the caption and the panel is
  annotated with its permutation p only.
- **No new algorithm claim**: DAN is off-the-shelf; the contribution is the problem, the gap
  anatomy, the negative map and the validated fix.

## Known gaps / follow-ups

- The study schematic (F1a) is a matplotlib-drawn flow diagram — if the journal wants artwork,
  redraw it; the box text and the cohort numbers come from the same tables.
- `npj_plots/81a_evidence_figure.{pdf,jpeg}` (the earlier 4-panel evidence figure) is **11.6 in**
  wide and is superseded by F2; keep it as an internal record only.
- Panel titles are short internal labels (no "Figure 1a | …" prefix); the journal caption
  carries the panel letters.
- Fonts: Arial (available on the host as msttcorefonts). All five PDFs embed TrueType only
  (no Type-3), 300-dpi JPEGs, no gridlines.
