# Main figures — npj Digital Medicine histology-AI arm

**Status:** P0 evidence integration rebuilt and visually inspected on 2026-12-28. Every panel reads
`npj_tables/*.csv`; no plotted measurement is hard-coded. All six figures are 7.2 in wide, Arial,
vector PDF plus 300-dpi JPEG, with no grid. `fig_common.py` supplies the shared style, panel letters,
0.35 engineering threshold and mechanical `qa()` check.

| fig | script | panels | source tables |
|---|---|---|---|
| F1 | `npj_scripts/82a_fig1_problem_cohorts_zeroshot.py` | a–f | see below |
| F2 | `npj_scripts/82b_fig2_fixed_recipe.py` | a–f | see below |
| F3 | `npj_scripts/82c_fig3_remedy_ladder_uda.py` | a–d | see below |
| F4 | `npj_scripts/82d_fig4_what_the_readout_is.py` | a–d | see below |
| F5 | `npj_scripts/82e_fig5_scope.py` | a–c | see below |
| F6 | `npj_scripts/82f_fig6_clinical_endpoint.py` | a–c | see below |

## F1 — initial readout and zero-shot transfer

| panel | evidence | source |
|---|---|---|
| a | H&E tile → frozen Phikon → target-label-free transductive DAN adapter → UCell programme score | four human sample summaries; `61b`/`77b` tile indices |
| b | spots, sections and programme-gene coverage | four human sample summaries |
| c | initial 3 × 3 zero-shot matrix; diagonal values are empirical within-cohort references | `61d_transfer_matrix` |
| d | feature-marginal shift versus matched-size null; colour distance and cohort AUC | `61d_cohort_shift_summary` |
| e | fitted ridge-weight cosines in separately standardised and raw coordinates; split-half reference 0.166 | `61d_cohort_shift_summary` |
| f | colour-blind zero-shot controls | `62b_colourblind_transfer_summary` |

**Caption.** **Figure 1 | Initial cross-cohort transfer is weak despite within-cohort readout.** (a) A 224-px H&E tile (143.6 µm field) is embedded with frozen Phikon; a target-label-free transductive adapter maps the embedding to a per-spot score of the 760-gene conserved human–mouse injury programme (UCell). Human cohorts: KPMP (training, 23 slides / 22 donors / 25,851 spots), GSE250138 (23 slides / 22,715 spots), GSE304669 (4 slides / 4,074 spots) and GSE307817 (12 sections / 12 subjects on five physical slides / 21,738 spots, never used in development). (b) Spots and programme-gene coverage per cohort. (c) Cross-cohort zero-shot transfer (per-sample Spearman); diagonal values are within-cohort empirical references (0.50 / 0.59 / 0.40), and off-diagonal values are transfer results. (d) Feature-marginal shift against a matched-size null (126× and 58×), with colour distance per slide (median |Δ| 0.94 and 1.39). (e) Ridge-weight cosines in separately standardised coordinates (−0.017 and +0.022) and raw coordinates (−0.996 and +0.996); the KPMP standardised-space split-half reference is 0.166. The coordinate contrast precludes a directional-mechanism interpretation. (f) Colour-blind inputs do not repair initial zero-shot transfer in the three development cohorts (best 0.223). Dotted line: pre-declared 0.35 engineering threshold.

## F2 — fixed recipe and the stronger pooled-ridge comparator

| panel | evidence | source |
|---|---|---|
| a | fixed-recipe median and descriptive slide-bootstrap CI; within-cohort empirical reference | `81a_master_results`, `62b_colourblind_transfer_summary`, `77d_gse307817_validation_summary` |
| b | per-section distribution, median and n/N > 0 | `76b_dan_wide_per_slide`, `77d_gse307817_validation_persample` |
| c | paired GSE307817 subjects: fixed recipe versus source-matched pooled ridge; median Δ +0.0905 and subject inference | `77d_…_persample`, `117a_gse307817_inference_summary`; block sensitivity in `117a_gse307817_block_sensitivity` |
| d | individual-seed mean ± SD versus five-seed ensemble | `76b_dan_wide_confirm_summary`, `77e_gse307817_perseed` |
| e | marginal within-section label-shuffle sensitivity analysis | `77e_gse307817_robustness_summary` |
| f | Exploratory ten-cohort reference–DAN association; prospective GSE333529 and GSE226533 highlighted | `122a_feasibility_cohorts_subject_corrected`, `112e_prospective_feasibility_association` |

**Caption.** **Figure 2 | Fixed target-label-free adaptation and prospective feasibility.** (a) Per-section Spearman (median, descriptive slide-bootstrap 95 % CI): 0.378 KPMP, 0.403 GSE250138, 0.358 GSE304669 and 0.598 GSE307817, against within-cohort empirical references (0.499 / 0.591 / 0.398 / 0.616). The recipe is fixed everywhere: pooled raw Phikon features → DAN adapter (hidden 256, λ = 1.0, MK-MMD) → 5-seed prediction ensemble; target programme labels are unused, while unlabelled target features enter MMD. (b) Per-section distribution (62 sections): 23/23, 23/23, 3/4 and 12/12 above zero. (c) In GSE307817, all 12 publication-verified subjects improve over source-matched pooled ridge (median Δ +0.0905, exact one-sided sign p = 0.000244); five-slide sensitivity gives 5/5 positive blocks (median Δ +0.084, p = 0.03125). (d) The 5-seed ensemble exceeds the mean individual seed in every cohort. (e) Both models exceed the 95th percentile of a within-section marginal label shuffle (0.013; empirical p = 0.005 at the 200-permutation floor). This shuffle does not preserve spatial autocorrelation. Dotted line: 0.35 engineering threshold. The slide-bootstrap CIs include values below 0.35 for GSE250138 and KPMP and are descriptive rather than donor-independent uncertainty intervals. (f) Exploratory ten-cohort association between within-cohort empirical reference and fixed-DAN readout (Spearman ρ = 0.952, bootstrap 95 % CI 0.686–1.000). Stars mark the prospective GSE333529 high/high cohort and GSE226533 reference-high/DAN-low cohort. The quadrants contain seven high/high, two low/low and one discordant cohort; two of five required prospective cohorts are complete, so no confirmatory test is performed.

## F3 — remedy ladder and development search

| panel | evidence | source |
|---|---|---|
| a | one setting per remedy family, selected by cohorts over 0.35 then median | `64a`, `64b`, `66a`, `67a`, `68a`, `72a`, `75a` summary tables |
| b | standard UDA suite | `73a_uda_suite_summary` |
| c | initial nine adapter variants at λ = 1.0; d = 256 selected, with d = 512 confirmation reported in the legend | `76a_dan_variant_sweep`, `76b_dan_wide_confirm_summary` |
| d | λ robustness and selector analysis | `74a_dan_lambda_rule_summary` |

**Caption.** **Figure 3 | Adaptation outperforms simpler remedies in the development cohorts.** (a) Each remedy family at its own best single setting (most cohorts over 0.35, then highest median). Pooling 0.246/0.282/0.121; ComBat 0.129/0.341/0.159; stain augmentation 0.275/0.121; DANN adapter 0.307/0.305/0.205; nuclei morphology 0.390/0.001/0.242; unsupervised adaptation on the unlabelled target 0.341/0.103; DAN + stain-augmentation ensemble 0.388/0.396/0.229. The zero-shot baseline, standard UDA suite and fixed recipe are shown in Fig. 1c, panel b and Fig. 2a, respectively. (b) Within the standard UDA suite, DAN/MMD approaches the threshold most closely. (c) In the initial nine-variant sweep at λ = 1.0, d = 256 was the only variant over the bar in all three cohorts (0.376 / 0.413 / 0.393). A later confirmation showed that d = 512 also passed all three (0.373 / 0.396 / 0.376), so d = 256 is selected rather than uniquely successful. (d) λ = 1.0 is used for every cohort; no unsupervised λ selector ranked λ correctly. Dotted line: 0.35 engineering threshold.

## F4 — input ablations and count-thinning reference

| panel | evidence | source |
|---|---|---|
| a | raw Phikon, luminance and haematoxylin variants versus colour and nuclei descriptors | `59b_haematoxylin_summary`, `56d_colour_diagnosis_summary` |
| b | paired per-donor differences against colour baselines | `59b_haematoxylin_paired` |
| c | occlusion centre/border ratio, nuclei-density association and map similarity | `71a_occlusion_summary`, `80a_dan_occlusion_similarity` |
| d | count-thinning √split-half reliability versus observed within-cohort ρ | `70a_label_reliability_summary` |

**Caption.** **Figure 4 | The readout contains colour-associated and non-chromatic information.** (a) Colour-blind inputs retain signal: luminance 0.409 and haematoxylin variants 0.336–0.362 against 0.499 for raw Phikon and 0.387 for the 27-number colour descriptor. Luminance therefore exceeds the colour descriptor. (b) Paired per-donor differences: luminance exceeds raw colour (+0.042, p = 0.011); Reinhard-haematoxylin exceeds stain-normalised colour (+0.075, p = 0.011) but is below raw colour (−0.067, p = 0.030); the haematoxylin-only arm is similar to raw colour (−0.005, p = 0.75). These input ablations do not independently identify nuclear morphology. (c) Occlusion is not centre-focused (centre/border 0.79–0.93) and shows no consistent nuclei-density association (ρ −0.46 / +0.08 / +0.22); importance-map similarities are descriptive. (d) Count-thinning references (√split-half reliability 0.915 / 0.970 / 0.959) exceed observed within-cohort ρ (55 % / 61 % / 42 % of those values). Count thinning measures count-sampling reliability and does not partition the residual into model and biological label error.

## F5 — second label and disease groups

| panel | evidence | source |
|---|---|---|
| a | matched second-label control: pooled ridge, fixed recipe and within-cohort reference | `79a_second_programme_summary` |
| b | disease contrasts using within-cohort LODO ridge predictions | `63a_disease_contrast_molecular_vs_predicted` |
| c | slide-level molecular versus within-LODO predicted score by disease group | `63a_slide_level_scores` |

**Caption.** **Figure 5 | Scope across a second label and disease groups.** (a) Under matched source pools and donor keys, an 11-gene immune programme has low readout: pooled-ridge medians −0.004 / 0.070 / 0.101 / 0.238, fixed-recipe medians 0.131 / 0.171 / −0.131 / 0.236 and within-cohort references 0.282 / 0.366 / 0.149 / 0.302 for KPMP, GSE250138, GSE304669 and GSE307817. The low references preclude a general programme-specificity conclusion. (b) Disease contrasts use within-cohort leave-one-donor-out ridge predictions, distinct from the adapted predictor: KPMP DKD vs Reference AUC 0.879 (0.900 at donor level), permutation p = 0.0096 and 0.0063; AKI predicted AUC 1.000 is a disease-class cue (within-AKI ρ = 0.03); GSE250138 ANCA predicted AUC 0.683, p = 0.27. (c) Within-group slide-level agreement: DKD ρ = +0.89, ANCA +0.42, AKI +0.03, Reference −0.60.

## F6 — exploratory clinical associations

| panel | evidence | source |
|---|---|---|
| a | eGFR versus adapted predicted score in 15 KPMP donors, with ρ, bootstrap 95 % CI and p | `86f_kpmp_clinical_donor_table`, `86f_kpmp_clinical_association` |
| b | eGFR versus molecular score in the same donors; within-DKD comparator in the legend | same |
| c | ordinal proteinuria bin versus adapted predicted score in 11 donors | same |

**Caption.** **Figure 6 | Exploratory clinical associations of the adapted score.** (a) Baseline eGFR versus the target-label-free adapted programme score in 15 KPMP donors (6 AKI, 9 DKD), annotated with two-sided Spearman ρ, bootstrap 95 % CI and p-value. (b) eGFR versus the molecular programme score in the same donors. Within DKD, the molecular association (−0.7667, p = 0.0159) is stronger than the predicted association (−0.6333, p = 0.0671); AKI is null for prediction (n = 6, ρ = +0.26, p = 0.62). (c) Binned proteinuria versus predicted score in 11 donors; the line joins bin means. The pooled eGFR analysis mixes disease classes with different eGFR distributions. These are exploratory associations from one baseline timepoint, not validated triage or quantitative clinical use.

Clinical variables come from the KPMP Atlas v2 open-access table (MIT repository,
pinned commit `bca48da6`, sha256 `b0b8d8df…`); see `CLINICAL_ENDPOINT_PUBLIC_KPMP.md`.

## Interpretation boundaries

- The transfer-matrix diagonal is an empirical within-cohort reference, not a transfer result or true ceiling.
- Raw-space and separately standardised cosines are both displayed; neither establishes conditional shift.
- The within-section shuffle is a marginal sensitivity analysis, not a spatial null.
- The AKI predicted AUC is a disease-class cue.
- DAN is an established method; the contribution is the matched evaluation, incremental benefit and boundary map.
- Figure 5 uses within-LODO ridge predictions; Figure 6 uses target-label-free adapted predictions.
- `81a_evidence_figure` is superseded by Figure 2 and retained only as an internal record.
