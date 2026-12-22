#!/usr/bin/env python3
"""
85a_build_supplementary.py — assemble the Supplementary Information PDF for the npj Digital
Medicine submission.

Composition rule (standing project rule): the supplementary figure pages are composed from the
SOURCE VECTOR PDFs of the per-analysis diagnostics (PyMuPDF `show_pdf_page`), never re-rasterised.
Each page carries a short caption line at the top. A cover page lists every supplementary figure
and every supplementary table with its source file.

Outputs (prefix 85a_):
  npj_plots/85a_supplementary_information.pdf
Env : /home/meng/envs/spatial/bin/python (PyMuPDF; matplotlib for the cover pages).
"""
from __future__ import annotations

import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})   # TrueType, never Type 3
import pymupdf  # noqa: E402

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
OUT_P = f"{BASE}/npj_digital_medicine_manuscript/npj_plots"
OUT = f"{OUT_P}/85a_supplementary_information.pdf"

# (label, plot stem, one-line caption — ASCII only for the PDF text layer)
FIGS = [
    ("S1", "56f_phikon_probe", "Foundation-model gate: Phikon vs a 27-number colour descriptor and ResNet-18 (KPMP)."),
    ("S2", "59b_haematoxylin_probe", "Colour-blind probe: haematoxylin variants and luminance vs the colour baselines."),
    ("S3", "70a_label_reliability", "Label reliability: split-half ceiling vs observed within-cohort correlation."),
    ("S4", "71a_occlusion", "Occlusion: where the model looks (centre/border, nuclei density)."),
    ("S5", "80a_dan_occlusion", "Occlusion of the adapted model vs the cohort's own model."),
    ("S6", "61d_cohort_gap_anatomy", "Cohort gap anatomy: shift, direction, transfer matrix."),
    ("S7", "62b_colourblind_transfer", "Colour-blind input does not rescue zero-shot transfer."),
    ("S8", "63a_clinical_endpoint", "Disease contrast at slide and donor level."),
    ("S9", "65a_phikon2_transfer", "Second foundation model (Phikon-v2): reshuffles but does not solve."),
    ("S10", "66a_stain_augmentation", "Stain augmentation of the source tiles."),
    ("S11", "67a_adaptation", "DANN adapter (gradient reversal)."),
    ("S12", "68a_nuclei_baseline", "Nuclei-morphology baseline (7 descriptors)."),
    ("S13", "69a_combined_recipe", "Combined recipe: pooling + augmentation + DANN."),
    ("S14", "72a_uda", "Unsupervised adaptation on the unlabelled target."),
    ("S15", "73a_uda_suite", "The standard UDA suite, method by method."),
    ("S16", "73b_dan_robustness", "DAN lambda and seed robustness."),
    ("S17", "74a_dan_lambda_rule", "Lambda rule: fixed lambda works; unsupervised selectors do not."),
    ("S18", "75a_dan_ensemble", "DAN ensembles over adapter variants."),
    ("S19", "76a_dan_variant_sweep", "Nine adapter variants at lambda = 1.0."),
    ("S20", "76b_dan_wide_confirm", "Wide-adapter confirmation across seeds and lambda."),
    ("S21", "77e_gse307817_robustness", "Validation robustness: per-seed spread and within-section shuffle null."),
    ("S22", "78b_claim_strength", "Bootstrap CIs, sign tests and paired comparisons."),
    ("S23", "81a_evidence_figure", "Earlier 4-panel evidence figure (superseded by Figure 2)."),
    ("S24", "60c_gse322686_crossspecies", "Mouse lymph node: cross-species transfer."),
    ("S25", "60d_gse322686_fewshot", "Mouse lymph node: few-shot curve."),
    ("S26", "79a_second_programme", "Second programme (11-gene immune): the recipe does not transfer."),
    ("S27", "57c_gse250138_zeroshot", "GSE250138 zero-shot and within-cohort references."),
    ("S28", "61c_gse304669_transfer", "GSE304669 zero-shot and within-cohort references."),
    ("S29", "56d_colour_diagnosis", "Colour diagnosis and stain normalisation baselines."),
    ("S30", "56e_stainnorm", "ResNet-18 on stain-normalised tiles and GLCM."),
    ("S31", "58a_cohort_adaptation", "Unsupervised adaptations (cohort-z, CORAL, slide-z) and few-shot."),
    ("S32", "64a_multicohort_transfer", "Multi-cohort pooling variants."),
    ("S33", "64d_consensus_direction", "Consensus-direction variants."),
    ("S34", "57d_resolution_matched", "Resolution-matched control (blur)."),
    ("S35", "56c_baseline", "Baselines: ResNet-18 vs colour descriptor."),
    ("S36", "56g_colour_redundancy", "Colour redundancy decomposition."),
    ("S37", "58b_gse250138_stainnorm", "Cross-cohort Reinhard stain normalisation."),
    ("S38", "74b_dan_aug", "DAN + stain-augmented source features."),
    ("S39", "75b_dan_single_source", "DAN with a single source cohort."),
    ("S40", "75c_dan_aug_fraction", "DAN with a partial augmentation mix."),
    ("S41", "86c_phikon2_fixed_recipe", "Second encoder (Phikon-v2) with the fixed recipe: 2/5 cohorts over the 0.35 bar."),
    ("S42", "86e_phikon2_sweep", "Phikon-v2 width x lambda sweep: the shortfall is the encoder, not a hyperparameter mismatch."),
    ("S43", "84d_calibration", "Calibration of the fixed recipe: per-spot and within-slide slope, intercept, R2."),
    ("S44", "84e_failure_analysis", "Slides below the 0.35 bar: covariate associations and the two headline slides."),
    ("S45", "84f_label_cost", "Label cost: the fixed recipe needs zero target labels; few-shot k adds little."),
    ("S46", "86g_mouse_fixed_recipe", "The fixed recipe on the mouse arm: label-free DAN reaches 0.162 vs 0.524 from one labelled section."),
    ("S47", "91a_new_cohorts", "Four further deposits: the fixed recipe clears the 0.35 bar in two of four; the failures differ (own ceiling 0.253 vs 0.645)."),
]

TABLES = [
    ("T1", "81a_master_results.csv", "Master results table (cohort x model: median, CI, sign p)"),
    ("T2", "78b_claim_strength.csv", "Bootstrap CI, quartiles, sign test per cohort"),
    ("T3", "84a_donor_level_inference.csv", "Donor-level medians, sign tests, bootstrap CI, ICC"),
    ("T4", "84a_donor_level_per_donor.csv", "Per-donor values"),
    ("T5", "84a_donor_level_paired_gse307817.csv", "Block-level paired zero-shot vs fixed recipe"),
    ("T6", "77e_gse307817_perseed.csv", "Per-seed metrics on the validation cohort"),
    ("T7", "77e_gse307817_robustness_summary.csv", "Shuffle null summary"),
    ("T8", "84b_gse317226_subset_validation.csv", "Visium HD overlap sensitivity"),
    ("T9", "83e_gse317226_validation_summary.csv", "Fifth-cohort validation summary"),
    ("T10", "59b_haematoxylin_summary.csv", "Colour-blind probe summary"),
    ("T11", "70a_label_reliability_summary.csv", "Label reliability summary"),
    ("T12", "76a_dan_variant_sweep.csv", "Nine adapter variants x three cohorts"),
    ("T13", "76b_dan_wide_confirm_summary.csv", "Width/lambda confirmation"),
    ("T14", "73a_uda_suite_summary.csv", "Standard UDA suite"),
    ("T15", "60c_gse322686_crossspecies_summary.csv", "Mouse cross-species summary"),
    ("T16", "60d_gse322686_fewshot.csv", "Mouse few-shot curve"),
    ("T17", "63a_disease_contrast_molecular_vs_predicted.csv", "Disease contrasts"),
    ("T18", "79a_second_programme_summary.csv", "Second programme"),
    ("T19", "84c_draft_number_check.csv", "Draft number check (every quoted number traced to a table)"),
    ("T20", "56a_kpmp_spot_summary.csv", "KPMP per-slide sample summary"),
    ("T21", "86c_phikon2_fixed_recipe_summary.csv", "Phikon-v2 fixed recipe: cohort summary"),
    ("T22", "86d_phikon2_sweep_summary.csv", "Phikon-v2 width x lambda sweep summary"),
    ("T23", "84d_calibration_summary.csv", "Calibration of the fixed recipe, per cohort"),
    ("T24", "84e_failure_covariate_association.csv", "What predicts per-slide performance"),
    ("T25", "84f_label_cost.csv", "Label-cost curve (zero labels vs k target donors)"),
    ("T26", "86f_kpmp_clinical_association.csv", "Participant-level clinical associations (Figure 6)"),
    ("T27", "86g_mouse_fixed_recipe_summary.csv", "Mouse arm under the fixed recipe"),
    ("T28", "90b_new_cohort_validation_summary.csv", "Four new cohorts: zero-shot, fixed recipe and own ceiling"),
    ("T29", "90b_new_cohort_validation_persample.csv", "Four new cohorts: per-sample Spearman"),
    ("T30", "84a_new_cohort_donor_structure.csv", "Four new cohorts: units, donors, donor nesting"),
]


ARIAL = "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"


def _text_page(path, title, lines, width=8.27, height=11.69):
    """Render a simple A4 text page with matplotlib (vector text, TrueType embedded)."""
    plt.rcParams["font.family"] = "Arial"
    fig = plt.figure(figsize=(width, height))
    fig.text(0.06, 0.965, title, fontsize=13, fontweight="bold", va="top")
    body = "\n".join(lines)
    fig.text(0.06, 0.93, body, fontsize=7.4, va="top", family="monospace", linespacing=1.45)
    fig.savefig(path)
    plt.close(fig)


def main():
    cover = os.path.join(tempfile.gettempdir(), "85a_cover.pdf")
    tpage = os.path.join(tempfile.gettempdir(), "85a_tables.pdf")
    fig_lines = [f"{lab:4s} {stem:34s} {cap}" for lab, stem, cap in FIGS]
    _text_page(cover, "Supplementary Information", [
        "A histology foundation model reads a conserved kidney-injury programme across cohorts",
        "only after domain adaptation",
        "",
        "Supplementary Figures (source: npj_plots/<stem>.pdf  ->  Supplementary Figure <lab>)",
        "",
        *fig_lines,
    ])
    tab_lines = [f"{lab:4s} {fn:46s} {desc}" for lab, fn, desc in TABLES]
    _text_page(tpage, "Supplementary Tables (files: npj_tables/)", tab_lines)

    doc = pymupdf.open()
    for p in (cover, tpage):
        doc.insert_pdf(pymupdf.open(p))

    n_pages = 0
    for lab, stem, cap in FIGS:
        src = f"{OUT_P}/{stem}.pdf"
        if not os.path.exists(src):
            print(f"[warn] missing {src} -> skipped")
            continue
        sdoc = pymupdf.open(src)
        for pno in range(len(sdoc)):
            r = sdoc[pno].rect
            page = doc.new_page(width=r.width, height=r.height + 22)
            page.show_pdf_page(pymupdf.Rect(0, 22, r.width, r.height + 22), sdoc, pno)
            page.insert_text((10, 14), f"Supplementary Figure {lab}  |  {cap}"[:150],
                             fontsize=8.5, fontname="arial", fontfile=ARIAL)
            n_pages += 1
        sdoc.close()

    doc.set_metadata({"title": "Supplementary Information - npj Digital Medicine submission",
                      "author": "histology-AI arm"})
    doc.save(OUT, garbage=3, deflate=True)
    doc.close()
    print(f"[saved] {OUT}  ({n_pages} figure pages + 2 index pages, "
          f"{os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
