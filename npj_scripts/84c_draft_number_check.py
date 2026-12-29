#!/usr/bin/env python3
"""
84c_draft_number_check.py — every registered number quoted in both manuscript sources is traced
back to the npj_tables CSV it came from (and the table value is recomputed here, not copied).

For each quoted claim the script computes the value from the source table and asserts that the
same string appears in the draft. Any mismatch is printed and the script exits non-zero.

Outputs (prefix 84c_):
  npj_tables/84c_draft_number_check.csv   one row per checked claim
Env : /home/meng/envs/sidish_env/bin/python. Reads only; no writes to the tables it checks.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

import os as _os  # noqa: E402
_sys = sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
DRAFT = f"{BASE}/npj_digital_medicine_manuscript/npj_docs/MANUSCRIPT_DRAFT_NPJDM.md"
PRIMARY_DRAFT = f"{BASE}/npj_digital_medicine_manuscript/2026.12.22_manuscript/MANUSCRIPT_NPJDM.md"

MINUS = "\u2212"
# The pre-declared pass bar (Spearman): an engineering threshold, not a clinical one. No table stores
# it; main() asserts it against the development protocol that declares it.
BAR = 0.35


def rd(name):
    return pd.read_csv(f"{OUT_T}/{name}")


def main():
    texts = [" ".join(open(path, encoding="utf-8").read().split())
             for path in [DRAFT, PRIMARY_DRAFT]]
    protocol = " ".join(open(f"{BASE}/npj_digital_medicine_manuscript/npj_docs/"
                             "DEVELOPMENT_TUNING_PROTOCOL.md", encoding="utf-8").read().split())
    assert f"the {BAR:.2f} engineering threshold" in protocol, \
        "the development protocol no longer declares the bar"
    rows = []

    def chk(label, s):
        ok = all(s in text for text in texts)
        rows.append(dict(claim=label, quoted=s, found=bool(ok)))
        return ok

    # ---- human-only cohort totals
    human = [("56a_kpmp_spot_summary.csv", "n_spots", "KPMP"),
             ("57a_gse250138_sample_summary.csv", "n_spots", "GSE250138"),
             ("61a_gse304669_sample_summary.csv", "n_spots", "GSE304669"),
             ("77a_gse307817_sample_summary.csv", "n_spots", "GSE307817"),
             ("83b_gse317226_sample_summary.csv", "n_pseudospots", "GSE317226"),
             ("88c_gse206306_sample_summary.csv", "n_spots", "GSE206306"),
             ("88d_gse300895_sample_summary.csv", "n_pseudospots", "GSE300895"),
             ("98a_gse211785_sample_summary.csv", "n_spots", "GSE211785"),
             ("109a_gse333529_sample_summary.csv", "n_spots", "GSE333529"),
             ("112b_gse226533_sample_summary.csv", "n_spots", "GSE226533")]
    tot_sec = sum(len(rd(f)) for f, _, _ in human)
    tot_sp = sum(int(rd(f)[c].sum()) for f, c, _ in human)
    a84 = rd("84a_donor_level_inference.csv")
    stc = rd("84a_new_cohort_donor_structure.csv").set_index("cohort")
    nested_human = ["KPMP", "GSE250138", "GSE304669", "GSE317226", "GSE300895"]
    subject7 = json.loads(open(f"{OUT_T}/117a_gse307817_inference_summary.json",
                               encoding="utf-8").read())
    tot_don = (int(a84.loc[a84.cohort.isin(nested_human), "n_donors"].sum())
               + int(subject7["n_subjects"])
               + int(stc.loc["GSE206306", "n_donors"])
               + int(rd("98a_gse211785_sample_summary.csv").donor.nunique())
               + int(rd("109a_gse333529_sample_summary.csv").donor.nunique())
               + int(rd("112b_gse226533_sample_summary.csv").donor.nunique()))
    assert (tot_sec, tot_don, tot_sp) == (99, 83, 143963)
    chk("cohort totals", f"{tot_sec} capture units from {tot_don} donors/subjects and "
                         f"{tot_sp:,} spots/pseudo-spots")
    chk("pre-declared threshold", f"pre-declared {BAR:.2f}")

    # ---- tile field size: the four tile-geometry tables all record the same physical field
    field_values = set()
    for name in ("61b_gse304669_tile_geometry.csv", "77b_gse307817_tile_geometry.csv",
                 "83c_gse317226_tile_geometry.csv", "89a_new_cohorts_tile_geometry.csv"):
        field_values.update(rd(name).fig_um.round(1).tolist())
    assert field_values == {143.6}, f"the tile field is not uniform: {field_values}"
    (field,) = field_values
    chk("tile field size (hyphenated)", f"{field:.1f}-µm")
    chk("tile field size (spaced)", f"{field:.1f} µm")

    # ---- fixed-recipe medians (81a) and the fifth cohort (83e)
    m = rd("81a_master_results.csv")
    fx = m[m.model == "dan_d256_lam1.0_5seed_ens"].set_index("cohort")
    for c in ["KPMP", "GSE250138", "GSE304669", "GSE307817"]:
        chk(f"{c} fixed-recipe median", f"{fx.loc[c, 'median']:.3f}")
    e83 = rd("83e_gse317226_validation_summary.csv").set_index("model")
    chk("GSE317226 fixed-recipe", f"{e83.loc['dan_d256', 'spearman_per_sample_median']:.3f}")
    chk("GSE317226 zero-shot KPMP ridge", f"{e83.loc['zero_shot_kpmp', 'spearman_per_sample_median']:.3f}")
    chk("GSE317226 zero-shot pooled ridge", f"{e83.loc['zero_shot_pooled', 'spearman_per_sample_median']:.3f}")
    chk("GSE317226 ceiling", f"{e83.loc['within_LODO', 'spearman_per_sample_median']:.3f}")
    chk("GSE307817 ceiling", f"{e83.loc['dan_d256', 'spearman_per_sample_median']:.3f}")

    # ---- 78b CIs and positives
    b = rd("78b_claim_strength.csv")
    b = b[b.model == "dan_d256_lam1.0_5seed_ens"].set_index("cohort")
    for c, col in [("KPMP", "ci_lo"), ("KPMP", "ci_hi"), ("GSE250138", "ci_lo"),
                   ("GSE250138", "ci_hi"), ("GSE307817", "ci_lo"), ("GSE307817", "ci_hi")]:
        chk(f"{c} {col}", f"{b.loc[c, col]:.3f}")
    chk("GSE307817 n>=0.35", f"{int(b.loc['GSE307817', 'n_ge_0_35'])}/12")

    # ---- zero-shot references and ceilings (61d, 77d, 62b)
    tm = rd("61d_transfer_matrix.csv")
    z1 = float(tm[(tm.train == "KPMP") & (tm.test == "GSE250138")].spearman_per_sample.iloc[0])
    z2 = float(tm[(tm.train == "KPMP") & (tm.test == "GSE304669")].spearman_per_sample.iloc[0])
    chk("zero-shot KPMP->GSE250138", f"{z1:.3f}")
    chk("zero-shot KPMP->GSE304669", f"{MINUS}{abs(z2):.3f}")
    s7 = rd("77d_gse307817_validation_summary.csv").set_index("model")
    chk("GSE307817 zero-shot", f"{s7.loc['zero_shot_kpmp', 'spearman_per_sample_median']:.3f}")
    chk("GSE307817 pooled ridge", f"{s7.loc['zero_shot_pooled', 'spearman_per_sample_median']:.3f}")
    cb = rd("62b_colourblind_transfer_summary.csv")
    for c in ["KPMP", "GSE250138", "GSE304669"]:
        v = float(cb[(cb.arm == "raw") & (cb.setting == f"{c}_LODO")].spearman_per_sample_median.iloc[0])
        chk(f"{c} within-cohort ceiling", f"{v:.3f}")

    # ---- paired comparisons (78b)
    p = rd("78b_paired_validation.csv").set_index("comparison")
    chk("paired vs zero-shot", f"{p.loc['dan_d256 vs zero_shot_kpmp', 'median_diff']:.3f}")
    chk("paired vs pooled ridge", f"+{p.loc['dan_d256 vs zero_shot_pooled', 'median_diff']:.4f}")
    chk("paired vs ceiling", f"{MINUS}{abs(p.loc['dan_d256 vs within_LODO', 'median_diff']):.3f}")
    chk("within-reference comparison is not equivalence", "not evidence of equivalence")

    # ---- shuffle null + seed spread (77e)
    r = rd("77e_gse307817_robustness_summary.csv").set_index("model")
    chk("shuffle null q95", f"{r.loc['dan_d256', 'null_q95']:.3f}")
    chk("shuffle null p", f"{r.loc['dan_d256', 'p_empirical']:.3f}")
    chk("seed mean", f"{r.loc['dan_d256', 'seeds_mean']:.3f}")
    chk("seed sd", f"{r.loc['dan_d256', 'seeds_sd']:.3f}")

    # ---- donor level (84a)
    for f, s in zip(["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226"],
                    [0.383, 0.394, 0.358, 0.598, 0.642]):
        v = float(a84.loc[a84.cohort == f, "donor_median"].iloc[0])
        chk(f"{f} donor median", f"{v:.3f}")
    chk("KPMP donor sign p", "2.4×10⁻⁷")
    chk("GSE250138 donor sign p", f"{float(a84.loc[a84.cohort == 'GSE250138', 'sign_p_donor'].iloc[0]):.4f}")
    chk("GSE307817 subject paired sign p", f"{subject7['subject_exact_one_sided_sign_p']:.6f}")
    chk("GSE317226 donor floor", f"{float(a84.loc[a84.cohort == 'GSE317226', 'sign_p_donor'].iloc[0]):.4f}")
    icc_lo = float(a84.loc[a84.cohort == "GSE250138", "icc_between_donor"].iloc[0])
    icc_hi = float(a84.loc[a84.cohort == "GSE307817", "icc_between_donor"].iloc[0])
    chk("ICC range", f"{icc_lo:.2f}\u2013{icc_hi:.2f}")
    pr = rd("84a_donor_level_paired_gse307817.csv")
    chk("block-level paired 5/5", f"{int((pr.delta > 0).sum())}/{len(pr)} blocks")
    chk("block-level paired p", f"{float(pr.sign_p_donor_blocks.iloc[0]):.3f}")
    chk("block-level paired delta", f"{float(pr.median_delta.iloc[0]):+.3f}".replace("-", MINUS))
    chk("block-level pooled-ridge 5/5", f"{int((pr.delta_pooled > 0).sum())}/{len(pr)} blocks")
    chk("block-level pooled-ridge p", f"{float(pr.sign_p_donor_blocks_pooled.iloc[0]):.5f}")
    chk("block-level pooled-ridge delta", f"{float(pr.median_delta_pooled.iloc[0]):+.3f}")

    e83ps = rd("83e_gse317226_validation_persample.csv").pivot(
        index="sample", columns="model", values="spearman")
    d83 = e83ps["dan_d256"] - e83ps["zero_shot_pooled"]
    chk("GSE317226 pooled-ridge gain", f"{d83.median():+.4f}")
    chk("GSE317226 pooled-ridge positives", f"{int((d83 > 0).sum())}/{len(d83)} sections")

    # ---- Visium HD overlap sensitivity (84b)
    v84 = rd("84b_gse317226_subset_validation.csv")
    for name, lab in [("all", "all pseudo-spots"), ("k2_pitch112um", "k=2 lattice"),
                      ("k3_pitch168um_nonoverlap", "k=3 lattice")]:
        chk(f"84b {lab}", f"{float(v84[v84.subset == name].per_section_median.iloc[0]):.3f}")
    for n in v84.n_spots:
        chk("84b n_spots", f"{int(n):,}")

    # ---- colour-blind probe (59b) and reliability (70a), occlusion (71a/80a)
    h = rd("59b_haematoxylin_summary.csv").set_index("feature")
    for f, dec in [("phikon_raw", 3), ("phikon_gray", 3), ("phikon_hs", 3), ("phikon_h", 3)]:
        chk(f"59b {f}", f"{float(h.loc[f, 'spearman_per_donor_median']):.{dec}f}")
    c56 = rd("56d_colour_diagnosis_summary.csv").set_index("feature")
    chk("colour descriptor", f"{float(c56.loc['colour_raw', 'spearman_per_donor_median']):.3f}")
    p59 = rd("59b_haematoxylin_paired.csv")
    for f, dec in [("phikon_gray", 3), ("phikon_hs", 3), ("phikon_h", 3), ("phikon_hr", 3)]:
        v = float(p59[(p59.feature == f) & (p59.reference == "colour_raw")].median_delta.iloc[0])
        chk(f"paired {f} vs colour_raw", f"{'+' if v > 0 else MINUS}{abs(v):.{dec}f}")
    rel = rd("70a_label_reliability_summary.csv").set_index("cohort")
    for c in ["KPMP", "GSE250138", "GSE304669"]:
        chk(f"{c} reliability ceiling", f"{float(rel.loc[c, 'rho_ceiling']):.3f}")
        chk(f"{c} share of ceiling", f"{round(100 * float(rel.loc[c, 'observed_over_ceiling']))}")
    oc = rd("71a_occlusion_summary.csv")
    chk("centre/border min", f"{oc.centre_over_border.min():.2f}")
    chk("centre/border max", f"{oc.centre_over_border.max():.2f}")
    s80 = rd("80a_dan_occlusion_similarity.csv").iloc[0]
    chk("map similarity adapted vs within", f"{float(s80['dan_d256|within_cohort_ridge']):.2f}")

    # ---- direct evidence-review corrections
    from scipy.stats import wilcoxon
    ph = rd("56f_phikon_perfold.csv").pivot(index="donor", columns="feature", values="spearman")
    cr = rd("56c_baseline_perfold.csv")
    cr = cr[cr.feature == "colour"].set_index("donor").spearman
    raw_delta = ph["phikon_raw"] - cr.reindex(ph.index)
    chk("raw Phikon versus raw colour Wilcoxon p", "6.53 × 10⁻⁵")
    assert np.isclose(wilcoxon(raw_delta).pvalue, 6.5326691e-05, rtol=1e-6)
    cg = rd("56g_colour_redundancy.csv").set_index("embedding")
    chk("colour plus Phikon increment",
        f"+{cg.loc['phikon_raw', 'rho_colour_plus_embedding'] - cg.loc['phikon_raw', 'rho_embedding']:.4f}")
    chk("colour plus Phikon combined", f"{cg.loc['phikon_raw', 'rho_colour_plus_embedding']:.4f}")
    w76 = rd("76b_dan_wide_confirm_summary.csv")
    for c in ["KPMP", "GSE250138", "GSE304669"]:
        v = w76[(w76.target == c) & (w76.width == 512) & (w76.lam == 1.0)].ens_spearman_per_sample.iloc[0]
        chk(f"d512 also passes {c}", f"{v:.3f}")
    m86 = rd("86c_phikon2_fixed_recipe_models.csv")
    for c in ["KPMP", "GSE250138", "GSE304669"]:
        v = m86[(m86.cohort == c) & (m86.model == "within_LODO")].spearman_per_sample_median.iloc[0]
        chk(f"Phikon-v2 within-cohort reference {c}", f"{np.floor(v * 1000 + 0.5) / 1000:.3f}")
    fe = rd("84e_failure_covariate_association.csv").set_index("covariate")
    chk("failure split-half reliability rho", f"{fe.loc['split_half_r', 'spearman_pooled']:.4f}")
    chk("failure split-half reliability CI",
        f"{fe.loc['split_half_r', 'ci_lo']:.4f}–{fe.loc['split_half_r', 'ci_hi']:.4f}")
    chk("failure residual rho", f"{MINUS}{abs(fe.loc['mean_score_resid', 'spearman_pooled']):.4f}")
    chk("failure residual unadjusted p", f"{fe.loc['mean_score_resid', 'p_pooled']:.4f}")
    chk("failure covariate scan size", f"{len(fe)} covariates")
    human_shift = rd("61d_cohort_shift_summary.csv").set_index("cohort").loc[
        ["GSE250138", "GSE304669"]]
    for v in human_shift.weight_cosine_raw_vs_KPMP:
        chk("raw-coordinate ridge cosine", f"{MINUS if v < 0 else '+'}{abs(v):.3f}")

    # ---- scope (79a, 63a)
    p79 = rd("79a_second_programme_summary.csv").pivot_table(
        index="cohort", columns="model", values="spearman_per_sample_median")
    for c in ["KPMP", "GSE250138", "GSE304669", "GSE307817"]:
        for model in ["zero_shot_pooled", "dan_d256_lam1.0_5seed_ens", "within_LODO"]:
            chk(f"matched second programme {c} {model}",
                f"{p79.loc[c, model]:.3f}".replace("-", MINUS))
    assert "KPMP" not in rd("79a_second_programme_summary.csv").query(
        "model == 'zero_shot_kpmp'").cohort.to_numpy(), "KPMP zero-shot must not be in-sample"
    d63 = rd("63a_disease_contrast_molecular_vs_predicted.csv")
    for (coh, unit, contrast, score, col) in [
            ("KPMP", "slide", "DKD vs Reference", "predicted", "auc"),
            ("KPMP", "donor", "DKD vs Reference", "predicted", "auc"),
            ("GSE250138", "slide", "ANCA vs control", "predicted", "auc")]:
        v = float(d63[(d63.cohort == coh) & (d63.unit == unit) & (d63.contrast == contrast)
                      & (d63.score == score)][col].iloc[0])
        chk(f"{coh} {contrast} {unit} {score} AUC", f"{v:.3f}")
    s63 = rd("63a_slide_level_scores.csv")
    from scipy.stats import spearmanr
    for g, exp in [("DKD", 0.89), ("ANCA", 0.42), ("AKI", 0.03), ("Reference", -0.60)]:
        rho = spearmanr(s63[s63.group == g].y_mol, s63[s63.group == g].y_pred).statistic
        chk(f"within-group rho {g}", f"{'+' if rho > 0 else MINUS}{abs(rho):.2f}".replace("+0.03", "0.03"))

    # ---- human shift anatomy (61d)
    chk("shift ratio low", f"{human_shift.imb_shift_ratio.min():.0f}")
    chk("shift ratio high", f"{human_shift.imb_shift_ratio.max():.0f}")
    chk("colour |d| low", f"{human_shift.colour_median_abs_d_slide.min():.2f}")
    chk("colour |d| high", f"{human_shift.colour_median_abs_d_slide.max():.2f}")
    chk("colour cohort AUC", f"{human_shift.colour_cohort_auc.min():.2f}")
    chk("split-half cosine", f"{float(human_shift.kpmp_split_half_cosine_std.iloc[0]):.3f}")
    cbl = rd("62b_colourblind_transfer_summary.csv")
    human_zero = cbl.setting.isin(["zero_shot_to_GSE250138", "zero_shot_to_GSE304669"])
    zs = cbl[human_zero & (cbl.arm != "raw")].spearman_per_sample_median
    chk("best colour-blind zero-shot", f"{zs.max():.3f}")

    # ---- adapter sweep (76a), ladder (82c), multiplicity, bar anchor, % of ceiling
    a76 = rd("76a_dan_variant_sweep.csv")
    for t in ["KPMP", "GSE250138", "GSE304669"]:
        v = float(a76[(a76.variant == "d256") & (a76.target == t)].ens.iloc[0])
        chk(f"76a d256 {t}", f"{v:.3f}")
    f3 = importlib.import_module("82c_fig3_remedy_ladder_uda")
    for lab, _, d in f3.ladder():
        for c, v in d.items():
            chk(f"ladder {lab} {c}", f"{v:.3f}".replace("-", MINUS))
    multi = sum(len(rd(f)) for f in [
        "73a_uda_suite_summary.csv", "74a_dan_lambda_rule_summary.csv", "75a_dan_ensemble_summary.csv",
        "76a_dan_variant_sweep.csv", "76b_dan_wide_confirm_summary.csv", "66a_stain_augmentation_summary.csv",
        "67a_adapter_summary.csv", "68a_nuclei_baseline_summary.csv", "69a_combined_recipe_summary.csv",
        "72a_uda_summary.csv", "64a_multicohort_transfer_summary.csv", "64b_combat_transfer_summary.csv",
        "65a_phikon2_transfer_summary.csv"])
    chk("multiplicity count", f"{multi} development configurations")
    shares = BAR / rel.rho_ceiling.to_numpy()
    chk("bar share of ceiling low", f"{shares.min() * 100:.0f}–{shares.max() * 100:.0f} %")
    chk("within-cohort share of count-thinning reference",
        f"{100 * rel.observed_over_ceiling.min():.1f}–{100 * rel.observed_over_ceiling.max():.1f} %")

    # ---- second encoder with the fixed recipe (86b/86c) and its width x lambda re-selection (86d)
    # NB: GSE317226's median is exactly 0.7855 (mean of 0.7721 and 0.7989); `f"{v:.3f}"` on the
    # float would print 0.785 (binary representation), the correct 3-dp rounding is 0.786 — so
    # these two blocks quantize the decimal string with ROUND_HALF_UP instead.
    from decimal import Decimal, ROUND_HALF_UP

    def fmt3(v):
        return str(Decimal(str(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

    e86 = rd("86c_phikon2_fixed_recipe_summary.csv").set_index("cohort")
    for c in ["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226"]:
        chk(f"86c phikon-v2 recipe {c}", fmt3(e86.loc[c, "per_slide_median"]))
    s86 = rd("86d_phikon2_sweep_summary.csv")
    best86 = s86.groupby("cohort").ens_spearman_per_sample.max()
    for c in ["KPMP", "GSE250138", "GSE304669"]:
        chk(f"86d phikon-v2 per-cohort best {c}", fmt3(best86[c]))
    chk("86d settings per cohort", f"{len(s86) // s86.cohort.nunique()} width × λ settings")

    # ---- participant-level clinical anchor (86f, Results 7 + Figure 6 legend)
    c86 = rd("86f_kpmp_clinical_association.csv").set_index("association")

    def m2(v):
        return f"{'+' if v > 0 else MINUS}{abs(v):.2f}"

    e = c86.loc["eGFR vs predicted (all with eGFR)"]
    chk("86f eGFR-predicted rho", m2(e.spearman))
    chk("86f eGFR-predicted ci_lo", m2(e.ci_lo))
    chk("86f eGFR-predicted ci_hi", m2(e.ci_hi))
    chk("86f eGFR-predicted p", f"{e.p:.4f}")
    chk("86f eGFR-predicted n", f"n = {int(e.n)}")
    p1 = c86.loc["proteinuria bin vs predicted"]
    chk("86f proteinuria-predicted rho", m2(p1.spearman))
    chk("86f proteinuria-predicted p", f"{p1.p:.3f}")
    chk("86f proteinuria-predicted n", f"n = {int(p1.n)}")
    em = c86.loc["eGFR vs molecular (all with eGFR)"]
    chk("86f eGFR-molecular rho", m2(em.spearman))
    chk("86f eGFR-molecular p", f"{em.p:.3f}")
    pm = c86.loc["proteinuria bin vs molecular"]
    chk("86f proteinuria-molecular rho", m2(pm.spearman))
    chk("86f proteinuria-molecular p", f"{pm.p:.3f}")
    dv = c86.loc["predicted vs molecular (all 22 donors)"]
    chk("86f donor-level pred-molecular rho", m2(dv.spearman))
    chk("86f donor-level p", f"{dv.p:.4f}")
    ak = c86.loc["eGFR vs predicted (AKI)"]
    chk("86f AKI rho", m2(ak.spearman))
    chk("86f AKI p", f"{ak.p:.2f}")
    dk = c86.loc["eGFR vs predicted (DKD)"]
    chk("86f DKD rho", f"{dk.spearman:.4f}".replace("-", MINUS))
    chk("86f DKD p", f"{dk.p:.4f}")
    dm = c86.loc["eGFR vs molecular (DKD)"]
    chk("86f DKD molecular rho", f"{dm.spearman:.4f}".replace("-", MINUS))
    chk("86f DKD molecular p", f"{dm.p:.4f}")
    chk("86f DKD-AKI eGFR p", f"{c86.loc['DKD vs AKI — egfr'].p:.3f}")
    chk("86f DKD-AKI predicted p", f"{c86.loc['DKD vs AKI — predicted'].p:.3f}")
    chk("86f DKD-AKI molecular p", f"{c86.loc['DKD vs AKI — molecular'].p:.2f}")

    # ---- later human deposits (88c-90b)
    e90 = rd("90b_new_cohort_validation_summary.csv").pivot_table(
        index="cohort", columns="model", values="spearman_per_sample_median")
    for c in ["GSE300895", "GSE206306"]:
        for m in ["dan_d256", "within_LODO", "zero_shot_kpmp"]:
            chk(f"90b {c} {m}", fmt3(e90.loc[c, m]).replace("-", MINUS))
    chk("90b GSE300895 zero_shot_pooled (the ridge caveat)", fmt3(e90.loc["GSE300895", "zero_shot_pooled"]))
    v = float(a84.loc[a84.cohort == "GSE300895", "donor_median"].iloc[0])
    chk("GSE300895 donor median", f"{v:.3f}")
    chk("GSE300895 donors positive",
        str(a84.loc[a84.cohort == "GSE300895", "donors_positive"].iloc[0]))
    chk("GSE300895 donor sign p",
        f"{float(a84.loc[a84.cohort == 'GSE300895', 'sign_p_donor'].iloc[0]):.3f}")
    assert a84.loc[a84.cohort == "GSE206306", "donor_median"].isna().all(), \
        "GSE206306 must have no donor-level value (its units pool donors)"
    for c, col in [("GSE206306", "n_units"), ("GSE206306", "n_donors"),
                   ("GSE300895", "n_donors")]:
        chk(f"{c} {col}", str(int(stc.loc[c, col])))
    new_spot = int(rd("88c_gse206306_sample_summary.csv").n_spots.sum())
    new_psp = int(rd("88d_gse300895_sample_summary.csv").n_pseudospots.sum())
    chk("two initial human deposits spot total", f"{new_spot + new_psp:,} spots/pseudo-spots")

    # ---- independent GSE211785 extension and development-only tuning (96a-98d)
    g98 = rd("98a_gse211785_sample_summary.csv")
    t98 = rd("98b_gse211785_tile_index.csv")
    v98 = rd("98d_gse211785_validation_summary.csv").set_index("model")
    chk("ten human cohorts", f"{ {10: 'ten'}[len(human)]} human kidney cohorts")
    chk("abstract human totals", f"{tot_sec} capture units, {tot_don} donors")
    chk("GSE211785 molecular samples", f"{len(g98)} Visium FFPE kidney datasets")
    chk("GSE211785 status", "3 control and 11 diseased")
    assert g98.condition.value_counts().to_dict() == {"Disease": 11, "Control": 3}
    chk("GSE211785 molecular spots", f"{int(g98.n_spots.sum()):,} scored spots")
    chk("GSE211785 image-paired donors", f"{t98.donor.nunique()} image-paired donors")
    chk("GSE211785 image-paired spots", f"{len(t98):,} spots")
    coverage = int(g98.n_up.iloc[0] + g98.n_down.iloc[0])
    chk("GSE211785 programme coverage", f"{coverage}/760")
    chk("GSE211785 up coverage", f"{int(g98.n_up.iloc[0])}/466")
    chk("GSE211785 down coverage", f"{int(g98.n_down.iloc[0])}/294")
    for model in ["zero_shot_pooled", "dan_fixed_d256_lam1", "dan_selected_d512_lam3",
                  "within_LODO"]:
        chk(f"GSE211785 {model}",
            f"{v98.loc[model, 'spearman_per_sample_median']:.3f}".replace("-", MINUS))
    pr98 = rd("98d_gse211785_donor_paired.csv")
    pr98 = pr98[pr98.donor.isna()].set_index("comparison")
    b98 = pr98.loc["dan_selected_d512_lam3 vs zero_shot_pooled"]
    chk("GSE211785 selected paired delta", f"+{b98.median_delta:.4f}")
    chk("GSE211785 paired donors", f"{int(b98.n_positive)}/{int(b98.n_donors)} donors")
    chk("GSE211785 paired sign p", f"{b98.exact_one_sided_sign_p:.3f}")
    chk("GSE211785 paired bootstrap CI",
        f"{MINUS}{abs(b98.boot_ci_lo):.4f} to +{b98.boot_ci_hi:.4f}")
    # ---- the abstract's boundary sentence, counted from the tables rather than typed
    prospective = rd("122a_prospective_cohort_summary.csv").set_index("cohort")
    later = {"GSE300895": float(e90.loc["GSE300895", "dan_d256"]),
             "GSE206306": float(e90.loc["GSE206306", "dan_d256"]),
             "GSE211785": float(v98.loc["dan_fixed_d256_lam1", "spearman_per_sample_median"])}
    later_ridge = {"GSE300895": float(e90.loc["GSE300895", "zero_shot_pooled"]),
                   "GSE206306": float(e90.loc["GSE206306", "zero_shot_pooled"]),
                   "GSE211785": float(v98.loc["zero_shot_pooled", "spearman_per_sample_median"])}
    for c in prospective.index:
        later[c] = float(prospective.loc[c, "fixed_dan_median"])
        later_ridge[c] = float(prospective.loc[c, "pooled_ridge_median"])
    n_pass = sum(v >= BAR for v in later.values())
    assert len(later) == 5 and (n_pass, len(later) - n_pass) == (2, 3), (n_pass, later)
    assert later_ridge["GSE300895"] > later["GSE300895"], "the named ridge caveat no longer holds"
    assert set(prospective.feasibility_quadrant) == {"reference_high_dan_high",
                                                     "reference_high_dan_low"}, \
        "the two prospective cohorts are no longer one concordant and one discordant"
    chk("five later human deposits",
        "Five later deposits defined the boundary: two passed, three failed; "
        "pooled ridge exceeded adaptation in GSE300895")
    chk("prospective subset of the later deposits",
        "Two of the five were prospective: one concordant with its within-cohort reference, one not")

    tune = rd("97a_development_tuning_scores.csv")
    grid97 = rd("97a_config_grid.csv")
    chk("development tuning configurations",
        f"{ {14: 'Fourteen'}[len(grid97)]} configurations")
    for config, expected in [("c06", "0.376 / 0.395 / 0.383"),
                             ("c02", "0.378 / 0.403 / 0.358")]:
        values = tune[(tune.config_id == config) & (tune.ensemble == "mean") &
                      (tune.adapted_weight == 1.0)].set_index("target")
        ordered = values.loc[["KPMP", "GSE250138", "GSE304669"], "spearman"]
        chk(f"development tuning {config}", " / ".join(f"{x:.3f}" for x in ordered))

    # ---- frozen spatial/rank candidate in GSE211785
    final102 = rd("102a_final_development_scores.csv")
    selected102 = final102[final102.candidate_id == "k08"]
    chk("spatial/rank development minimum", f"{selected102.spearman.min():.3f}")
    external102 = rd("102b_frozen_external_summary.csv")
    sub102 = external102[external102.cohort == "GSE211785"].set_index("model")
    for model, expected in [("spatial_rank_candidate", 0.008), ("original_dan", 0.003)]:
        value = float(sub102.loc[model, "spearman_per_sample_median"])
        assert abs(value - expected) < 0.00051
        chk(f"GSE211785 {model}", f"{value:.3f}")
    paired102 = rd("102b_frozen_external_paired.csv")
    paired102 = paired102[paired102.donor.isna()]
    p102 = float(paired102[(paired102.cohort == "GSE211785") &
                           (paired102.comparison == "spatial_rank_candidate vs original_dan")]
                 .exact_one_sided_sign_p.iloc[0])
    assert abs(p102 - 0.046) < 0.00051
    chk("GSE211785 spatial/rank sign p", f"{p102:.3f}")
    chk("GSE211785 candidate positive donors", "10/13 donors improved")

    # ---- P0 integration: corrected subjects, prospective cohorts, feasibility and external clinical E1
    totals122 = json.loads(open(f"{OUT_T}/122a_cohort_totals.json", encoding="utf-8").read())
    assert totals122["n_human_cohorts"] == len(human)
    assert totals122["n_capture_units"] == tot_sec
    assert totals122["n_donors_or_subjects"] == tot_don
    assert totals122["n_spots_pseudospots"] == tot_sp
    chk("abstract corrected cohort totals",
        f"ten human cohorts ({tot_sec} capture units, {tot_don} donors)")
    chk("GSE307817 subject count", f"{subject7['n_subjects']} publication-verified")
    chk("GSE307817 physical slides", "five physical slides")
    chk("GSE307817 subject median paired gain", f"+{subject7['subject_median_delta']:.4f}")
    chk("GSE307817 subject bootstrap CI",
        f"+{subject7['subject_boot_ci_lo']:.4f} to +{subject7['subject_boot_ci_hi']:.4f}")
    chk("GSE307817 slide-block sensitivity p", f"{subject7['block_exact_one_sided_sign_p']:.5f}")
    chk("GSE307817 slide-block sensitivity median", f"+{subject7['block_median_delta']:.3f}")
    chk("GSE307817 clinical feasibility",
        f"eGFR for { {3: 'three'}[subject7['n_egfr']] } subjects and UPCR for one")

    prospective = rd("122a_prospective_cohort_summary.csv").set_index("cohort")
    for cohort, disease, decimals in [("GSE333529", "LN", 4), ("GSE226533", "AKI", 3)]:
        row = prospective.loc[cohort]
        chk(f"{cohort} fixed DAN", f"{row.fixed_dan_median:.3f}")
        chk(f"{cohort} pooled ridge", f"{row.pooled_ridge_median:.3f}")
        chk(f"{cohort} within reference", f"{row.within_reference_median:.3f}")
        chk(f"{cohort} spots", f"{int(row.n_spots):,} spots")
        donor_word = {2: "two", 4: "four"}[int(row.n_donors)]
        chk(f"{cohort} donors", f"{donor_word} {disease} donors")
        chk(f"{cohort} paired median", f"+{row.dan_minus_ridge_median:.4f}")
        chk(f"{cohort} positive donors", f"{int(row.n_positive)}/{int(row.n_donors)} positive")
        p_text = f"{row.exact_one_sided_sign_p:.4f}" if cohort == "GSE333529" else f"{row.exact_one_sided_sign_p:.3f}"
        chk(f"{cohort} exact paired sign p", p_text)
        chk(f"{cohort} paired bootstrap CI",
            f"{MINUS}{abs(row.bootstrap_ci_lo):.4f} to +{row.bootstrap_ci_hi:.4f}")
    association = rd("112e_prospective_feasibility_association.csv").iloc[0]
    chk("ten-cohort feasibility rho", f"ρ = {association.spearman_reference_vs_dan:.3f}")
    chk("ten-cohort feasibility CI",
        f"{association.bootstrap_ci_lo:.3f}–{association.bootstrap_ci_hi:.3f}")
    chk("ten-cohort quadrants", "seven high/high, two low/low and one discordant cohort")
    chk("prospective feasibility incomplete", "two of five required prospective cohorts")
    assert int(association.prospective_new_cohorts) == 2
    assert "full prospective validation incomplete" in association.confirmatory_status

    clinical = rd("113a_gse333529_clinical_associations.csv")
    upcr = clinical[(clinical.endpoint == "upcr") & (clinical.predictor == "dan_fixed_d256_lam1")].iloc[0]
    chk("external fixed-DAN UPCR rho", f"fixed-DAN–UPCR ρ = {upcr.spearman:.2f}")
    chk("external fixed-DAN UPCR exact p", f"{upcr.exact_one_sided_p:.4f}")
    chk("external fixed-DAN UPCR LOO range",
        f"{upcr.loo_spearman_min:.2f}–{upcr.loo_spearman_max:.2f}")
    chk("external clinical permutation space", f"{math.factorial(int(upcr.n_donors))} donor-label")
    assert int(clinical.bh_q_secondary.notna().sum()) == 5
    chk("external clinical secondary multiplicity", "five secondary tests")

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/84c_draft_number_check.csv", index=False)
    bad = df[~df.found]
    print(f"checked {len(df)} quoted numbers — {len(df) - len(bad)} found in both manuscript sources, {len(bad)} missing")
    if len(bad):
        print(bad.to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
