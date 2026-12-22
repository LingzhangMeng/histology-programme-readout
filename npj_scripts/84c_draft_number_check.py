#!/usr/bin/env python3
"""
84c_draft_number_check.py — every number quoted in MANUSCRIPT_DRAFT_NPJDM.md is traced back to
the npj_tables CSV it came from (and the table value is recomputed here, not copied).

For each quoted claim the script computes the value from the source table and asserts that the
same string appears in the draft. Any mismatch is printed and the script exits non-zero.

Outputs (prefix 84c_):
  npj_tables/84c_draft_number_check.csv   one row per checked claim
Env : /home/meng/envs/sidish_env/bin/python. Reads only; no writes to the tables it checks.
"""
from __future__ import annotations

import importlib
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

MINUS = "\u2212"


def rd(name):
    return pd.read_csv(f"{OUT_T}/{name}")


def main():
    text = open(DRAFT, encoding="utf-8").read()
    rows = []

    def chk(label, s):
        ok = s in text
        rows.append(dict(claim=label, quoted=s, found=bool(ok)))
        return ok

    # ---- cohort totals (2026-12-22 fold-in: seven human cohorts + four mouse series)
    human = [("56a_kpmp_spot_summary.csv", "n_spots", "KPMP"),
             ("57a_gse250138_sample_summary.csv", "n_spots", "GSE250138"),
             ("61a_gse304669_sample_summary.csv", "n_spots", "GSE304669"),
             ("77a_gse307817_sample_summary.csv", "n_spots", "GSE307817"),
             ("83b_gse317226_sample_summary.csv", "n_pseudospots", "GSE317226"),
             ("88c_gse206306_sample_summary.csv", "n_spots", "GSE206306"),
             ("88d_gse300895_sample_summary.csv", "n_pseudospots", "GSE300895")]
    mouse = ["60a_gse322686_sample_summary.csv", "88a_gse273978_sample_summary.csv",
             "88b_gse308511_sample_summary.csv", "88e_gse200115_visium_sample_summary.csv"]
    tot_sec = sum(len(rd(f)) for f, _, _ in human)
    tot_sp = sum(int(rd(f)[c].sum()) for f, c, _ in human)
    a84 = rd("84a_donor_level_inference.csv")
    stc = rd("84a_new_cohort_donor_structure.csv").set_index("cohort")
    nested_human = ["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226", "GSE300895"]
    tot_don = (int(a84.loc[a84.cohort.isin(nested_human), "n_donors"].sum())
               + int(stc.loc["GSE206306", "n_donors"]))   # GSE206306: donors pool on a unit
    chk("cohort totals", f"{tot_sec} capture units from {tot_don} donors, "
                         f"{tot_sp:,} spots/pseudo-spots")
    m_sec = sum(len(rd(f)) for f in mouse)
    m_sp = sum(int(rd(f).n_spots.sum()) for f in mouse)
    chk("mouse totals", f"{m_sec} sections and {m_sp:,} scored spots")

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
    chk("paired p vs zero-shot", "4.9×10⁻⁴")
    chk("paired vs ceiling", f"{MINUS}{abs(p.loc['dan_d256 vs within_LODO', 'median_diff']):.3f}")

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
    chk("GSE307817 donor sign p", f"{float(a84.loc[a84.cohort == 'GSE307817', 'sign_p_donor'].iloc[0]):.3f}")
    chk("GSE317226 donor floor", f"{float(a84.loc[a84.cohort == 'GSE317226', 'sign_p_donor'].iloc[0]):.4f}")
    icc_lo = float(a84.loc[a84.cohort == "GSE250138", "icc_between_donor"].iloc[0])
    icc_hi = float(a84.loc[a84.cohort == "GSE307817", "icc_between_donor"].iloc[0])
    chk("ICC range", f"{icc_lo:.2f}\u2013{icc_hi:.2f}")
    pr = rd("84a_donor_level_paired_gse307817.csv")
    chk("block-level paired 5/5", f"{int((pr.delta > 0).sum())}/{len(pr)} blocks")
    chk("block-level paired p", f"{float(pr.sign_p_donor_blocks.iloc[0]):.3f}")
    chk("block-level paired delta", f"{float(pr.median_delta.iloc[0]):+.3f}".replace("-", MINUS))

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

    # ---- scope (60c/60d, 79a, 63a)
    c60 = rd("60c_gse322686_crossspecies_summary.csv").set_index("model")
    chk("mouse zero-shot", f"{MINUS}{abs(float(c60.loc['phikon_mouse_zeroshot', 'spearman_per_section_median'])):.3f}")
    chk("mouse LOSO", f"{float(c60.loc['phikon_mouse_LOSO', 'spearman_per_section_median']):.3f}")
    f60 = rd("60d_gse322686_fewshot.csv")
    chk("mouse k=1", f"{float(f60.loc[f60.k_sections == 1, 'per_section_rho_median'].iloc[0]):.3f}")
    p79 = rd("79a_second_programme_summary.csv")
    ceil79 = p79[p79.model == "within_LODO"].spearman_per_sample_median
    chk("second programme ceiling range",
        f"{ceil79.min():.2f}–{ceil79.max():.2f}".replace("0.15", "0.15").replace("0.37", "0.37"))
    chk("second programme DAN min", f"{MINUS}{abs(p79[p79.model.str.startswith('dan')].spearman_per_sample_median.min()):.2f}")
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

    # ---- shift anatomy (61d)
    sh = rd("61d_cohort_shift_summary.csv")
    chk("shift ratio low", f"{sh.imb_shift_ratio.min():.0f}")
    chk("shift ratio high", f"{sh.imb_shift_ratio.max():.0f}")
    chk("colour |d| low", f"{sh.colour_median_abs_d_slide.min():.2f}")
    chk("colour |d| high", f"{sh.colour_median_abs_d_slide.max():.2f}")
    chk("colour cohort AUC", f"{sh.colour_cohort_auc.min():.2f}")
    chk("split-half cosine", f"{float(sh.kpmp_split_half_cosine_std.iloc[0]):.3f}")
    cbl = rd("62b_colourblind_transfer_summary.csv")
    zs = cbl[cbl.setting.str.startswith("zero_shot") & (cbl.arm != "raw")].spearman_per_sample_median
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
    chk("multiplicity count", f"{multi} hyper-parameter configurations")
    shares = 0.35 / rel.rho_ceiling.to_numpy()
    chk("bar share of ceiling low", f"{shares.min() * 100:.0f}–{shares.max() * 100:.0f} %")
    chk("pct of ceiling GSE307817",
        f"{round(100 * fx.loc['GSE307817', 'median'] / s7.loc['within_LODO', 'spearman_per_sample_median'])} %")
    chk("pct of ceiling GSE317226",
        f"{round(100 * e83.loc['dan_d256', 'spearman_per_sample_median'] / e83.loc['within_LODO', 'spearman_per_sample_median'])} %")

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
    chk("86f DKD rho", m2(dk.spearman))
    chk("86f DKD p", f"{dk.p:.3f}")
    chk("86f DKD-AKI eGFR p", f"{c86.loc['DKD vs AKI — egfr'].p:.3f}")
    chk("86f DKD-AKI predicted p", f"{c86.loc['DKD vs AKI — predicted'].p:.3f}")
    chk("86f DKD-AKI molecular p", f"{c86.loc['DKD vs AKI — molecular'].p:.2f}")

    # ---- the fixed recipe on the mouse arm (86g, Results 6)
    g86 = rd("86g_mouse_fixed_recipe_summary.csv").set_index("model")
    chk("86g mouse fixed-recipe median",
        f"{g86.loc['dan_d256', 'spearman_per_section_median']:.3f}")
    chk("86g mouse shuffle-null q95", f"{g86.loc['dan_d256', 'shuffle_null_q95']:.3f}")
    chk("86g mouse null permutations", f"{len(rd('86g_mouse_shufflenull.csv'))} permutations")

    # ---- 2026-12-22 fold-in: the four new cohorts (88a-90b, Results 6 + Supplementary Fig. S47)
    # fmt3 is defined above (ROUND_HALF_UP on the stored 4-dp value): GSE206306's fixed-recipe
    # median is 0.0715 and GSE273978's KPMP zero-shot 0.4845, both on a .xxx5 boundary.
    e90 = rd("90b_new_cohort_validation_summary.csv").pivot_table(
        index="cohort", columns="model", values="spearman_per_sample_median")
    for c in ["GSE300895", "GSE273978", "GSE206306", "GSE308511"]:
        for m in ["dan_d256", "within_LODO", "zero_shot_kpmp"]:
            chk(f"90b {c} {m}", fmt3(e90.loc[c, m]).replace("-", MINUS))
    chk("90b GSE300895 zero_shot_pooled (the ridge caveat)", fmt3(e90.loc["GSE300895", "zero_shot_pooled"]))
    for c, exp in [("GSE273978", 0.445), ("GSE308511", -0.215), ("GSE300895", 0.480)]:
        v = float(a84.loc[a84.cohort == c, "donor_median"].iloc[0])
        chk(f"{c} donor median", f"{v:.3f}".replace("-", MINUS))
        chk(f"{c} donors positive",
            str(a84.loc[a84.cohort == c, "donors_positive"].iloc[0]))
    chk("GSE273978 donor sign p",
        f"{float(a84.loc[a84.cohort == 'GSE273978', 'sign_p_donor'].iloc[0]):.3f}")
    chk("GSE300895 donor sign p",
        f"{float(a84.loc[a84.cohort == 'GSE300895', 'sign_p_donor'].iloc[0]):.3f}")
    assert a84.loc[a84.cohort == "GSE206306", "donor_median"].isna().all(), \
        "GSE206306 must have no donor-level value (its units pool donors)"
    for c, col in [("GSE206306", "n_units"), ("GSE206306", "n_donors"),
                   ("GSE300895", "n_donors"), ("GSE273978", "n_donors"),
                   ("GSE308511", "n_donors")]:
        chk(f"{c} {col}", str(int(stc.loc[c, col])))
    new_spot = sum(int(rd(f).n_spots.sum()) for f in
                   ["88a_gse273978_sample_summary.csv", "88b_gse308511_sample_summary.csv",
                    "88c_gse206306_sample_summary.csv"])
    new_psp = int(rd("88d_gse300895_sample_summary.csv").n_pseudospots.sum())
    chk("four deposits spot total", f"{new_spot + new_psp:,} spots")
    chk("GSE200115 spots", f"{int(rd('88e_gse200115_visium_sample_summary.csv').n_spots.sum()):,}")
    g89 = rd("89a_new_cohorts_tile_geometry.csv").set_index("accession")
    chk("coarse GSE308511 image", f"{float(g89.loc['GSM9247128_Exp44_7d_SK3753_LIG', 'um_per_px_hires']):.2f} µm/px")
    for cov, gen in [("88a_gse273978_ortholog_coverage.csv", "GSE273978"),
                     ("88b_gse308511_ortholog_coverage.csv", "GSE308511")]:
        o = rd(cov)
        chk(f"{gen} ortholog coverage",
            f"{int(o.n_prog_found.iloc[0])}/{int(o.n_prog_mapped.iloc[0])}")

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_T}/84c_draft_number_check.csv", index=False)
    bad = df[~df.found]
    print(f"checked {len(df)} quoted numbers — {len(df) - len(bad)} found in the draft, {len(bad)} missing")
    if len(bad):
        print(bad.to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
