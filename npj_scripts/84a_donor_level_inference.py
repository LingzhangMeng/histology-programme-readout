#!/usr/bin/env python3
"""
84a_donor_level_inference.py — the unit-of-analysis check: slides are not donors.

The headline numbers (78b / 81a) are medians over SLIDES. Slides are nested in donors, and four
of the five cohorts have fewer donors than slides (KPMP 23 slides / 22 donors, GSE250138 23 / 7,
GSE307817 12 / 5, GSE304669 4 / 4, GSE317226 4 / 4). Treating slides as independent is
pseudoreplication; this script re-derives the evidence at the DONOR level from the per-slide
tables already on disk:

  * per-donor value = mean of that donor's per-slide Spearman;
  * donor-level median and a sign test (how many donors > 0, exact binomial p);
  * hierarchical bootstrap 95 % CI of the donor-level median (resample donors, then slides
    within donor — the donor is the resampling unit);
  * the between-donor share of slide-level variance (one-way ANOVA ICC) where donors have > 1 slide;
  * GSE307817 paired zero-shot/pooled-ridge vs fixed-recipe contrasts at the donor (block) level.

2026-12-28 publication update: Table S1 verifies 12 distinct FFPE subjects on the five physical slides.
`117a_gse307817_publication_donors.py` now provides the subject-level analysis and retains this script's
five-block results as a cluster sensitivity. The present script and historical tables are unchanged for
reproducibility; its GSE307817 "donor" fields are physical slide-block labels.

2026-12-22 fold-in (88a-90b): the SAME donor-level treatment is applied to the four new cohorts
(GSE273978, GSE308511, GSE206306, GSE300895) from the fixed-recipe per-sample Spearman of 90b.
The donor map is the tile index (`89a_new_cohorts_tile_index.csv`), the deposit's own annotation.
Three of the four nest cleanly (GSE273978 8 sections / 8 animals, GSE300895 3 / 3 patients,
GSE308511 12 sections / 10 mice). GSE206306 does NOT: two of its ten capture units pool two
donor kidneys each (10 units, 11 kidneys from the manifest), so a slide cannot be assigned to one
donor — its donor-level fields are left NaN and it is reported at the unit level only. Its
`84a_new_cohort_donor_structure.csv` row records that. (Note: `90b_new_cohort_validation_summary.csv`
counts n_donors = 12 for GSE206306 because 681 spots carry no manifest donor and become a
"nan" group; its spearman_per_donor_median therefore includes that unlabelled group. Neither is
quoted anywhere; the quoted GSE206306 value is the per-sample median.)

Inputs (unchanged per-slide tables): 76b_dan_wide_per_slide.csv, 77d_…_persample.csv,
83e_…_persample.csv, 90b_new_cohort_validation_persample.csv; donor maps:
56a_kpmp_spot_summary.csv (title → donor), 57a_gse250138_sample_summary.csv (sample → donor),
61a_gse304669_sample_summary.csv, 77b_gse307817_tile_index.csv, 83c_gse317226_tile_index.csv,
89a_new_cohorts_tile_index.csv.

Outputs (prefix 84a_):
  npj_tables/84a_donor_level_inference.csv
  npj_tables/84a_donor_level_per_donor.csv
  npj_tables/84a_new_cohort_donor_structure.csv
Env : /home/meng/envs/sidish_env/bin/python. Seed = 0 (bootstrap).
Parallelism: not needed — a few hundred numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
N_BOOT = 10_000
NEW_COHORTS = ["GSE273978", "GSE308511", "GSE206306", "GSE300895"]   # 90b order


def slide_table():
    """Per-slide Spearman of the fixed recipe for all five cohorts, with the donor key."""
    ps = pd.read_csv(f"{OUT_T}/76b_dan_wide_per_slide.csv")
    rows = []
    k = pd.read_csv(f"{OUT_T}/56a_kpmp_spot_summary.csv")[["gsm", "title"]]
    k["donor"] = k.title.str.split("/").str[0]          # 28-12265/Cortex + /Medulla = one kidney
    d = ps[ps.target == "KPMP"].merge(k, left_on="slide", right_on="gsm", how="left")
    rows.append(pd.DataFrame({"cohort": "KPMP", "slide": d.slide, "donor": d.donor,
                              "spearman": d.spearman}))
    g = pd.read_csv(f"{OUT_T}/57a_gse250138_sample_summary.csv")[["accession", "sample"]]
    g["donor"] = g["sample"].str.split("_").str[0]      # V4_B -> V4 ; CTRL1_B -> CTRL1
    d = ps[ps.target == "GSE250138"].merge(g, left_on="slide", right_on="accession", how="left")
    rows.append(pd.DataFrame({"cohort": "GSE250138", "slide": d.slide, "donor": d.donor,
                              "spearman": d.spearman}))
    d = ps[ps.target == "GSE304669"].copy()             # 4 biopsies, donor = biopsy
    rows.append(pd.DataFrame({"cohort": "GSE304669", "slide": d.slide,
                              "donor": d.slide.str.split("_").str[0], "spearman": d.spearman}))
    w = pd.read_csv(f"{OUT_T}/77b_gse307817_tile_index.csv")[["accession", "donor"]].drop_duplicates()
    p7 = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_persample.csv")
    d = p7[p7.model == "dan_d256"].merge(w, left_on="sample", right_on="accession", how="left")
    rows.append(pd.DataFrame({"cohort": "GSE307817", "slide": d["sample"], "donor": d.donor,
                              "spearman": d.spearman}))
    w8 = pd.read_csv(f"{OUT_T}/83c_gse317226_tile_index.csv")[["accession", "donor"]].drop_duplicates()
    p8 = pd.read_csv(f"{OUT_T}/83e_gse317226_validation_persample.csv")
    d = p8[p8.model == "dan_d256"].merge(w8, left_on="sample", right_on="accession", how="left")
    rows.append(pd.DataFrame({"cohort": "GSE317226", "slide": d["sample"], "donor": d.donor,
                              "spearman": d.spearman}))
    # --- 2026-12-22 fold-in: the four new cohorts (fixed recipe = 90b dan_d256 per-sample rows).
    # Donor map = the 89a tile index (the deposit's own annotation). A cohort whose capture units
    # pool >1 donor (GSE206306: 10 units, 11 kidneys) has no donor nesting -> donor left NaN.
    nb = pd.read_csv(f"{OUT_T}/90b_new_cohort_validation_persample.csv")
    ti = pd.read_csv(f"{OUT_T}/89a_new_cohorts_tile_index.csv",
                     usecols=["cohort", "accession", "sample", "donor"])
    for c in NEW_COHORTS:
        d = nb[(nb.cohort == c) & (nb.model == "dan_d256")].copy()
        assert len(d) > 0 and len(d) == d["sample"].nunique(), \
            f"{c}: 90b per-sample table is not one row per sample"
        m = ti[ti.cohort == c][["accession", "donor"]].drop_duplicates()
        multi = m.groupby("accession").donor.nunique()
        if (multi > 1).any():                      # slides pool several kidneys -> no nesting
            d["donor"] = np.nan
        else:
            d = d.merge(m, left_on="sample", right_on="accession", how="left")
            assert d.donor.notna().all(), f"{c}: a sample has no donor in the 89a tile index"
        rows.append(pd.DataFrame({"cohort": c, "slide": d["sample"].to_numpy(),
                                  "donor": d["donor"].to_numpy(),
                                  "spearman": d.spearman.to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    nested = out.groupby("cohort").donor.apply(lambda s: s.notna().all())
    assert out.loc[out.cohort.isin([c for c in nested.index if nested[c]]), "donor"].notna().all(), \
        "a nested cohort has a missing donor"
    return out


def new_cohort_structure():
    """Units, kidneys and donor nesting for the four new cohorts (from the 89a tile index)."""
    ti = pd.read_csv(f"{OUT_T}/89a_new_cohorts_tile_index.csv",
                     usecols=["cohort", "accession", "sample", "donor"])
    rows = []
    for c in NEW_COHORTS:
        g = ti[ti.cohort == c]
        per_s = g.groupby("sample").donor.nunique()
        per_d = g.groupby("donor")["sample"].nunique()
        rows.append(dict(cohort=c, n_spots=int(len(g)), n_units=int(g["sample"].nunique()),
                         n_donors=int(g.donor.nunique()),
                         units_pooling_multiple_donors=int((per_s > 1).sum()),
                         donors_with_multiple_units=int((per_d > 1).sum()),
                         donor_nests_in_unit=bool((per_s == 1).all())))
    return pd.DataFrame(rows)


def hier_boot(g, n=N_BOOT, seed=SEED):
    """95 % CI of the donor-level median: resample donors, then slides within donor."""
    rng = np.random.default_rng(seed)
    by = [d.spearman.to_numpy() for _, d in g.groupby("donor")]
    k = len(by)
    med = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, k, k)
        donor_means = [np.mean(rng.choice(by[j], len(by[j]), replace=True)) for j in pick]
        med[i] = np.median(donor_means)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def icc(g):
    """Between-donor share of slide-level variance (one-way random-effects ANOVA)."""
    grp = [d.spearman.to_numpy() for _, d in g.groupby("donor") if len(d) > 1]
    if len(grp) < 2:
        return np.nan
    n = sum(len(v) for v in grp)
    k = len(grp)
    s1 = sum(v.sum() for v in grp)
    s2 = sum((v ** 2).sum() for v in grp)
    ss_between = sum(v.sum() ** 2 / len(v) for v in grp) - s1 ** 2 / n
    msb = ss_between / (k - 1)
    msw = (s2 - sum(v.sum() ** 2 / len(v) for v in grp)) / (n - k)
    m = np.mean([len(v) for v in grp])
    return float((msb - msw) / (msb + (m - 1) * msw))


def main():
    st = slide_table()
    rows, per = [], []
    for c, g in st.groupby("cohort", sort=False):
        if g.donor.isna().any():
            # capture units pool several donors (GSE206306) -> no donor nesting, unit level only
            assert g.donor.isna().all(), f"{c}: partial donor map"
            rows.append(dict(
                cohort=c, n_slides=int(len(g)), n_donors=np.nan, slides_per_donor=np.nan,
                slide_median=round(float(g.spearman.median()), 4),
                donor_median=np.nan, donor_min=np.nan, donor_max=np.nan,
                donors_positive="", sign_p_donor=np.nan,
                boot_ci_lo_donor=np.nan, boot_ci_hi_donor=np.nan, icc_between_donor=np.nan))
            continue
        per_d = g.groupby("donor").agg(n_slides=("spearman", "size"),
                                       mean_spearman=("spearman", "mean")).reset_index()
        per_d.insert(0, "cohort", c)
        per.append(per_d)
        dm = per_d.mean_spearman.to_numpy()
        lo, hi = hier_boot(g)
        n_pos = int((dm > 0).sum())
        rows.append(dict(
            cohort=c, n_slides=int(len(g)), n_donors=int(len(dm)),
            slides_per_donor=round(len(g) / len(dm), 2),
            slide_median=round(float(g.spearman.median()), 4),
            donor_median=round(float(np.median(dm)), 4),
            donor_min=round(float(dm.min()), 4), donor_max=round(float(dm.max()), 4),
            donors_positive=f"{n_pos}/{len(dm)}",
            sign_p_donor=float(stats.binomtest(n_pos, len(dm), 0.5, alternative="greater").pvalue),
            boot_ci_lo_donor=round(lo, 4), boot_ci_hi_donor=round(hi, 4),
            icc_between_donor=round(icc(g), 3) if len(dm) < len(g) else np.nan))
    summ = pd.DataFrame(rows)
    summ["n_donors"] = summ["n_donors"].astype("Int64")   # integer where known, <NA> where not nested
    pd.concat(per, ignore_index=True).to_csv(f"{OUT_T}/84a_donor_level_per_donor.csv", index=False)
    summ.to_csv(f"{OUT_T}/84a_donor_level_inference.csv", index=False)
    print(summ.to_string(index=False))

    stc = new_cohort_structure()
    stc.to_csv(f"{OUT_T}/84a_new_cohort_donor_structure.csv", index=False)
    print("\n" + stc.to_string(index=False))

    p7 = pd.read_csv(f"{OUT_T}/77d_gse307817_validation_persample.csv")
    w = pd.read_csv(f"{OUT_T}/77b_gse307817_tile_index.csv")[["accession", "donor"]].drop_duplicates()
    pair_tables = {}
    for comparator in ["zero_shot_kpmp", "zero_shot_pooled"]:
        piv = (p7[p7.model.isin([comparator, "dan_d256"])]
               .merge(w, left_on="sample", right_on="accession", how="left")
               .pivot_table(index=["donor", "sample"], columns="model", values="spearman")
               .groupby("donor").mean())
        diff = piv["dan_d256"] - piv[comparator]
        print(f"\nGSE307817 {comparator} paired at donor (block) level, n = {len(diff)} blocks")
        print(pd.concat([piv.round(3), diff.round(3).rename("delta")], axis=1).to_string())
        sp = stats.binomtest(int((diff > 0).sum()), len(diff), 0.5, alternative="greater").pvalue
        print(f"blocks improved {(diff > 0).sum()}/{len(diff)} · sign p = {sp:.4f}"
              f" · median delta {diff.median():+.3f}")
        pair_tables[comparator] = (pd.concat([piv.round(4), diff.round(4).rename("delta")], axis=1)
                                   .reset_index())
        pair_tables[comparator]["sign_p_donor_blocks"] = float(sp)
        pair_tables[comparator]["median_delta"] = round(float(diff.median()), 4)

    paired = pair_tables["zero_shot_kpmp"]
    pooled = pair_tables["zero_shot_pooled"][["donor", "zero_shot_pooled", "delta",
                                               "sign_p_donor_blocks", "median_delta"]]
    pooled.columns = ["donor", "zero_shot_pooled", "delta_pooled",
                      "sign_p_donor_blocks_pooled", "median_delta_pooled"]
    paired.merge(pooled, on="donor", validate="one_to_one").to_csv(
        f"{OUT_T}/84a_donor_level_paired_gse307817.csv", index=False)


if __name__ == "__main__":
    main()
