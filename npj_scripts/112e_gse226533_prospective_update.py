#!/usr/bin/env python3
"""112e_gse226533_prospective_update.py — ten-cohort feasibility update after frozen 112d outcomes."""
from pathlib import Path
import importlib
import numpy as np,pandas as pd
from scipy import stats
import fig_common as FC
from config import NPJ_TABLES,SEED
import matplotlib.pyplot as plt
OUT_T=Path(NPJ_TABLES);N_BOOT=10000

def new_row():
    scores=pd.read_csv(OUT_T/"112b_gse226533_spot_scores.csv");summary=pd.read_csv(OUT_T/"112b_gse226533_sample_summary.csv")
    models=pd.read_csv(OUT_T/"112d_gse226533_validation_summary.csv").set_index("model");rel=pd.read_csv(OUT_T/"112d_gse226533_reliability.csv")
    split=float(rel.split_half_r.median());fixed=float(models.loc["dan_fixed_d256_lam1","spearman_per_sample_median"])
    ridge=float(models.loc["zero_shot_pooled","spearman_per_sample_median"]);ref=float(models.loc["within_LODO","spearman_per_sample_median"])
    counts=scores.groupby("sample").total_counts.median();genes=scores.groupby("sample").n_genes.median()
    iqr=scores.groupby("sample").score_full_resid.quantile(.75)-scores.groupby("sample").score_full_resid.quantile(.25)
    high_r=ref>=.35;high_d=fixed>=.35
    quadrant="reference_high_dan_high" if high_r and high_d else "reference_high_dan_low" if high_r else "reference_low_dan_high" if high_d else "reference_low_dan_low"
    programme=summary.n_up+summary.n_down
    return dict(cohort="GSE226533",role="prospective_external_small",n_model_sections=2,n_model_donors=2,
        dan_fixed_median=fixed,pooled_ridge_median=ridge,adapted_minus_ridge=fixed-ridge,within_cohort_reference=ref,
        reference_unit="section_donor_folds",reference_at_or_above_0_35=high_r,dan_at_or_above_0_35=high_d,
        evidence_status="prospective_two_donor_descriptive",fixed_source="112d_gse226533_validation_summary.csv",
        ridge_source="112d_gse226533_validation_summary.csv",reference_source="112d_gse226533_validation_summary.csv",
        caveat="Two human AKI donors; exact sign-test floor 0.5; between-section endpoint omitted.",
        n_reliability_sections=2,split_half_r=split,spearman_brown_reliability=2*split/(1+split),reliability_scope="matched_model_sections",
        reliability_source="112d_gse226533_reliability.csv",n_molecular_sections=2,n_spots_pseudospots=len(scores),
        programme_genes_min=int(programme.min()),programme_genes_max=int(programme.max()),programme_coverage_min=float(programme.min()/760),
        programme_coverage_max=float(programme.max()/760),median_section_counts=float(counts.median()),median_section_detected_genes=float(genes.median()),
        median_section_score_sd=float(summary.sd_score_resid.median()),min_section_score_sd=float(summary.sd_score_resid.min()),
        max_section_score_sd=float(summary.sd_score_resid.max()),median_section_score_iqr=float(iqr.median()),
        median_depth_rho=float(summary.depth_rho.median()),max_abs_depth_rho=float(summary.depth_rho.abs().max()),
        median_moran_i=float(summary.morans_I_full.median()),n_sections_moran=2,feasibility_quadrant=quadrant)

def main():
    base=pd.read_csv(OUT_T/"110a_prospective_feasibility_cohorts.csv");assert "GSE226533" not in set(base.cohort)
    row=new_row();cohorts=pd.concat([base,pd.DataFrame([row])[base.columns]],ignore_index=True)
    assert len(cohorts)==10 and cohorts.n_model_sections.sum()==98
    x=cohorts.within_cohort_reference.to_numpy(float);y=cohorts.dan_fixed_median.to_numpy(float)
    rng=np.random.default_rng(SEED);values=[]
    for _ in range(N_BOOT):
        idx=rng.integers(0,len(x),len(x))
        if len(np.unique(x[idx]))>1 and len(np.unique(y[idx]))>1:values.append(stats.spearmanr(x[idx],y[idx]).statistic)
    external=cohorts[cohorts.role!="development"];q=cohorts.feasibility_quadrant.value_counts().to_dict()
    new=cohorts[cohorts.cohort.isin(["GSE333529","GSE226533"])]
    concordant=int((new.reference_at_or_above_0_35==new.dan_at_or_above_0_35).sum())
    association=pd.DataFrame([dict(n_cohorts=10,spearman_reference_vs_dan=float(stats.spearmanr(x,y).statistic),
        bootstrap_ci_lo=float(np.percentile(values,2.5)),bootstrap_ci_hi=float(np.percentile(values,97.5)),
        n_non_development=len(external),spearman_non_development=float(stats.spearmanr(external.within_cohort_reference,external.dan_fixed_median).statistic),
        n_reference_high_dan_high=q.get("reference_high_dan_high",0),n_reference_low_dan_low=q.get("reference_low_dan_low",0),
        n_discordant=int((cohorts.reference_at_or_above_0_35!=cohorts.dan_at_or_above_0_35).sum()),
        prospective_new_cohorts=2,prospective_concordant_cohorts=concordant,
        confirmatory_status="2_of_minimum_5_new_cohorts; full prospective validation incomplete")])
    cohorts.to_csv(OUT_T/"112e_prospective_feasibility_cohorts.csv",index=False);association.to_csv(OUT_T/"112e_prospective_feasibility_association.csv",index=False)
    FC.journal_style(base=6.5);fig,ax=plt.subplots(figsize=(5.2,4.2));FC.bar_line(ax);FC.bar_line(ax,horiz=True)
    old=cohorts[~cohorts.cohort.isin(["GSE333529","GSE226533"])]
    ax.scatter(old.within_cohort_reference,old.dan_fixed_median,s=25,color="0.65",edgecolor="white",linewidth=.4,label="previous eight")
    for cohort,color,label in [("GSE333529",FC.M_FIX,"GSE333529"),("GSE226533",FC.M_POOL,"GSE226533")]:
        r=cohorts[cohorts.cohort==cohort].iloc[0];ax.scatter(r.within_cohort_reference,r.dan_fixed_median,s=70,marker="*",color=color,edgecolor="white",linewidth=.5,label=label,zorder=4)
    ax.set_xlabel("within-cohort empirical reference");ax.set_ylabel("fixed DAN per-section Spearman");ax.legend(frameon=False,fontsize=5.2,loc="lower right")
    FC.save(fig,"112e_prospective_feasibility_update",tight=True)
    print(association.round(6).to_string(index=False));print(pd.DataFrame([row])[["cohort","dan_fixed_median","pooled_ridge_median","within_cohort_reference","split_half_r","feasibility_quadrant"]].round(5).to_string(index=False))
if __name__=="__main__":main()
