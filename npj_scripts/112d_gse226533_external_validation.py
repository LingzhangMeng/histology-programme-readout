#!/usr/bin/env python3
"""112d_gse226533_external_validation.py — post-freeze two-donor evaluation plus split-half QC."""
from __future__ import annotations
import gzip,hashlib,importlib,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,scipy.io,scipy.sparse as sp
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import fig_common as FC
from config import DATASET,NPJ_OBJ,NPJ_TABLES,P1_TABLES,SEED
OUT_T=Path(NPJ_TABLES);ROOT=Path(DATASET)/"GSE226533";ALPHAS=np.logspace(-1,4,11)
MODELS=["zero_shot_kpmp","zero_shot_pooled","dan_fixed_d256_lam1","within_LODO"]
LABELS={"zero_shot_kpmp":"KPMP ridge","zero_shot_pooled":"pooled ridge","dan_fixed_d256_lam1":"fixed DAN","within_LODO":"within reference"}
m109e=importlib.import_module("109e_gse333529_external_validation");m109a=importlib.import_module("109a_gse333529_spot_scores")
m70a=importlib.import_module("70a_label_reliability");m109a.GSE=ROOT

def reliability(scores,up,down):
    rows=[]
    for prefix in sorted(scores.accession.unique()):
        expected=scores[scores.accession==prefix].reset_index(drop=True)
        with gzip.open(ROOT/f"{prefix}_matrix.mtx.gz","rb") as h:matrix=scipy.io.mmread(h).tocsc()
        bc=pd.read_csv(ROOT/f"{prefix}_barcodes.tsv.gz",header=None)[0].astype(str).to_numpy()
        feat=pd.read_csv(ROOT/f"{prefix}_features.tsv.gz",sep="\t",header=None);symbols=feat[1].astype(str).to_numpy()
        C=sp.csr_matrix(matrix.T.astype(np.float32));pos=m109a.read_positions(ROOT/f"{prefix}_tissue_positions.csv.gz").set_index("barcode")
        common=pd.Index(bc).intersection(pos.index);C=C[pd.Index(bc).get_indexer(common)];pos=pos.loc[common]
        total=np.asarray(C.sum(1)).ravel();keep=(total>=200)&(pos.in_tissue.to_numpy()==1);C=C[keep].tocsr()
        retained=pos.index.astype(str).to_numpy()[keep]
        assert retained.tolist()==expected.barcode.astype(str).tolist()
        np.testing.assert_array_equal(np.asarray(C.sum(1)).ravel(),expected.total_counts.to_numpy())
        assert np.equal(C.data,np.floor(C.data)).all()
        y1,y2=m70a.half_scores(C,symbols,up,down,SEED)
        from scipy import stats
        rows.append(dict(cohort="GSE226533",section=expected["sample"].iloc[0],n_spots=len(expected),split_half_r=float(stats.spearmanr(y1,y2).statistic)))
    return pd.DataFrame(rows)

def figure(per_tables,paired):
    FC.journal_style(base=6.4);fig,axes=plt.subplots(1,2,figsize=(5.5,2.65))
    colors={"zero_shot_kpmp":FC.M_ZERO,"zero_shot_pooled":FC.M_POOL,"dan_fixed_d256_lam1":FC.M_FIX,"within_LODO":FC.M_CEIL}
    donors=sorted(per_tables["dan_fixed_d256_lam1"].donor);ax=axes[0];FC.bar_line(ax);ax.axhline(0,color="0.8",lw=.5)
    for model in MODELS:
        per=per_tables[model].set_index("donor").loc[donors]
        ax.plot(range(len(donors)),per.spearman,"o-",ms=4,lw=.8,color=colors[model],label=LABELS[model])
    ax.set_xticks(range(len(donors)));ax.set_xticklabels(donors);ax.set_ylabel("within-section Spearman")
    ax.legend(frameon=True,fontsize=5.2,loc="lower left",edgecolor="none",facecolor="white");FC.panel(ax,"a",x=-.18,y=1.05)
    ax=axes[1];deltas=paired.set_index("donor").loc[donors,"delta"]
    ax.bar(range(len(donors)),deltas,color=[FC.M_FIX if x>0 else FC.M_POOL for x in deltas],width=.55)
    ax.axhline(0,color="0.6",lw=.6);ax.set_xticks(range(len(donors)));ax.set_xticklabels(donors);ax.set_ylabel("fixed DAN − pooled ridge")
    head=paired[paired.donor.isna()].iloc[0];ax.set_title(f"median Δ={head.median_delta:.3f}; p={head.exact_one_sided_sign_p:.3f}",loc="right",fontsize=5.2,color="0.35")
    FC.panel(ax,"b",x=-.18,y=1.05);fig.subplots_adjust(left=.08,right=.995,bottom=.17,top=.88,wspace=.4)
    FC.save(fig,"112d_gse226533_external_validation",tight=False)

def main():
    freeze=json.loads((OUT_T/"112c_gse226533_prediction_freeze.json").read_text());path=OUT_T/freeze["prediction_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==freeze["sha256"]
    predictions=pd.read_csv(path);index=pd.read_csv(OUT_T/"112b_gse226533_tile_index.csv")
    labels=index[["accession","sample","donor","barcode","condition","score_full_resid"]]
    predictions=predictions.merge(labels,on=["accession","sample","donor","barcode"],validate="many_to_one")
    y=index.score_full_resid.to_numpy(float);donors=index.donor.to_numpy();E=np.load(Path(NPJ_OBJ)/"GSE226533/feats/phikon_raw.npy").astype(np.float32)
    reference=np.empty(len(index))
    for donor in np.unique(donors):
        train,test=donors!=donor,donors==donor;scaler=StandardScaler().fit(E[train])
        model=RidgeCV(alphas=ALPHAS).fit(scaler.transform(E[train]),y[train]);reference[test]=model.predict(scaler.transform(E[test]))
    within=index[["accession","sample","donor","barcode","tile_row","condition","score_full_resid"]].copy();within.insert(0,"model","within_LODO");within["prediction"]=reference
    predictions=pd.concat([predictions,within[predictions.columns]],ignore_index=True)
    summaries=[];per_tables={};means={}
    for model in MODELS:
        met,per,mean=m109e.metrics(predictions[predictions.model==model]);met["between_sample"]=np.nan
        met.update(model=model,model_label=LABELS[model],endpoint_status="frozen_external_two_donor_descriptive")
        summaries.append(met);per_tables[model]=per;means[model]=mean
    fixed=per_tables["dan_fixed_d256_lam1"].set_index("donor").spearman;ridge=per_tables["zero_shot_pooled"].set_index("donor").spearman
    delta=(fixed-ridge).dropna();stats_row=m109e.paired_stats(delta.to_numpy())
    paired=pd.DataFrame([dict(comparison="dan_fixed_d256_lam1 vs zero_shot_pooled",donor=None,delta=np.nan,**stats_row)]+[
        dict(comparison="dan_fixed_d256_lam1 vs zero_shot_pooled",donor=d,delta=float(v)) for d,v in delta.items()])
    summary=pd.DataFrame(summaries);predictions.to_csv(OUT_T/"112d_gse226533_predictions.csv",index=False)
    summary.to_csv(OUT_T/"112d_gse226533_validation_summary.csv",index=False);paired.to_csv(OUT_T/"112d_gse226533_donor_paired.csv",index=False)
    programme=pd.read_csv(P1_TABLES/"31c_conserved_program.csv");up=sorted(set(programme.loc[programme.human_meta_t>0,"gene"].astype(str)));down=sorted(set(programme.loc[programme.human_meta_t<0,"gene"].astype(str)))
    scores=pd.read_csv(OUT_T/"112b_gse226533_spot_scores.csv");rel=reliability(scores,up,down);rel.to_csv(OUT_T/"112d_gse226533_reliability.csv",index=False)
    figure(per_tables,paired);print(summary.round(5).to_string(index=False));print(paired[paired.donor.isna()].round(6).to_string(index=False));print(rel.round(5).to_string(index=False))
if __name__=="__main__":main()
