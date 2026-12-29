#!/usr/bin/env python3
"""112c_gse226533_frozen_predictions.py — label-free KPMP/pooled ridge and fixed-DAN prediction freeze."""
from __future__ import annotations
import hashlib,importlib,json,time
from datetime import datetime
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from config import NPJ_OBJ,NPJ_TABLES
DEV=["KPMP","GSE250138","GSE304669"];ALPHAS=np.logspace(-1,4,11);SEEDS=[0,1,2,3,4]
OUT_T=Path(NPJ_TABLES)

def main():
    start=time.time();m90b=importlib.import_module("90b_new_cohort_validation");m77d=importlib.import_module("77d_gse307817_validation")
    source=m90b.load_dev();target=pd.read_csv(OUT_T/"112b_gse226533_tile_index.csv")
    target=target[["accession","sample","donor","barcode","tile_row"]].copy()
    E_target=np.load(Path(NPJ_OBJ)/"GSE226533/feats/phikon_raw.npy").astype(np.float32)
    assert len(target)==len(E_target) and target.donor.nunique()==2
    Xs_all=np.concatenate([source[c]["E"] for c in DEV]);ys_all=np.concatenate([source[c]["y"] for c in DEV])
    scaler=StandardScaler().fit(Xs_all);Xs=scaler.transform(Xs_all).astype(np.float32);Xt=scaler.transform(E_target).astype(np.float32)
    yz=((ys_all-ys_all.mean())/ys_all.std()).astype(np.float32);predictions={}
    ks=StandardScaler().fit(source["KPMP"]["E"]);kp=RidgeCV(alphas=ALPHAS).fit(ks.transform(source["KPMP"]["E"]),source["KPMP"]["y"])
    predictions["zero_shot_kpmp"]=kp.predict(ks.transform(E_target))
    pooled=RidgeCV(alphas=ALPHAS).fit(Xs,ys_all);predictions["zero_shot_pooled"]=pooled.predict(Xt)
    predictions["dan_fixed_d256_lam1"]=np.stack([m77d.train_dan(Xs,yz,Xt,Xt,lam=1.0,d=256,epochs=30,bs=1024,lr=1e-3,seed=s) for s in SEEDS]).mean(0)
    rows=[]
    for model,values in predictions.items():
        part=target.copy();part.insert(0,"model",model);part["prediction"]=values;rows.append(part)
    output=OUT_T/"112c_gse226533_frozen_predictions.csv";result=pd.concat(rows,ignore_index=True)
    assert len(result)==3*len(target) and "score_full_resid" not in result
    result.to_csv(output,index=False);sha=hashlib.sha256(output.read_bytes()).hexdigest()
    recipe=dict(accession="GSE226533",frozen_at=datetime.now().astimezone().isoformat(),prediction_file=output.name,sha256=sha,
                n_target_rows=len(target),n_target_donors=2,source_cohorts=DEV,source_rows=len(Xs_all),alphas=ALPHAS.tolist(),
                models=list(predictions),dan=dict(width=256,lam=1.0,epochs=30,lr=1e-3,weight_decay=1e-4,batch=1024,dropout=.1,seeds=SEEDS,ensemble="mean"),
                target_labels_in_prediction_file=False,elapsed_seconds=time.time()-start)
    (OUT_T/"112c_gse226533_prediction_freeze.json").write_text(json.dumps(recipe,indent=2)+"\n");print(json.dumps(recipe,indent=2))
if __name__=="__main__":main()
