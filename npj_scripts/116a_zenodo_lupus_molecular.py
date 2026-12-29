#!/usr/bin/env python3
"""
116a_zenodo_lupus_molecular.py — frozen programme scoring/reliability for six new donors.

Excludes external Ctrl8 before scoring. Uses raw integer H5AD counts, publication-verified donor mapping,
unchanged UCell/MAXRANK1500/seed0/slope-only residual and 70a split-half estimator with positive control.
No H&E tile, feature, prediction or model outcome is produced; image/scale gates remain blocked.
Env: spatial Python; three section threads with single-threaded BLAS.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from config import NPJ_OBJ, NPJ_TABLES, P1_TABLES, SEED

SOURCE = Path(NPJ_OBJ) / "Zenodo15868389" / "lupus_spatial_output.h5ad"
OUT_T = Path(NPJ_TABLES)
MIN_COUNTS = 200
N_JOBS = 3
DONORS = {"LN2", "LN3", "LN7", "LN8", "Ctrl1", "Ctrl2"}
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]
m77a = importlib.import_module("77a_gse307817_spot_scores")
m70a = importlib.import_module("70a_label_reliability")
m104a = importlib.import_module("104a_cohort_feasibility")


def positive_control(up, down):
    task = m70a.collect("GSE304669", up, down)[0]
    result = m70a.score_sample(task)
    observed = float(stats.spearmanr(result.y1, result.y2).statistic)
    reference = pd.read_csv(OUT_T / "70a_label_reliability_per_slide.csv")
    row = reference[(reference.cohort == "GSE304669") & (reference.gsm == task[1])]
    expected = float(row.split_half_r.iloc[0])
    difference = abs(observed - expected)
    assert difference <= 0.000051
    pd.DataFrame([dict(section=task[1], observed=observed, expected=expected,
                       absolute_difference=difference, passed=True)]).to_csv(
        OUT_T / "116a_zenodo15868389_positive_control.csv", index=False)


def process(batch, C, obs, symbols, up, down):
    C = C.tocsr().astype(np.float32)
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = total >= MIN_COUNTS
    C = C[keep].tocsr()
    obs = obs.iloc[np.where(keep)[0]].copy()
    total = total[keep]
    assert len(obs) >= 100 and (obs.in_tissue.to_numpy() == 1).all()
    assert np.equal(C.data, np.floor(C.data)).all() and C.data.min(initial=0) >= 0
    row_geometry_rho = float(stats.spearmanr(obs.array_row, obs.x_pixel).statistic)
    col_geometry_rho = float(stats.spearmanr(obs.array_col, obs.y_pixel).statistic)
    assert abs(row_geometry_rho) > 0.99 and abs(col_geometry_rho) > 0.99
    gene_to_index = {gene: index for index, gene in enumerate(symbols)}
    up_found = [gene for gene in up if gene in gene_to_index]
    down_found = [gene for gene in down if gene in gene_to_index]
    immune_found = [gene for gene in IMMUNE if gene in gene_to_index]

    def mask(genes):
        out = np.zeros(C.shape[1], bool)
        out[[gene_to_index[gene] for gene in genes]] = True
        return out

    su, sd, si = m77a.ucell_pair(C, [mask(up_found), mask(down_found), mask(immune_found)], seed=SEED)
    full = (su - sd).astype(float)
    log_counts = np.log1p(total)
    slope = np.polyfit(log_counts, full, 1)[0]
    residual = full - slope * (log_counts - log_counts.mean())
    sample = str(obs.new_patients.iloc[0])
    donor = sample.split("_")[0]
    assert donor in DONORS and obs.new_patients.astype(str).nunique() == 1
    barcodes = pd.Index(obs.index.astype(str)).str.split("_").str[0]
    assert barcodes.nunique() == len(barcodes)
    spots = pd.DataFrame({
        "accession": batch,
        "sample": sample,
        "donor": donor,
        "condition": "LN" if donor.startswith("LN") else "Control",
        "barcode": barcodes,
        "array_row": obs.array_row.to_numpy(int),
        "array_col": obs.array_col.to_numpy(int),
        "pxl_row": obs.x_pixel.to_numpy(float),
        "pxl_col": obs.y_pixel.to_numpy(float),
        "total_counts": total,
        "n_genes": np.asarray((C > 0).sum(1)).ravel().astype(int),
        "score_full": full,
        "score_full_resid": residual,
        "score_immune": si.astype(float),
    })
    moran = m104a.morans_i(residual, spots[["pxl_row", "pxl_col"]].to_numpy(float))
    y1, y2 = m70a.half_scores(C, symbols, up, down, SEED)
    reliability = float(stats.spearmanr(y1, y2).statistic)
    assert np.isfinite(reliability)
    summary = dict(accession=batch, sample=sample, donor=donor, condition=spots.condition.iloc[0],
                   n_input_spots=int(len(keep)), n_spots=len(spots), n_excluded_min_counts=int((~keep).sum()),
                   n_up=len(up_found), n_down=len(down_found), mean_score=float(full.mean()),
                   mean_score_resid=float(residual.mean()), sd_score_resid=float(np.std(residual, ddof=1)),
                   depth_rho=float(stats.spearmanr(full, log_counts).statistic), morans_I_full=moran,
                   array_row_pixel_rho=row_geometry_rho, array_col_pixel_rho=col_geometry_rho,
                   split_half_r=reliability)
    print(f"{batch}: {sample}/{donor}, n={len(spots)}, up={len(up_found)}, down={len(down_found)}, "
          f"SD={summary['sd_score_resid']:.4f}, reliability={reliability:.4f}", flush=True)
    return spots, summary


def main():
    programme = pd.read_csv(P1_TABLES / "31c_conserved_program.csv")
    up = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    positive_control(up, down)
    data = ad.read_h5ad(SOURCE, backed="r")
    keep = (data.obs.source.astype(str) == "our") & (data.obs.batch.astype(str) != "bio")
    assert int(keep.sum()) == 6410
    selected = data[keep.to_numpy()].to_memory()
    assert selected.obs.source.astype(str).eq("our").all()
    assert selected.obs.new_patients.astype(str).str.split("_").str[0].isin(DONORS).all()
    symbols = selected.var_names.astype(str).to_numpy()
    batches = sorted(selected.obs.batch.astype(str).unique())
    assert len(batches) == 11
    tasks = []
    for batch in batches:
        indices = np.where(selected.obs.batch.astype(str).to_numpy() == batch)[0]
        tasks.append((batch, selected.X[indices], selected.obs.iloc[indices].copy(), symbols, up, down))
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=N_JOBS, backend="threading")(
        delayed(process)(*task) for task in tasks)
    spots = pd.concat([result[0] for result in results], ignore_index=True)
    summary = pd.DataFrame([result[1] for result in results]).sort_values("accession")
    assert len(spots) == int(summary.n_spots.sum()) and spots.donor.nunique() == 6
    spots.to_csv(OUT_T / "116a_zenodo15868389_spot_scores.csv", index=False)
    summary.to_csv(OUT_T / "116a_zenodo15868389_sample_summary.csv", index=False)
    image_gate = summary[["accession", "sample", "donor"]].copy()
    image_gate["pixel_coordinates_present"] = True
    image_gate["h5ad_uns_spatial_entries"] = 0
    image_gate["h5ad_embedded_hne_present"] = False
    image_gate["scalefactors_present"] = False
    image_gate["status"] = "BLOCKED_MISSING_H&E_AND_PHYSICAL_SCALEFACTORS"
    image_gate["required_input"] = image_gate.accession + ": registered H&E plus scalefactors JSON"
    image_gate.to_csv(OUT_T / "116a_zenodo15868389_image_gate.csv", index=False)
    manifest = {
        "completed_at": datetime.now().astimezone().isoformat(),
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "n_input_new_spots": 6410,
        "n_retained_spots": len(spots),
        "n_capture_units": len(summary),
        "n_donors": int(spots.donor.nunique()),
        "external_ctrl8_spots_excluded_before_scoring": 3002,
        "min_counts": MIN_COUNTS,
        "ucell_maxrank": 1500,
        "seed": SEED,
        "reliability_positive_control_passed": True,
        "model_outcomes_computed": False,
        "image_gate_open": False,
        "median_split_half_r": float(summary.split_half_r.median()),
        "programme_genes_detected": int(summary.n_up.iloc[0] + summary.n_down.iloc[0]),
    }
    (OUT_T / "116a_zenodo15868389_molecular_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.round(5).to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
