#!/usr/bin/env python3
"""
109a_gse333529_spot_scores.py — frozen 760-gene programme scores for four verified LN patients.

Uses deposited P1–P4 labels and publication-verified rash status. Standard Visium spots are filtered
to in-tissue and >=200 counts, then scored with the unchanged UCell/MAXRANK1500/seed0/slope-only
residual estimator. No model outcome is computed. Outputs prefix 109a_. Env: spatial or sidish Python.
Parallelism: four sample workers with single-threaded BLAS.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

from config import DATASET, NPJ_TABLES, P1_TABLES, SEED

GSE = Path(DATASET) / "GSE333529"
OUT_T = Path(NPJ_TABLES)
MIN_COUNTS = 200
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]
RASH = {"P1": "active_CLE", "P2": "no_rash", "P3": "no_rash", "P4": "active_CLE"}
LN_CLASS = {"P1": "IV/V", "P2": "III/V", "P3": "IV/V", "P4": "IV"}
m77a = importlib.import_module("77a_gse307817_spot_scores")
m104a = importlib.import_module("104a_cohort_feasibility")


def read_positions(path):
    pos = pd.read_csv(path)
    if "barcode" not in pos:
        pos = pd.read_csv(path, header=None)
        pos.columns = ["barcode", "in_tissue", "array_row", "array_col",
                       "pxl_row_in_fullres", "pxl_col_in_fullres"]
    return pos


def process(prefix, up, down):
    matrix_path = GSE / f"{prefix}_matrix.mtx.gz"
    with gzip.open(matrix_path, "rb") as handle:
        matrix = scipy.io.mmread(handle).tocsc()
    barcodes = pd.read_csv(GSE / f"{prefix}_barcodes.tsv.gz", header=None)[0].astype(str).to_numpy()
    features = pd.read_csv(GSE / f"{prefix}_features.tsv.gz", sep="\t", header=None)
    symbols = features[1].astype(str).to_numpy()
    C = sp.csr_matrix(matrix.T.astype(np.float32))
    pos = read_positions(GSE / f"{prefix}_tissue_positions.csv.gz").set_index("barcode")
    common = pd.Index(barcodes).intersection(pos.index)
    C = C[pd.Index(barcodes).get_indexer(common)]
    pos = pos.loc[common]
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = (total >= MIN_COUNTS) & (pos.in_tissue.to_numpy() == 1)
    C = C[keep].tocsr()
    pos = pos.iloc[np.where(keep)[0]]
    total = total[keep]
    assert C.shape[0] >= 100 and np.equal(C.data, np.floor(C.data)).all()
    gene_to_index = {gene: i for i, gene in enumerate(symbols)}
    up_found = [g for g in up if g in gene_to_index]
    down_found = [g for g in down if g in gene_to_index]
    immune_found = [g for g in IMMUNE if g in gene_to_index]
    def mask(genes):
        out = np.zeros(C.shape[1], bool)
        out[[gene_to_index[g] for g in genes]] = True
        return out
    su, sd, si = m77a.ucell_pair(C, [mask(up_found), mask(down_found), mask(immune_found)], seed=SEED)
    full = (su - sd).astype(float)
    log_counts = np.log1p(total)
    slope = np.polyfit(log_counts, full, 1)[0]
    residual = full - slope * (log_counts - log_counts.mean())
    gsm, sample = prefix.split("_", 1)
    assert sample in RASH
    out = pd.DataFrame({
        "accession": prefix, "gsm": gsm, "sample": sample, "donor": sample,
        "condition": RASH[sample], "ln_class": LN_CLASS[sample], "barcode": pos.index.astype(str),
        "array_row": pos.array_row.to_numpy(int), "array_col": pos.array_col.to_numpy(int),
        "pxl_row": pos.pxl_row_in_fullres.to_numpy(float),
        "pxl_col": pos.pxl_col_in_fullres.to_numpy(float),
        "total_counts": total, "n_genes": np.asarray((C > 0).sum(1)).ravel().astype(int),
        "score_full": full, "score_full_resid": residual, "score_immune": si.astype(float),
    })
    moran = m104a.morans_i(residual, out[["pxl_row", "pxl_col"]].to_numpy(float))
    summary = dict(accession=prefix, gsm=gsm, sample=sample, donor=sample, condition=RASH[sample],
                   ln_class=LN_CLASS[sample], n_spots=len(out), n_up=len(up_found), n_down=len(down_found),
                   mean_score=float(full.mean()), mean_score_resid=float(residual.mean()),
                   sd_score_resid=float(np.std(residual, ddof=1)),
                   depth_rho=float(stats.spearmanr(full, log_counts).statistic), morans_I_full=moran)
    print(f"{prefix}: n={len(out)}, up={len(up_found)}, down={len(down_found)}, "
          f"SD={summary['sd_score_resid']:.4f}, depth={summary['depth_rho']:.3f}", flush=True)
    return out, summary


def main():
    programme = pd.read_csv(P1_TABLES / "31c_conserved_program.csv")
    up = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    prefixes = sorted(p.name.split("_tissue_positions")[0] for p in GSE.glob("*_tissue_positions.csv.gz"))
    assert len(prefixes) == 4 and {p.split("_", 1)[1] for p in prefixes} == set(RASH)
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=4)(delayed(process)(prefix, up, down) for prefix in prefixes)
    spots = pd.concat([r[0] for r in results], ignore_index=True)
    summary = pd.DataFrame([r[1] for r in results])
    annotation = summary[["accession", "gsm", "sample", "donor", "condition", "ln_class", "n_spots"]].copy()
    annotation["identity_evidence"] = "GEO title + primary paper + Supplementary Table 4; four patient tissues"
    spots.to_csv(OUT_T / "109a_gse333529_spot_scores.csv", index=False)
    summary.to_csv(OUT_T / "109a_gse333529_sample_summary.csv", index=False)
    annotation.to_csv(OUT_T / "109a_gse333529_sample_annotation.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Done: {len(spots)} spots, {spots.donor.nunique()} verified patients")


if __name__ == "__main__":
    main()
