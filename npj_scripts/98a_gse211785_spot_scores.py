#!/usr/bin/env python3
"""
98a_gse211785_spot_scores.py — frozen 760-gene programme scores for the 14 GSE211785 HK samples.

The deposited RDS was double-gzip wrapped. A lossless dgCMatrix export under npj_obj/GSE211785 is
checked against the ST metadata: 12,511 unique genes and 37,143 spots, with exact spot order and
14 matching HK sample IDs. Counts are raw non-negative integers. The estimator is unchanged:
UCell signed score, MAXRANK 1500, seed 0 tie-break, maxU=n*MAXRANK, slope-only depth correction,
minimum 200 counts. HK identity is the biological sample/donor key supported by the primary paper's
14 Visium kidneys; unresolved GSM-to-HK mapping is not guessed and is not needed for modelling.

Outputs: npj_tables/98a_gse211785_spot_scores.csv and 98a_gse211785_sample_summary.csv.
Env: /home/meng/envs/sidish_env/bin/python.
Parallelism: not used; one sparse matrix is scored in sequential chunks to bound memory.
"""
from __future__ import annotations

import gzip
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

from config import DATASET, NPJ_OBJ, OUT_T, P1_TABLES

GSE = Path(DATASET) / "GSE211785"
OBJ = Path(NPJ_OBJ) / "GSE211785"
PROG = Path(P1_TABLES) / "31c_conserved_program.csv"
MIN_COUNTS_SPOT = 200
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]


def load_ucell():
    path = Path(__file__).with_name("77a_gse307817_spot_scores.py")
    spec = importlib.util.spec_from_file_location("frozen_ucell", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ucell_pair


def read_lines(path):
    with gzip.open(path, "rt") as handle:
        return [line.strip() for line in handle if line.strip()]


def main():
    start = time.time()
    genes = read_lines(OBJ / "counts_genes.txt.gz")
    spots = read_lines(OBJ / "counts_spots.txt.gz")
    metadata = pd.read_csv(GSE / "GSE211785_ST_metadata.txt.gz", sep=None, engine="python")
    assert spots == metadata["Unnamed: 0"].astype(str).tolist()
    assert len(genes) == len(set(genes)) == 12511
    assert len(spots) == len(set(spots)) == 37143
    assert metadata["orig.ident"].nunique() == 14
    sample_status = metadata.drop_duplicates("orig.ident")["Status"].value_counts().to_dict()
    assert sample_status == {"Disease": 11, "Control": 3}

    matrix = scipy.io.mmread(OBJ / "counts_matrix.mtx").tocsr().astype(np.float32)
    assert matrix.shape == (len(genes), len(spots))
    assert matrix.nnz == 66045289 and matrix.data.min() >= 0
    assert np.equal(matrix.data, np.floor(matrix.data)).all()
    C = matrix.T
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = total >= MIN_COUNTS_SPOT
    print(f"Raw counts: {C.shape[0]} spots x {C.shape[1]} genes; retain {keep.sum()} >= 200 counts")

    programme = pd.read_csv(PROG)
    up = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    gene_to_index = {gene: i for i, gene in enumerate(genes)}
    up_found = [g for g in up if g in gene_to_index]
    down_found = [g for g in down if g in gene_to_index]
    immune_found = [g for g in IMMUNE if g in gene_to_index]

    def mask(gene_list):
        out = np.zeros(C.shape[1], bool)
        out[[gene_to_index[g] for g in gene_list]] = True
        return out

    ucell_pair = load_ucell()
    su, sd, si = ucell_pair(C[keep], [mask(up_found), mask(down_found), mask(immune_found)])
    full = (su - sd).astype(float)
    log_counts = np.log1p(total[keep])
    centred = log_counts - log_counts.mean()
    slope = np.polyfit(log_counts, full, 1)[0]
    residual = full - slope * centred
    detected = np.asarray((C[keep] > 0).sum(1)).ravel().astype(np.int32)
    retained = metadata.loc[keep].copy().reset_index(drop=True)
    sample = retained["orig.ident"].astype(str).to_numpy()
    out = pd.DataFrame({
        "accession": sample,
        "gsm": "",
        "sample": sample,
        "donor": retained["orig.ident"].str.replace("_ST", "", regex=False).to_numpy(),
        "condition": retained["Status"].astype(str).to_numpy(),
        "barcode": retained["Unnamed: 0"].astype(str).str.replace(r"_[0-9]+$", "", regex=True).to_numpy(),
        "total_counts": total[keep],
        "n_genes": detected,
        "score_full": full,
        "score_full_resid": residual,
        "score_immune": si.astype(float),
    })
    summary = out.groupby(["accession", "sample", "donor", "condition"], as_index=False).agg(
        n_spots=("barcode", "size"), mean_score=("score_full", "mean"),
        mean_score_resid=("score_full_resid", "mean"), sd_score_resid=("score_full_resid", "std"))
    summary["n_up"] = len(up_found)
    summary["n_down"] = len(down_found)
    depth = out.groupby("accession").apply(
        lambda x: stats.spearmanr(x.score_full, np.log1p(x.total_counts)).statistic,
        include_groups=False).rename("depth_rho")
    summary = summary.merge(depth, on="accession", validate="one_to_one")
    out.to_csv(Path(OUT_T) / "98a_gse211785_spot_scores.csv", index=False)
    summary.to_csv(Path(OUT_T) / "98a_gse211785_sample_summary.csv", index=False)
    print(f"Programme coverage: up {len(up_found)}/{len(up)}, down {len(down_found)}/{len(down)}")
    print(summary.to_string(index=False))
    print(f"Done: {len(out)} spots, {out.donor.nunique()} HK donors, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
