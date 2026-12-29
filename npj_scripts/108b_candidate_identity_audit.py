#!/usr/bin/env python3
"""
108b_candidate_identity_audit.py — data-internal identity checks and final candidate gates.

Reproduces GSE300341 8-/16-µm pair comparisons without model outcomes. Outputs
108b_gse300341_binning_identity.csv and 108b_final_candidate_gates.csv. Env: spatial Python.
Sequential sparse-matrix operations; no GPU.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from config import DATASET, OUT_T

ROOT = Path(DATASET) / "GSE300341"
OUT_T = Path(OUT_T)


def load(sample):
    path = ROOT / sample
    with h5py.File(path / "filtered_feature_bc_matrix.h5") as handle:
        group = handle["matrix"]
        shape = tuple(group["shape"][:])
        matrix = sp.csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=shape)
        barcodes = np.array([x.decode() for x in group["barcodes"][:]])
    positions = pd.read_csv(path / "spatial" / "tissue_positions.csv").set_index("barcode").loc[barcodes]
    return sp.csr_matrix(matrix.T), positions


def compare(a, b):
    C8, p8 = load(a)
    C16, p16 = load(b)
    image_a = ROOT / a / "spatial" / "cytassist_image.tiff"
    image_b = ROOT / b / "spatial" / "cytassist_image.tiff"
    same_image = hashlib.sha256(image_a.read_bytes()).hexdigest() == hashlib.sha256(image_b.read_bytes()).hexdigest()
    factor = p8.array_col.max() + 1
    keys8 = (p8.array_row.to_numpy() // 2) * factor + (p8.array_col.to_numpy() // 2)
    keys16 = p16.array_row.to_numpy() * factor + p16.array_col.to_numpy()
    unique8, inverse8 = np.unique(keys8, return_inverse=True)
    unique16 = np.unique(keys16)
    aggregation = sp.csr_matrix((np.ones(len(inverse8)), (inverse8, np.arange(len(inverse8)))),
                                shape=(len(unique8), len(inverse8)))
    aggregate = (aggregation @ C8).tocsr()
    common, index8, index16 = np.intersect1d(unique8, unique16, return_indices=True)
    x = aggregate[index8].toarray()
    y = C16[index16].toarray()
    gene_x, gene_y = x.sum(0), y.sum(0)
    return dict(sample_8um=a, sample_16um=b, byte_identical_cytassist_image=same_image,
                n_bins_8um=C8.shape[0], n_bins_16um=C16.shape[0], n_common_aggregated_bins=len(common),
                all_16um_bins_matched=len(common) == C16.shape[0],
                exact_aggregated_matrix=bool(np.array_equal(x, y)),
                gene_total_pearson=float(np.corrcoef(gene_x, gene_y)[0, 1]),
                total_counts_8um=int(C8.sum()), total_counts_16um=int(C16.sum()),
                total_count_ratio=float(C16.sum() / C8.sum()),
                interpretation="technical_binning_replicates_pending_contrary_sample_map")


def main():
    pairs = [compare("CAD1_st", "CAD2_st"), compare("Normal1_st", "Normal2_st")]
    identity = pd.DataFrame(pairs)
    assert identity.byte_identical_cytassist_image.all() and identity.all_16um_bins_matched.all()
    assert (identity.gene_total_pearson > 0.99999).all()
    identity.to_csv(OUT_T / "108b_gse300341_binning_identity.csv", index=False)
    gates = pd.DataFrame([
        dict(accession="GSE333529", verified_patients=4, analysis_units=4,
             gate="ELIGIBLE_FOUR_DONOR_EXTERNAL", outcomes_allowed=True,
             reason="Four LN patient tissues P1–P4 confirmed by paper and Supplementary Table 4."),
        dict(accession="GSE300341", verified_patients=np.nan, analysis_units=2,
             gate="G1_BLOCKED_TECHNICAL_REPLICATES_MAP_UNRESOLVED", outcomes_allowed=False,
             reason="8-/16-µm pairs are technical replicates pending contrary map; paper eight biopsies versus four deposited files."),
        dict(accession="GSE302677", verified_patients=9, analysis_units=3,
             gate="G1_BLOCKED_GROUP_POOLED_MATRICES", outcomes_allowed=False,
             reason="Nine publication patients but three generic group matrices without patient suffixes."),
        dict(accession="GSE296821", verified_patients=2, analysis_units=2,
             gate="TECHNICAL_BLOCKED_LOUPE_ONLY", outcomes_allowed=False,
             reason="Images and custom Loupe files only; standalone counts/positions/scale absent."),
        dict(accession="GSE245870", verified_patients=np.nan, analysis_units=4,
             gate="TECHNICAL_FAIL_NO_H&E_GEOMETRY", outcomes_allowed=False,
             reason="Matrix files only; H&E/positions/scale absent."),
    ])
    assert gates.outcomes_allowed.sum() == 1
    gates.to_csv(OUT_T / "108b_final_candidate_gates.csv", index=False)
    print(identity.round(7).to_string(index=False))
    print(gates.to_string(index=False))


if __name__ == "__main__":
    main()
