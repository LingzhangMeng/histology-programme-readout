#!/usr/bin/env python3
"""
101a_mouse_extension_spot_scores.py — frozen mouse-ortholog programme scoring for two new cohorts.

GSE323994: four ethanol/CCl4 samples; animal independence is not explicit, so analysis_unit=sample.
GSE233512: four explicitly numbered normal/ischaemic mice (two per condition). The publication reports
additional sections not separately deposited; only these four GEO samples are analysed.

The 760-gene human programme is mapped with Tables/31a_orthologs.tsv. UCell MAXRANK 1500, seed 0,
maxU=n*MAXRANK, slope-only depth correction, minimum 200 counts and in_tissue=1 are unchanged.
Raw integer counts and metadata links are asserted. No model result is used for sample selection.

Outputs: npj_tables/101a_<cohort lower>_{spot_scores,sample_summary,ortholog_coverage}.csv.
Env: /home/meng/envs/sidish_env/bin/python. Parallelism: four sample workers.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

from config import DATASET, OUT_T, P1_TABLES
from geo_meta import read_series_matrix

COHORTS = ["GSE323994", "GSE233512"]
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]
MIN_COUNTS = 200


def ucell_helper():
    path = Path(__file__).with_name("88a_gse273978_spot_scores.py")
    spec = importlib.util.spec_from_file_location("frozen_mouse_ucell", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ucell_pair


def positions(prefix, directory):
    candidates = [directory / f"{prefix}_tissue_positions_list.csv.gz",
                  directory / f"{prefix}_tissue_positions.csv.gz"]
    path = next(p for p in candidates if p.exists())
    pos = pd.read_csv(path)
    if pos.columns[0] != "barcode":
        pos = pd.read_csv(path, header=None)
        pos.columns = ["barcode", "in_tissue", "array_row", "array_col",
                       "pxl_row_in_fullres", "pxl_col_in_fullres"]
    return pos.set_index("barcode")


def process(cohort, prefix, annotation, up, down, immune, ucell_pair):
    directory = Path(DATASET) / cohort
    path = directory / prefix
    matrix = scipy.io.mmread(str(path) + "_matrix.mtx.gz").tocsr()
    barcodes = pd.read_csv(str(path) + "_barcodes.tsv.gz", header=None)[0].astype(str).to_numpy()
    features = pd.read_csv(str(path) + "_features.tsv.gz", sep="\t", header=None)
    symbols = (features[1] if features.shape[1] > 1 else features[0]).astype(str).to_numpy()
    assert matrix.shape == (len(features), len(barcodes))
    assert matrix.data.min() >= 0 and np.equal(matrix.data, np.floor(matrix.data)).all()
    pos = positions(prefix, directory)
    common = pd.Index(barcodes).intersection(pos.index)
    C = sp.csr_matrix(matrix.T.astype(np.float32))[pd.Index(barcodes).get_indexer(common)]
    pos = pos.loc[common]
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = (total >= MIN_COUNTS) & (pos.in_tissue.to_numpy() == 1)
    C, pos, total = C[keep], pos.iloc[np.where(keep)[0]], total[keep]
    if len(total) < 100:
        print(f"{cohort}/{prefix}: excluded after QC, only {len(total)} spots", flush=True)
        return None, None
    gene_index = {gene: i for i, gene in enumerate(symbols)}
    up_found = [g for g in up if g in gene_index]
    down_found = [g for g in down if g in gene_index]
    immune_found = [g for g in immune if g in gene_index]

    def mask(genes):
        out = np.zeros(C.shape[1], bool)
        out[[gene_index[g] for g in genes]] = True
        return out

    su, sd, si = ucell_pair(C, [mask(up_found), mask(down_found), mask(immune_found)])
    full = (su - sd).astype(float)
    log_counts = np.log1p(total)
    residual = full - np.polyfit(log_counts, full, 1)[0] * (log_counts - log_counts.mean())
    gsm, sample = prefix.split("_", 1)
    donor = gsm
    condition = annotation["treatment"]
    unit_status = "numbered_animal" if cohort == "GSE233512" else "sample_unit_animal_unverified"
    spots = pd.DataFrame({
        "cohort": cohort, "accession": prefix, "gsm": gsm, "sample": sample, "donor": donor,
        "condition": condition, "analysis_unit_status": unit_status,
        "barcode": pos.index.to_numpy(), "array_row": pos.array_row.to_numpy(int),
        "array_col": pos.array_col.to_numpy(int),
        "pxl_row": pos.pxl_row_in_fullres.to_numpy(float),
        "pxl_col": pos.pxl_col_in_fullres.to_numpy(float), "total_counts": total,
        "n_genes": np.asarray((C > 0).sum(1)).ravel().astype(np.int32),
        "score_full": full, "score_full_resid": residual, "score_immune": si.astype(float),
        "n_up": len(up_found), "n_down": len(down_found),
    })
    summary = dict(cohort=cohort, accession=prefix, gsm=gsm, sample=sample, donor=donor,
                   condition=condition, analysis_unit_status=unit_status, n_spots=len(spots),
                   n_up=len(up_found), n_down=len(down_found), n_immune=len(immune_found),
                   mean_score=full.mean(), mean_score_resid=residual.mean(),
                   sd_score_resid=residual.std(),
                   depth_rho=stats.spearmanr(full, log_counts).statistic)
    print(f"{cohort}/{sample}: {len(spots)} spots, up {len(up_found)}, down {len(down_found)}", flush=True)
    return spots, summary


def main():
    start = time.time()
    programme = pd.read_csv(Path(P1_TABLES) / "31c_conserved_program.csv")
    orthologs = pd.read_csv(Path(P1_TABLES) / "31a_orthologs.tsv", sep="\t")
    h2m = dict(zip(orthologs.human_symbol.astype(str), orthologs.mouse_symbol.astype(str)))
    up_h = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down_h = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    up = sorted({h2m[g] for g in up_h if g in h2m})
    down = sorted({h2m[g] for g in down_h if g in h2m})
    immune = [h2m.get(g, g) for g in IMMUNE]
    ucell_pair = ucell_helper()
    from joblib import Parallel, delayed
    for cohort in COHORTS:
        directory = Path(DATASET) / cohort
        _, annotations = read_series_matrix(directory / f"{cohort}_series_matrix.txt.gz")
        prefixes = sorted({f.split("_matrix.mtx")[0] for f in directory.glob("*_matrix.mtx.gz")
                           for f in [f.name]})
        assert len(prefixes) == 4 and set(p.split("_")[0] for p in prefixes) == set(annotations.index)
        out = Parallel(n_jobs=4)(delayed(process)(cohort, p, annotations.loc[p.split("_")[0]],
                                                    up, down, immune, ucell_pair) for p in prefixes)
        spots = pd.concat([x[0] for x in out if x[0] is not None], ignore_index=True)
        summary = pd.DataFrame([x[1] for x in out if x[1] is not None])
        coverage = summary[["sample", "n_up", "n_down"]].rename(
            columns={"n_up": "n_up_found", "n_down": "n_down_found"})
        coverage["n_prog_found"] = coverage.n_up_found + coverage.n_down_found
        coverage["n_prog_mapped"] = len(up) + len(down)
        stem = f"101a_{cohort.lower()}"
        spots.to_csv(Path(OUT_T) / f"{stem}_spot_scores.csv", index=False)
        summary.to_csv(Path(OUT_T) / f"{stem}_sample_summary.csv", index=False)
        coverage.to_csv(Path(OUT_T) / f"{stem}_ortholog_coverage.csv", index=False)
        print(f"{cohort}: {len(spots)} spots, {spots.donor.nunique()} units, "
              f"{coverage.n_prog_found.iloc[0]}/{coverage.n_prog_mapped.iloc[0]} mapped genes found")
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
