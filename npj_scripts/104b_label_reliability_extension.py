#!/usr/bin/env python3
"""
104b_label_reliability_extension.py — frozen 70a split-half reliability for five human cohorts.

Extends the unchanged binomial-thinning/UCell estimator to GSE307817, GSE317226, GSE206306,
GSE300895 and GSE211785. Existing development values are reused. A GSE304669 70a result is rerun
as a positive control before new values are accepted. Every new loader must reproduce the frozen
section's barcodes, total counts and detected genes exactly. Visium HD counts are aggregated with
the original GRID 7 (GSE317226) or GRID 28 (GSE300895) before thinning.

Outputs (prefix 104b_):
  npj_tables/104b_positive_control.csv
  npj_tables/104b_label_reliability_per_section.csv
  npj_tables/104b_label_reliability_new_summary.csv
  npj_tables/104b_label_reliability_all_cohorts.csv
Env: /home/meng/envs/spatial/bin/python (pyarrow). Seed = 0.
Parallelism: joblib sections, N_JOBS=3, single-threaded BLAS; GSE211785 is sequential after one
838-MB matrix load to avoid 14 repeated reads and large worker copies.
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.io
import scipy.sparse as sp
from scipy import stats

from config import DATASET, NPJ_OBJ, NPJ_TABLES, P1_TABLES, SEED

OUT_T = Path(NPJ_TABLES)
DATA = Path(DATASET)
OBJ = Path(NPJ_OBJ)
MIN_COUNTS_SPOT = 200
N_JOBS = min(3, os.cpu_count() or 1)
NEW_COHORTS = ["GSE307817", "GSE317226", "GSE206306", "GSE300895", "GSE211785"]
SCORE_FILES = {
    "GSE307817": "77a_gse307817_spot_scores.csv",
    "GSE317226": "83b_gse317226_pseudospot_scores.csv",
    "GSE206306": "88c_gse206306_spot_scores.csv",
    "GSE300895": "88d_gse300895_pseudospot_scores.csv",
    "GSE211785": "98a_gse211785_spot_scores.csv",
}
SUMMARY_FILES = {
    "GSE307817": "77a_gse307817_sample_summary.csv",
    "GSE317226": "83b_gse317226_sample_summary.csv",
    "GSE206306": "88c_gse206306_sample_summary.csv",
    "GSE300895": "88d_gse300895_sample_summary.csv",
    "GSE211785": "98a_gse211785_sample_summary.csv",
}

m70a = importlib.import_module("70a_label_reliability")
m88c = importlib.import_module("88c_gse206306_spot_scores")


def read_lines(path: Path) -> list[str]:
    with gzip.open(path, "rt") as handle:
        return [line.strip() for line in handle if line.strip()]


def read_mtx(directory: Path, prefix: str):
    matrix_path = directory / f"{prefix}_matrix.mtx"
    barcode_path = directory / f"{prefix}_barcodes.tsv"
    feature_path = directory / f"{prefix}_features.tsv"
    for path in [matrix_path, barcode_path, feature_path]:
        assert path.is_file(), f"Required decompressed input absent: {path}"
    matrix = scipy.io.mmread(matrix_path).tocsc()
    barcodes = pd.read_csv(barcode_path, header=None)[0].astype(str).to_numpy()
    features = pd.read_csv(feature_path, sep="\t", header=None)
    symbols = features[1].astype(str).to_numpy()
    C = sp.csr_matrix(matrix.T.astype(np.float32))
    return C, barcodes, symbols, matrix_path


def assert_integer_counts(C: sp.csr_matrix):
    assert C.data.min(initial=0) >= 0
    assert np.equal(C.data, np.floor(C.data)).all()


def filter_standard(C, barcodes, positions):
    positions = positions.set_index("barcode")
    common = pd.Index(barcodes).intersection(positions.index)
    C = C[pd.Index(barcodes).get_indexer(common)]
    positions = positions.loc[common]
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = total >= MIN_COUNTS_SPOT
    return C[keep].tocsr(), positions.index.astype(str).to_numpy()[keep]


def load_gse307817(section: str):
    directory = DATA / "GSE307817" / "extracted"
    C, barcodes, symbols, source = read_mtx(directory, section)
    positions = pd.read_csv(directory / f"{section}_tissue_positions.csv")
    C, retained = filter_standard(C, barcodes, positions)
    return C, retained, symbols, source


def gse206306_bases() -> dict[str, Path]:
    root = DATA / "GSE206306" / "extracted"
    result = {}
    for path in root.rglob("filtered_feature_bc_matrix.h5"):
        base = path.parent
        unit = base.parent.name if base.name == "outs" else base.name
        result[unit] = base
    return result


def load_gse206306(section: str, bases: dict[str, Path]):
    base = bases[section]
    source = base / "filtered_feature_bc_matrix.h5"
    C, barcodes, symbols = m88c.read_10x_h5(source)
    positions = pd.read_csv(base / "spatial" / "tissue_positions_list.csv", header=None)
    positions.columns = ["barcode", "in_tissue", "array_row", "array_col",
                         "pxl_row_in_fullres", "pxl_col_in_fullres"]
    positions = positions.set_index("barcode")
    common = pd.Index(barcodes).intersection(positions.index)
    C = C[pd.Index(barcodes).get_indexer(common)]
    positions = positions.loc[common]
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = (total >= MIN_COUNTS_SPOT) & (positions.in_tissue.to_numpy() == 1)
    return C[keep].tocsr(), positions.index.astype(str).to_numpy()[keep], symbols, source


def load_visium_hd(cohort: str, section: str, grid: int):
    directory = DATA / cohort
    C, barcodes, symbols, source = read_mtx(directory, section)
    position_path = directory / f"{section}_tissue_positions.parquet"
    if cohort == "GSE300895":
        positions = pq.read_table(position_path, filters=[("in_tissue", "==", 1)]).to_pandas()
        positions = positions.set_index("barcode").loc[barcodes]
    else:
        positions = pd.read_parquet(position_path).set_index("barcode").loc[barcodes]
        in_tissue = positions.in_tissue.to_numpy() == 1
        C = C[in_tissue]
        positions = positions.iloc[np.where(in_tissue)[0]]
    key = pd.Series([f"{a}_{b}" for a, b in zip(positions.array_row.to_numpy() // grid,
                                                positions.array_col.to_numpy() // grid)])
    codes, unique = pd.factorize(key)
    A = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))),
                      shape=(len(unique), len(codes)))
    Cp = (A @ C).tocsr()
    total = np.asarray(Cp.sum(1)).ravel().astype(float)
    keep = total >= MIN_COUNTS_SPOT
    retained = np.asarray([u for u, ok in zip(unique, keep) if ok], dtype=str)
    return Cp[keep].tocsr(), retained, symbols, source


def validate_loaded(C, barcodes, symbols, expected, up, down):
    assert_integer_counts(C)
    expected = expected.reset_index(drop=True)
    assert barcodes.astype(str).tolist() == expected.barcode.astype(str).tolist(), "barcode mismatch"
    total = np.asarray(C.sum(1)).ravel().astype(float)
    detected = np.asarray((C > 0).sum(1)).ravel().astype(int)
    np.testing.assert_array_equal(total, expected.total_counts.to_numpy(float))
    np.testing.assert_array_equal(detected, expected.n_genes.to_numpy(int))
    found_up = len(set(up) & set(symbols))
    found_down = len(set(down) & set(symbols))
    if "n_up" in expected and expected.n_up.notna().all():
        assert found_up == int(expected.n_up.iloc[0])
        assert found_down == int(expected.n_down.iloc[0])
    return found_up, found_down


def score_loaded(cohort, section, C, barcodes, symbols, source, expected, up, down):
    found_up, found_down = validate_loaded(C, barcodes, symbols, expected, up, down)
    y1, y2 = m70a.half_scores(C, symbols, up, down, SEED)
    rho = float(stats.spearmanr(y1, y2).statistic)
    assert np.isfinite(rho), (cohort, section)
    return dict(cohort=cohort, section=str(section), n_spots=int(C.shape[0]),
                n_up=found_up, n_down=found_down, split_half_r=rho,
                estimator_source="104b_70a_frozen_extension", count_source=str(source))


def process_section(cohort, section, expected, up, down, bases=None):
    if cohort == "GSE307817":
        loaded = load_gse307817(section)
    elif cohort == "GSE206306":
        loaded = load_gse206306(section, bases)
    elif cohort == "GSE317226":
        loaded = load_visium_hd(cohort, section, 7)
    elif cohort == "GSE300895":
        loaded = load_visium_hd(cohort, section, 28)
    else:
        raise ValueError(cohort)
    return score_loaded(cohort, section, *loaded, expected, up, down)


def positive_control(up, down):
    tasks = m70a.collect("GSE304669", up, down)
    task = tasks[0]
    result = m70a.score_sample(task)
    observed = float(stats.spearmanr(result.y1, result.y2).statistic)
    reference = pd.read_csv(OUT_T / "70a_label_reliability_per_slide.csv")
    row = reference[(reference.cohort == "GSE304669") & (reference.gsm == task[1])]
    assert len(row) == 1
    expected = float(row.split_half_r.iloc[0])
    difference = abs(observed - expected)
    passed = difference <= 0.000051
    control = pd.DataFrame([dict(cohort="GSE304669", section=task[1], observed=observed,
                                 expected=expected, absolute_difference=difference, passed=passed)])
    control.to_csv(OUT_T / "104b_positive_control.csv", index=False)
    assert passed, control
    print(f"[positive control] {task[1]} r={observed:.6f}; stored={expected:.4f}", flush=True)


def gse211785_rows(expected, up, down):
    directory = OBJ / "GSE211785"
    genes = read_lines(directory / "counts_genes.txt.gz")
    spots = read_lines(directory / "counts_spots.txt.gz")
    metadata = pd.read_csv(DATA / "GSE211785" / "GSE211785_ST_metadata.txt.gz",
                           sep=None, engine="python")
    assert spots == metadata["Unnamed: 0"].astype(str).tolist()
    print("[GSE211785] reading 838-MB count matrix once", flush=True)
    matrix = scipy.io.mmread(directory / "counts_matrix.mtx").tocsr().astype(np.float32)
    assert matrix.shape == (len(genes), len(spots)) and matrix.nnz == 66045289
    C = matrix.T
    total = np.asarray(C.sum(1)).ravel().astype(float)
    keep = total >= MIN_COUNTS_SPOT
    C = C[keep].tocsr()
    retained = metadata.loc[keep].reset_index(drop=True)
    raw_barcodes = retained["Unnamed: 0"].astype(str).str.replace(r"_[0-9]+$", "", regex=True).to_numpy()
    samples = retained["orig.ident"].astype(str).to_numpy()
    rows = []
    for section in sorted(expected.accession.unique()):
        index = np.flatnonzero(samples == section)
        current_expected = expected[expected.accession == section]
        row = score_loaded("GSE211785", section, C[index], raw_barcodes[index], np.asarray(genes),
                           directory / "counts_matrix.mtx", current_expected, up, down)
        rows.append(row)
        print(f"[GSE211785] {section}: n={row['n_spots']} r={row['split_half_r']:.4f}", flush=True)
    return rows


def summarise(new_rows):
    rows = []
    for cohort, group in new_rows.groupby("cohort", sort=False):
        split = float(group.split_half_r.median())
        reliability = 2 * split / (1 + split)
        rows.append(dict(cohort=cohort, n_spots=int(group.n_spots.sum()),
                         n_sections=int(group.section.nunique()), split_half_r=split,
                         spearman_brown_reliability=reliability,
                         rho_ceiling=float(np.sqrt(max(reliability, 0))),
                         reliability_source="104b_label_reliability_per_section.csv"))
    return pd.DataFrame(rows)


def main():
    start = time.time()
    programme = pd.read_csv(P1_TABLES / "31c_conserved_program.csv")
    up = sorted(set(programme.loc[programme.human_meta_t > 0, "gene"].astype(str)))
    down = sorted(set(programme.loc[programme.human_meta_t < 0, "gene"].astype(str)))
    positive_control(up, down)
    frozen = {c: pd.read_csv(OUT_T / name) for c, name in SCORE_FILES.items()}
    for cohort, frame in frozen.items():
        assert len(frame) == frame.total_counts.notna().sum()

    from joblib import Parallel, delayed
    bases = gse206306_bases()
    new_rows = []
    for cohort in NEW_COHORTS[:-1]:
        frame = frozen[cohort]
        sections = sorted(frame.accession.unique())
        results = Parallel(n_jobs=N_JOBS)(
            delayed(process_section)(cohort, section, frame[frame.accession == section], up, down,
                                     bases if cohort == "GSE206306" else None)
            for section in sections)
        new_rows.extend(results)
        print(f"[{cohort}] complete: {len(results)} sections; "
              f"median r={np.median([r['split_half_r'] for r in results]):.4f}; "
              f"elapsed={time.time() - start:.0f}s", flush=True)
    new_rows.extend(gse211785_rows(frozen["GSE211785"], up, down))
    new = pd.DataFrame(new_rows)
    assert len(new) == 43 and new.n_spots.sum() == 79952
    new_summary = summarise(new)
    new.to_csv(OUT_T / "104b_label_reliability_per_section.csv", index=False)
    new_summary.to_csv(OUT_T / "104b_label_reliability_new_summary.csv", index=False)

    old_per = pd.read_csv(OUT_T / "70a_label_reliability_per_slide.csv")
    old_per = old_per.rename(columns={"gsm": "section", "n": "n_spots"})
    old_per["n_up"] = np.nan
    old_per["n_down"] = np.nan
    old_per["estimator_source"] = "70a_existing_verified"
    old_per["count_source"] = "see_70a_provenance"
    all_per = pd.concat([old_per[new.columns], new], ignore_index=True)
    assert len(all_per) == 93 and all_per.n_spots.sum() == 132592
    all_per.to_csv(OUT_T / "104b_label_reliability_per_section.csv", index=False)

    old_summary = pd.read_csv(OUT_T / "70a_label_reliability_summary.csv")
    old_summary = old_summary.rename(columns={"n_slides": "n_sections"})
    old_summary["reliability_source"] = "70a_label_reliability_summary.csv"
    columns = ["cohort", "n_spots", "n_sections", "split_half_r", "spearman_brown_reliability",
               "rho_ceiling", "reliability_source"]
    all_summary = pd.concat([old_summary[columns], new_summary[columns]], ignore_index=True)
    all_summary["cohort"] = pd.Categorical(all_summary.cohort,
        ["KPMP", "GSE250138", "GSE304669", "GSE307817", "GSE317226", "GSE206306",
         "GSE300895", "GSE211785"], ordered=True)
    all_summary = all_summary.sort_values("cohort").reset_index(drop=True)
    all_summary["cohort"] = all_summary.cohort.astype(str)
    assert len(all_summary) == 8 and all_summary.n_sections.sum() == 93
    assert all_summary.n_spots.sum() == 132592
    all_summary.to_csv(OUT_T / "104b_label_reliability_all_cohorts.csv", index=False)
    print("\n" + all_summary.round(5).to_string(index=False), flush=True)
    print(f"\n[done] {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
