#!/usr/bin/env python3
"""
112a_gse226533_prepare.py — extract B15/C1 RAW-range archives into standard Visium inputs.

Accepts 10x h5 or MatrixMarket count archives and spatial archives. No numeric expression values are
changed; h5 is converted losslessly to MatrixMarket only when necessary. Outputs four required files
per donor plus preparation manifest. No scores/outcomes. Env: spatial Python; sequential I/O.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from config import DATASET, OUT_T

ROOT = Path(DATASET) / "GSE226533"
OUT_T = Path(OUT_T)
SAMPLES = {"B15": "GSM7078497", "C1": "GSM7078498"}
EXPECTED = {"GSM7078497_B15_filtered_feature_bc_matrix.tar.gz": 14101167,
            "GSM7078497_B15_spatial.tar.gz": 18953427,
            "GSM7078498_C1_filtered_feature_bc_matrix.tar.gz": 28989779,
            "GSM7078498_C1_spatial.tar.gz": 18138869}
ROWS = []


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_gzip_bytes(data, target):
    with gzip.open(target, "wb") as handle:
        handle.write(data)


def h5_to_flat(h5_path, prefix):
    with h5py.File(h5_path, "r") as handle:
        group = handle["matrix"]
        shape = tuple(group["shape"][:])
        matrix = sp.csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=shape)
        barcodes = np.array([x.decode() for x in group["barcodes"][:]])
        ids = np.array([x.decode() for x in group["features"]["id"][:]])
        names = np.array([x.decode() for x in group["features"]["name"][:]])
    with gzip.open(ROOT / f"{prefix}_matrix.mtx.gz", "wb") as handle:
        scipy.io.mmwrite(handle, matrix)
    write_gzip_bytes(("\n".join(barcodes) + "\n").encode(), ROOT / f"{prefix}_barcodes.tsv.gz")
    write_gzip_bytes(("\n".join(f"{i}\t{n}\tGene Expression" for i, n in zip(ids, names)) + "\n").encode(),
                     ROOT / f"{prefix}_features.tsv.gz")


def extract_counts(archive, prefix, sample_dir):
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and not Path(m.name).name.startswith("._")]
        h5 = next((m for m in members if m.name.endswith(".h5")), None)
        if h5 is not None:
            target = sample_dir / "filtered_feature_bc_matrix.h5"
            with tar.extractfile(h5) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)
            h5_to_flat(target, prefix)
            return
        mapping = [("matrix.mtx", "matrix.mtx.gz"), ("barcodes.tsv", "barcodes.tsv.gz"),
                   ("features.tsv", "features.tsv.gz")]
        for source_suffix, target_suffix in mapping:
            member = next((m for m in members if m.name.endswith(source_suffix) or
                           m.name.endswith(source_suffix + ".gz")), None)
            assert member is not None, (archive, source_suffix)
            data = tar.extractfile(member).read()
            target = ROOT / f"{prefix}_{target_suffix}"
            if member.name.endswith(".gz"):
                target.write_bytes(data)
            else:
                write_gzip_bytes(data, target)


def extract_spatial(archive, prefix, sample_dir):
    wanted = {"scalefactors_json.json": "scalefactors_json.json.gz",
              "tissue_hires_image.png": "tissue_hires_image.png.gz",
              "tissue_lowres_image.png": "tissue_lowres_image.png.gz"}
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and not Path(m.name).name.startswith("._")]
        for source_suffix, target_suffix in wanted.items():
            member = next((m for m in members if m.name.endswith(source_suffix)), None)
            assert member is not None, (archive, source_suffix)
            write_gzip_bytes(tar.extractfile(member).read(), ROOT / f"{prefix}_{target_suffix}")
        position = next((m for m in members if "tissue_positions" in m.name and m.name.endswith(".csv")), None)
        assert position is not None, archive
        write_gzip_bytes(tar.extractfile(position).read(), ROOT / f"{prefix}_tissue_positions.csv.gz")


def main():
    for filename, expected in EXPECTED.items():
        path = ROOT / filename
        assert path.exists() and path.stat().st_size == expected, (filename, path.stat().st_size if path.exists() else 0)
        with tarfile.open(path, "r:gz") as tar:
            assert len(tar.getmembers()) > 0
    for sample, gsm in SAMPLES.items():
        prefix = f"{gsm}_{sample}"
        sample_dir = ROOT / sample
        sample_dir.mkdir(exist_ok=True)
        count_archive = ROOT / f"{prefix}_filtered_feature_bc_matrix.tar.gz"
        spatial_archive = ROOT / f"{prefix}_spatial.tar.gz"
        extract_counts(count_archive, prefix, sample_dir)
        extract_spatial(spatial_archive, prefix, sample_dir)
        for suffix in ["matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz", "tissue_positions.csv.gz",
                       "scalefactors_json.json.gz", "tissue_hires_image.png.gz"]:
            path = ROOT / f"{prefix}_{suffix}"
            assert path.exists() and path.stat().st_size > 0
            ROWS.append(dict(accession="GSE226533", sample=sample, donor=sample, file=path.name,
                             size_bytes=path.stat().st_size, sha256=digest(path)))
    pd.DataFrame(ROWS).to_csv(OUT_T / "112a_gse226533_preparation_manifest.csv", index=False)
    pd.DataFrame([dict(accession="GSE226533", gsm=gsm, sample=s, donor=s, condition="AKI",
                       identity_evidence="GEO overall design: human kidney Visium") for s, gsm in SAMPLES.items()]
                 ).to_csv(OUT_T / "112a_gse226533_sample_annotation.csv", index=False)
    print(pd.DataFrame(ROWS).to_string(index=False))


if __name__ == "__main__":
    main()
