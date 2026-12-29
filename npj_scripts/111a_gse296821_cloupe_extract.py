#!/usr/bin/env python3
"""
111a_gse296821_cloupe_extract.py — lossless Loupe v8 CSC/spatial extraction for DCD12/DCD13.

Decodes documented block metadata inside the supplied Loupe files: fixed-width strings, raw/gzip and
concatenated-gzip arrays (Kind6 uint64, Kind14 float64). Loupe CSC values sum to exactly 3x embedded UMI
totals per barcode; exported values are divided by three and may be fractional thirds, preserving ranks
and exact totals. Embedded UMI is used for depth/QC; binomial count thinning is disallowed. Filtered 8-um
bins are exported as spots x genes NPZ, positions and scale JSON. No programme score or model outcome is
computed. Outputs prefix 111a_. Env: spatial Python; sequential I/O.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from PIL import Image

from config import DATASET, OUT_T

ARCHIVE = Path(DATASET) / "GSE296821_RAW.tar"
ROOT = Path(DATASET) / "GSE296821"
OUT_T = Path(OUT_T)
SAMPLES = {"DCD12": "GSM9714148", "DCD13": "GSM9714149"}


def read_index(handle):
    header = json.loads(handle.read(4096).rstrip(b"\x00"))
    block = header["indexBlock"]
    remaining = block["Start"] - 4096
    while remaining:
        chunk = handle.read(min(4 * 1024 * 1024, remaining))
        if not chunk:
            raise EOFError
        remaining -= len(chunk)
    raw = handle.read(block["End"] - block["Start"])
    return header, json.loads(gzip.decompress(raw))


def read_head(handle, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = handle.read(min(4 * 1024 * 1024, remaining))
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def extract_sample(outer, member, sample):
    with gzip.GzipFile(fileobj=outer.extractfile(member)) as handle:
        header, index = read_index(handle)
    matrix = index["Matrices"][0]
    spatial = next(x for x in index["Projections"] if x["Name"] == "Spatial")
    blocks = {name: matrix[name] for name in ["Barcodes", "FeatureIds", "FeatureNames", "CSCPointers",
                                               "CSCIndices", "CSCValues", "UMICounts"]}
    blocks["Spatial"] = spatial["Matrix"]
    need = max(block["End"] for block in blocks.values())
    with gzip.GzipFile(fileobj=outer.extractfile(member)) as handle:
        head = read_head(handle, need)
    def raw(block):
        data = head[block["Start"]:block["End"]]
        return data if block["CompressionType"] == 0 else gzip.decompress(data)
    def array(block, dtype):
        values = np.frombuffer(raw(block), dtype=dtype)
        assert len(values) == block["ArraySize"]
        return values
    def strings(block):
        values = np.frombuffer(raw(block), dtype=f"S{block['ArrayWidth']}")
        assert len(values) == block["ArraySize"]
        return [x.rstrip(b"\x00").decode() for x in values]
    barcodes = strings(blocks["Barcodes"])
    feature_ids = strings(blocks["FeatureIds"])
    feature_names = strings(blocks["FeatureNames"])
    pointers = array(blocks["CSCPointers"], "<u8")
    indices = array(blocks["CSCIndices"], "<u8")
    values = array(blocks["CSCValues"], "<f8")
    embedded_umi = array(blocks["UMICounts"], "<f8")
    coords = array(blocks["Spatial"], "<f8").reshape(3, -1)
    assert len(barcodes) == matrix["BarcodeCount"] == coords.shape[1]
    assert len(feature_names) == matrix["FeatureCount"]
    counts = sp.csc_matrix((values, indices, pointers), shape=(len(feature_names), len(barcodes)))
    sums = np.asarray(counts.sum(0)).ravel()
    nonzero = embedded_umi > 0
    assert np.allclose(sums[nonzero], 3 * embedded_umi[nonzero])
    assert np.array_equal(sums[~nonzero], np.zeros((~nonzero).sum()))
    assert np.equal(values, np.floor(values)).all()
    corrected = sp.csc_matrix((values / 3, indices, pointers), shape=counts.shape).T.tocsr().astype(np.float64)
    corrected.sum_duplicates()
    np.testing.assert_allclose(np.asarray(corrected.sum(1)).ravel(), embedded_umi, rtol=0, atol=1e-8)
    parsed = [re.fullmatch(r"s_008um_(\d+)_(\d+)-1", x) for x in barcodes]
    assert all(parsed)
    array_row = np.array([int(x.group(1)) for x in parsed])
    array_col = np.array([int(x.group(2)) for x in parsed])
    assert np.allclose(coords[2], 8 / spatial["MicronsPerPixel"])
    directory = ROOT / sample
    directory.mkdir(parents=True, exist_ok=True)
    sp.save_npz(directory / "counts_spots_by_genes.npz", corrected, compressed=True)
    pd.DataFrame({"barcode": barcodes}).to_csv(directory / "barcodes.tsv", index=False, header=False)
    pd.DataFrame({"id": feature_ids, "name": feature_names, "type": "Gene Expression"}).to_csv(
        directory / "features.tsv", sep="\t", index=False, header=False)
    positions = pd.DataFrame({"barcode": barcodes, "in_tissue": 1, "array_row": array_row,
                              "array_col": array_col, "pxl_row_in_fullres": coords[1],
                              "pxl_col_in_fullres": coords[0], "bin_diameter_fullres": coords[2],
                              "embedded_umi_counts": embedded_umi.astype(np.int32)})
    positions.to_csv(directory / "tissue_positions.csv", index=False)
    gsm = SAMPLES[sample]
    image_gz = ROOT / f"{gsm}_{sample}_tissue_hires_image.png.gz"
    image = directory / "tissue_hires_image.png"
    if not image.exists():
        with gzip.open(image_gz, "rb") as source, image.open("wb") as target:
            target.write(source.read())
    with Image.open(image) as im:
        hires_width, hires_height = im.size
    full_width, full_height = index["SpatialImages"][0]["Dims"]
    factor_x = hires_width / full_width
    factor_y = hires_height / full_height
    assert abs(factor_x - factor_y) < 0.001
    overflow_fraction = float(np.mean((coords[0] >= full_width) | (coords[1] >= full_height)))
    negative_fraction = float(np.mean((coords[0] < 0) | (coords[1] < 0)))
    registration_gate = "FAIL_COORDINATES_EXCEED_IMAGE" if overflow_fraction > 0 else "PASS_EDGE_PADDING"
    factor = (factor_x + factor_y) / 2
    scale = dict(bin_size_um=8.0, microns_per_pixel=spatial["MicronsPerPixel"],
                 spot_diameter_fullres=float(np.median(coords[2])), tissue_hires_scalef=factor,
                 image_height=hires_height, image_width=hires_width,
                 fullres_image_height=full_height, fullres_image_width=full_width)
    (directory / "scalefactors_json.json").write_text(json.dumps(scale, indent=2) + "\n")
    return dict(accession="GSE296821", gsm=gsm, sample=sample, donor=sample,
                condition="DCD_pre_transplant", assay="Visium_HD_8um", n_barcodes=len(barcodes),
                n_features=len(feature_names), nnz=corrected.nnz,
                loupe_csc_scale=3, counts_representation="fractional_thirds_sum_to_embedded_UMI",
                corrected_counts_match_embedded_umi=True, count_thinning_allowed=False,
                zero_umi_barcodes=int((embedded_umi == 0).sum()), image_height=hires_height, image_width=hires_width,
                microns_per_pixel=spatial["MicronsPerPixel"], registration_gate=registration_gate,
                negative_coordinate_fraction=negative_fraction, overflow_coordinate_fraction=overflow_fraction,
                image_evaluable=overflow_fraction == 0, counts_sha256=hashlib.sha256(
                    (directory / "counts_spots_by_genes.npz").read_bytes()).hexdigest())


def main():
    rows = []
    with tarfile.open(ARCHIVE) as outer:
        for sample in SAMPLES:
            member = next(m for m in outer.getmembers() if f"{sample}_Visium.cloupe.gz" in m.name)
            row = extract_sample(outer, member, sample)
            rows.append(row)
            print(sample, row["n_barcodes"], "bins,", row["n_features"], "features", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT_T / "111a_gse296821_cloupe_qc.csv", index=False)
    result[["accession", "gsm", "sample", "donor", "condition", "assay", "registration_gate", "image_evaluable"]].to_csv(
        OUT_T / "111a_gse296821_sample_annotation.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
