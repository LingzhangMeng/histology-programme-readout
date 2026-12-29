#!/usr/bin/env python3
"""
108a_prepare_manual_candidates.py — integrity-gated extraction of five small candidate cohorts.

Uses manually supplied GSE296821/GSE300341/GSE245870 root archives and downloaded GSE302677/GSE333529
archives when complete. No expression scoring or model outcome is computed. AppleDouble files are
ignored, paths are traversal-checked, and all extracted files are checksummed.

Outputs: 108a_archive_manifest.csv, 108a_preparation_manifest.csv, 108a_candidate_technical_gates.csv.
Env: /home/meng/envs/sidish_env/bin/python. Sequential local I/O.
"""
from __future__ import annotations

import hashlib
import io
import shutil
import tarfile
from pathlib import Path

import pandas as pd

from config import DATASET, NPJ_OBJ, OUT_T

ROOT = Path(DATASET)
CACHE = Path(NPJ_OBJ) / "cohort_discovery"
OUT_T = Path(OUT_T)
EXPECTED = {"GSE296821": 3103354880, "GSE300341": 593367040, "GSE245870": 23592960,
            "GSE302677": 51732480, "GSE333529": 80558080}
NESTED_SIZES = {"GSM9058775_CAD1_st.tar.gz": 137380619, "GSM9058776_CAD2_st.tar.gz": 107802928,
                "GSM9058777_Normal1_st.tar.gz": 192904500, "GSM9058778_Normal2_st.tar.gz": 155265973}
ARCHIVE_ROWS, FILE_ROWS = [], []


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_path(accession: str):
    standard = ROOT / accession / f"{accession}_RAW.tar"
    root = ROOT / f"{accession}_RAW.tar"
    return standard if standard.exists() else root


def safe_output(directory: Path, name: str):
    path = (directory / name).resolve()
    assert path == directory.resolve() or directory.resolve() in path.parents, name
    assert not Path(name).is_absolute() and ".." not in Path(name).parts, name
    return path


def write_member(accession, archive, member_name, fileobj, directory, size):
    if Path(member_name).name.startswith("._") or Path(member_name).name == ".DS_Store":
        return
    output = safe_output(directory, member_name)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or output.stat().st_size != size:
        with output.open("wb") as handle:
            shutil.copyfileobj(fileobj, handle)
    assert output.stat().st_size == size
    FILE_ROWS.append(dict(accession=accession, source_archive=str(archive), member=member_name,
                          output=str(output), size_bytes=size, sha256=digest(output)))


def extract_standard(accession, archive, directory, predicate=lambda name: True):
    with tarfile.open(archive) as outer:
        for member in outer.getmembers():
            if not member.isfile() or not predicate(member.name):
                continue
            write_member(accession, archive, member.name, outer.extractfile(member), directory, member.size)


def extract_gse300341(archive, directory):
    with tarfile.open(archive) as outer:
        members = [m for m in outer.getmembers() if m.isfile()]
        assert {m.name: m.size for m in members} == NESTED_SIZES
        for member in members:
            with tarfile.open(fileobj=outer.extractfile(member), mode="r:gz") as inner:
                for item in inner.getmembers():
                    if item.isfile():
                        write_member("GSE300341", archive, item.name, inner.extractfile(item),
                                     directory, item.size)


def copy_series_metadata(accession, directory):
    for source in (CACHE / accession).glob("*series_matrix.txt.gz"):
        target = directory / source.name
        if not target.exists():
            shutil.copy2(source, target)


def main():
    for accession, expected in EXPECTED.items():
        archive = archive_path(accession)
        directory = ROOT / accession
        directory.mkdir(exist_ok=True)
        if not archive.exists():
            ARCHIVE_ROWS.append(dict(accession=accession, archive=str(archive), expected_bytes=expected,
                                     actual_bytes=0, status="missing", sha256=""))
            continue
        actual = archive.stat().st_size
        complete = actual == expected
        ARCHIVE_ROWS.append(dict(accession=accession, archive=str(archive), expected_bytes=expected,
                                 actual_bytes=actual, status="complete" if complete else "incomplete",
                                 sha256=digest(archive) if complete else ""))
        if not complete:
            continue
        copy_series_metadata(accession, directory)
        if accession == "GSE300341":
            extract_gse300341(archive, directory)
        elif accession == "GSE296821":
            extract_standard(accession, archive, directory,
                             lambda name: ".cloupe.gz" not in name)
        else:
            extract_standard(accession, archive, directory)
    pd.DataFrame(ARCHIVE_ROWS).to_csv(OUT_T / "108a_archive_manifest.csv", index=False)
    pd.DataFrame(FILE_ROWS).to_csv(OUT_T / "108a_preparation_manifest.csv", index=False)
    gates = [
        dict(accession="GSE300341", spatial_units=4, technical_gate="PASS",
             evidence="Four Visium HD archives with filtered h5, H&E/CytAssist, positions and scale factors."),
        dict(accession="GSE296821", spatial_units=2, technical_gate="PENDING_LOUPE_ONLY",
             evidence="Two Visium donors with images; archive contains Loupe files but no standalone matrix/positions/scale."),
        dict(accession="GSE245870", spatial_units=4, technical_gate="FAIL_NO_H&E_GEOMETRY",
             evidence="Twelve matrix files only; no H&E, positions or scale factors."),
        dict(accession="GSE302677", spatial_units=3, technical_gate="PENDING_DOWNLOAD_OR_DONOR_MAP",
             evidence="Complete Visium file classes listed; download/donor mapping must be verified."),
        dict(accession="GSE333529", spatial_units=4, technical_gate="PENDING_DOWNLOAD",
             evidence="Four LN patient tissues; complete Visium file classes listed; download must finish."),
    ]
    if (ROOT / "GSE302677" / "GSE302677_RAW.tar").exists() and archive_path("GSE302677").stat().st_size == EXPECTED["GSE302677"]:
        gates[3]["technical_gate"] = "PASS_TECHNICAL_DONOR_MAP_PENDING"
    if (ROOT / "GSE333529" / "GSE333529_RAW.tar").exists() and archive_path("GSE333529").stat().st_size == EXPECTED["GSE333529"]:
        gates[4]["technical_gate"] = "PASS"
    pd.DataFrame(gates).to_csv(OUT_T / "108a_candidate_technical_gates.csv", index=False)
    print(pd.DataFrame(ARCHIVE_ROWS).to_string(index=False))
    print(pd.DataFrame(gates).to_string(index=False))
    print(f"Extracted/checksummed {len(FILE_ROWS)} files")


if __name__ == "__main__":
    main()
