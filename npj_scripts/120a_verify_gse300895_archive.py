#!/usr/bin/env python3
"""
120a_verify_gse300895_archive.py — verify the PI-supplied GSE300895 RAW archive.

Checks archive size/member identity against the cached GEO file list, hashes every archived member and
its existing extracted-tree gzip counterpart, and checks every gzip stream without extracting files.
The existing 88d sample annotation supplies donor overlap. No expression values or outcomes are read.
Env: /home/meng/envs/sidish_env/bin/python. Sequential I/O only; no parallel workers are needed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import tarfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import DATA, NPJ_OBJ, OUT_T

ARCHIVE = Path(DATA) / "GSE300895_RAW.tar"
EXISTING = Path(DATA) / "GSE300895"
FILELIST = Path(NPJ_OBJ) / "cohort_discovery" / "GSE300895" / "filelist.txt"
OUT_T = Path(OUT_T)


def hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def gzip_check(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with gzip.open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def main():
    expected = {}
    expected_archive_bytes = None
    for line in FILELIST.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        kind, name, _, size, _ = line.split("\t")
        if kind == "Archive" and name == ARCHIVE.name:
            expected_archive_bytes = int(size)
        elif kind == "File":
            expected[name] = int(size)
    archive_sha256, archive_bytes = hash_file(ARCHIVE)
    assert archive_bytes == expected_archive_bytes
    summary = pd.read_csv(OUT_T / "88d_gse300895_sample_summary.csv")
    assert summary.donor.nunique() == len(summary) == 3

    rows = []
    with tarfile.open(ARCHIVE, "r:*") as archive:
        members = archive.getmembers()
        assert len(members) == len(expected)
        assert {member.name for member in members} == set(expected)
        for member in members:
            assert member.isfile()
            digest = hashlib.sha256()
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            existing = EXISTING / member.name
            existing_sha256, existing_bytes = hash_file(existing)
            uncompressed_sha256, uncompressed_bytes = gzip_check(existing)
            gsm = re.match(r"(GSM\d+)_", member.name).group(1)
            rows.append({
                "member": member.name,
                "gsm": gsm,
                "archive_bytes": member.size,
                "expected_bytes": expected[member.name],
                "existing_bytes": existing_bytes,
                "archive_member_sha256": digest.hexdigest(),
                "existing_sha256": existing_sha256,
                "size_matches_geofilelist": member.size == expected[member.name],
                "byte_identical_to_existing": digest.hexdigest() == existing_sha256,
                "gzip_crc_pass": True,
                "gzip_uncompressed_bytes": uncompressed_bytes,
                "gzip_uncompressed_sha256": uncompressed_sha256,
            })
            print(f"{member.name}: identity and gzip CRC passed", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_T / "120a_gse300895_archive_members.csv", index=False)
    assert table.size_matches_geofilelist.all()
    assert table.byte_identical_to_existing.all()
    assert set(table.gsm) == set(summary.gsm)
    result = {
        "verified_at": datetime.now().astimezone().isoformat(),
        "archive": str(ARCHIVE),
        "archive_bytes": archive_bytes,
        "expected_archive_bytes": expected_archive_bytes,
        "archive_sha256": archive_sha256,
        "n_members": len(table),
        "n_members_match_geofilelist": int(table.size_matches_geofilelist.sum()),
        "n_members_byte_identical_to_existing": int(table.byte_identical_to_existing.sum()),
        "all_gzip_crc_pass": True,
        "existing_gsm": sorted(table.gsm.unique()),
        "existing_donors": sorted(summary.donor),
        "new_donors": [],
        "new_biological_cohort": False,
        "existing_analysis": "88d_gse300895_sample_summary.csv",
        "expression_or_model_outcomes_inspected": False,
        "prospective_cohort_increment": 0,
    }
    (OUT_T / "120a_gse300895_archive_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
