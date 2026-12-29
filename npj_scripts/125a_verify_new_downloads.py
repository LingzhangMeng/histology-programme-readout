#!/usr/bin/env python3
"""
125a_verify_new_downloads.py — compare newly downloaded cohort files with verified existing sources.

Checks SHA-256/MD5 identity for the PI-downloaded GSE300895/GSE333529/Zenodo files. Also opens the
GSE333529 tar for member-level structural QC. No extraction, expression scoring or model outcome is run.
Env: /home/meng/envs/sidish_env/bin/python; sequential streaming I/O only.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import DATA, NPJ, OUT_T

DATA = Path(DATA)
NPJ = Path(NPJ)
OUT_T = Path(OUT_T)
ZENODO = NPJ / "npj_obj" / "Zenodo15868389" / "lupus_spatial_output.h5ad"
GSE333529_EXISTING = DATA / "GSE333529" / "GSE333529_RAW.tar"
EXPECTED = {
    "GSE300895_RAW.tar": {
        "path": DATA / "GSE300895_RAW.tar",
        "reference": DATA / "GSE300895_RAW.tar",
        "sha256": "494314220f7312f062c1554634469185042c32b8ce67fd5efa506d0b57eb69b5",
        "bytes": 1083453440,
        "status": "EXISTING_GSE300895_THREE_DONORS_88D",
    },
    "GSE333529_RAW.tar": {
        "path": DATA / "GSE333529_RAW.tar",
        "reference": GSE333529_EXISTING,
        "sha256": "41cd3def3408b043fe0918708ce9df5850bc3115d1578bb88c21c4e67b3bacb6",
        "bytes": 80558080,
        "status": "EXISTING_GSE333529_FOUR_DONORS_109A_110A",
    },
    "lupus_spatial_output.h5ad": {
        "path": DATA / "lupus_spatial_output.h5ad",
        "reference": ZENODO,
        "sha256": "ffb379b9df2a327c7febebd6d8b94e257c32dfc6724e1715d77be2d40b2e6be8",
        "md5": "a928cc03aeff9fecec07cd98a5690623",
        "bytes": 259194238,
        "status": "EXISTING_ZENODO15868389_MOLECULAR_COMPLETE_IMAGE_GATE_BLOCKED",
    },
}


def hashes(path: Path):
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return size, sha.hexdigest(), md5.hexdigest()


def main():
    rows = []
    for name, meta in EXPECTED.items():
        path = meta["path"]
        size, sha256, md5 = hashes(path)
        reference_size, reference_sha256, _ = hashes(meta["reference"])
        assert size == meta["bytes"] and sha256 == meta["sha256"]
        assert reference_size == size and reference_sha256 == sha256
        if "md5" in meta:
            assert md5 == meta["md5"]
        rows.append({
            "file": name,
            "path": str(path),
            "bytes": size,
            "sha256": sha256,
            "md5": md5,
            "reference": str(meta["reference"]),
            "byte_identical_to_verified_source": True,
            "new_donors_or_images_detected": False,
            "status": meta["status"],
            "prospective_cohort_increment": 0,
        })
        print(f"{name}: exact verified match", flush=True)

    archive_path = DATA / "GSE333529_RAW.tar"
    with tarfile.open(archive_path, "r:*") as archive:
        members = archive.getmembers()
        for member in members:
            assert member.isfile() and member.size > 0
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                for _ in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    pass
    archive_members = pd.DataFrame([
        {"member": member.name, "bytes": member.size} for member in members
    ])
    archive_members.to_csv(OUT_T / "125a_gse333529_archive_members.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_T / "125a_download_comparison.csv", index=False)
    result = {
        "verified_at": datetime.now().astimezone().isoformat(),
        "n_files": len(table),
        "all_byte_identical_to_verified_sources": True,
        "gse333529_archive_members_fully_read": len(members),
        "gse333529_archive_integrity_pass": True,
        "new_donors_or_images_detected": False,
        "prospective_cohort_increment": 0,
        "action": "Preserve existing 88d/109a-110a/116a analyses; no duplicate reprocessing or new outcome.",
        "zenodo_image_gate": "BLOCKED_MISSING_H&E_AND_PHYSICAL_SCALEFACTORS",
        "expression_or_model_outcomes_computed": False,
    }
    (OUT_T / "125a_download_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
