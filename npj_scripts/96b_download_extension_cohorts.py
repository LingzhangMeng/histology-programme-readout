#!/usr/bin/env python3
"""
96b_download_extension_cohorts.py — retrieve the user-authorised GSE175540/GSE211785 deposits.

Downloads are staged on ext4, checked by exact size and gzip/tar integrity, then moved into the
project data tree. GSE175540 is extracted after checking all 215 expected tar members. GSE211785
uses its existing verified 1,239,183,360-byte H&E archive plus newly retrieved counts/metadata and
six additional image/JSON pairs. No expression values or model outcomes are inspected here.

Outputs: 0_Dataset/GSE175540, 0_Dataset/GSE211785,
         npj_tables/96b_download_manifest.csv.
Env: /usr/bin/python3; aria2c required.
Parallelism: one file at a time, six aria2 connections per file; no nested CPU parallelism.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from config import DATASET, NPJ_OBJ, OUT_T

STAGE = Path("/home/meng/spatial_dl/cohort_extension_20261224")
DISCOVERY = Path(NPJ_OBJ) / "cohort_discovery"
BASE211 = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211785/suppl"
URLS = [
    ("GSE175540", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE175nnn/GSE175540/suppl/GSE175540_RAW.tar"),
    ("GSE211785", f"{BASE211}/GSE211785_EXPORT_ST_counts.rds.gz"),
    ("GSE211785", f"{BASE211}/GSE211785_ST_metadata.txt.gz"),
]
for stem in (
    "V11Y24-076-A1-2", "V11Y24-076-B1", "V11Y24-076-C1", "V11Y24-076-D1",
    "V11Y24-079-A1_1", "V11Y24-079-B1_1", "V11Y24-079-C1-1",
):
    URLS.append(("GSE211785", f"{BASE211}/GSE211785_{stem}.json.gz"))
for stem in (
    "V11Y24-076_A1-HK3035", "V11Y24-076_B1-HK2852", "V11Y24-076_C1-HK2871",
    "V11Y24-076_D1-HK2873", "V11Y24-79_A1_HK2770", "V11Y24-79_B1_HK2844",
):
    URLS.append(("GSE211785", f"{BASE211}/GSE211785_{stem}.tif.gz"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_length(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=90) as response:
        return int(response.headers["Content-Length"])


def safe_members(path: Path) -> list[str]:
    with tarfile.open(path) as archive:
        names = archive.getnames()
    for name in names:
        target = Path(name)
        if target.is_absolute() or ".." in target.parts:
            raise ValueError(f"unsafe tar member: {name}")
    return names


def main() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    manifest = []
    for accession, url in URLS:
        filename = url.rsplit("/", 1)[-1]
        staged = STAGE / accession / filename
        destination = Path(DATASET) / accession
        final = destination / filename
        expected = content_length(url)
        preexisting = final.exists()
        if preexisting:
            staged = final
            print(f"Using existing {final}", flush=True)
        else:
            staged.parent.mkdir(parents=True, exist_ok=True)
        if not staged.exists() or staged.stat().st_size != expected:
            print(f"Downloading {filename} ({expected:,} bytes)", flush=True)
            subprocess.run([
                "aria2c", "-c", "-x6", "-s6", "-k1M", "--max-tries=0", "--retry-wait=5",
                "--file-allocation=none", "--dir", str(staged.parent), "--out", filename, url,
            ], check=True)
        if staged.stat().st_size != expected:
            raise ValueError(f"size mismatch for {filename}")
        if filename.endswith(".gz"):
            with gzip.open(staged, "rb") as handle:
                while handle.read(8 * 1024 * 1024):
                    pass
        record = {
            "accession": accession, "filename": filename, "url": url,
            "retrieved": time.strftime("%Y-%m-%d %H:%M:%S"), "expected_bytes": expected,
            "actual_bytes": staged.stat().st_size, "sha256": sha256(staged),
            "status": "verified_existing" if preexisting else "verified_download",
        }
        if accession == "GSE175540":
            names = safe_members(staged)
            expected_names = [line.split("\t")[1]
                              for line in (DISCOVERY / accession / "filelist.txt").read_text().splitlines()
                              if line.startswith("File\t")]
            if set(names) != set(expected_names) or len(names) != 215:
                raise ValueError(f"GSE175540 tar members differ: {len(names)} vs {len(expected_names)}")
            record["n_tar_members"] = len(names)
        manifest.append(record)

        destination.mkdir(parents=True, exist_ok=True)
        if final.exists():
            if sha256(final) != record["sha256"]:
                raise ValueError(f"existing destination differs: {final}")
        else:
            shutil.move(str(staged), final)
        if accession == "GSE175540":
            subprocess.run(["tar", "-xf", str(final), "-C", str(destination)], check=True)
        print(f"Verified and installed {final}", flush=True)

    existing = (Path(DATASET) / "_training_spatial/GSE211785/GSE211785_RAW.tar")
    if existing.stat().st_size != 1239183360 or len(safe_members(existing)) != 14:
        raise ValueError("existing GSE211785 archive failed size/member verification")
    destination211 = Path(DATASET) / "GSE211785"
    subprocess.run(["tar", "-xf", str(existing), "-C", str(destination211)], check=True)
    manifest.append({
        "accession": "GSE211785", "filename": existing.name, "url": "existing_local_archive",
        "retrieved": time.strftime("%Y-%m-%d %H:%M:%S"), "expected_bytes": 1239183360,
        "actual_bytes": existing.stat().st_size, "sha256": sha256(existing),
        "status": "verified_extracted", "n_tar_members": 14,
    })
    fields = ["accession", "filename", "url", "retrieved", "expected_bytes", "actual_bytes",
              "sha256", "status", "n_tar_members"]
    with (Path(OUT_T) / "96b_download_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Complete: {len(manifest)} verified files", flush=True)


if __name__ == "__main__":
    main()
