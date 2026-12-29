#!/usr/bin/env python3
"""
zenodo_range_download.py — resumable parallel byte-range download for Zenodo 15868389 spatial H5AD.

Uses 16 HTTP range workers because the server gives unsplittable responses to aria2. Chunks are resumed,
assembled in order and accepted only at the published size and MD5. Env: spatial Python; one worker level.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import math
import time
import urllib.request
from pathlib import Path

from config import NPJ_OBJ

URL = "https://zenodo.org/api/records/15868389/files/lupus_spatial_output.h5ad/content"
SIZE = 259194238
MD5 = "a928cc03aeff9fecec07cd98a5690623"
N_WORKERS = 16
ROOT = Path(NPJ_OBJ) / "Zenodo15868389"
FINAL = ROOT / "lupus_spatial_output.h5ad"


def fetch(index: int, step: int, chunks: Path):
    start = index * step
    end = min(SIZE - 1, (index + 1) * step - 1)
    expected = end - start + 1
    path = chunks / f"chunk_{index:02d}"
    for attempt in range(1, 31):
        current = path.stat().st_size if path.exists() else 0
        if current == expected:
            return index, expected
        if current > expected:
            raise RuntimeError(f"{path} too large: {current}>{expected}")
        request = urllib.request.Request(URL, headers={
            "User-Agent": "kidney-histology-cohort-search/1.0",
            "Range": f"bytes={start + current}-{end}",
        })
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                assert response.status == 206, (index, response.status)
                with path.open("ab") as handle:
                    while True:
                        block = response.read(262144)
                        if not block:
                            break
                        handle.write(block)
        except Exception as exc:
            print(f"chunk {index} retry {attempt}: {type(exc).__name__} {exc}", flush=True)
            time.sleep(min(15, attempt))
    current = path.stat().st_size if path.exists() else 0
    if current != expected:
        raise RuntimeError(f"chunk {index} incomplete: {current}/{expected}")
    print(f"chunk {index} complete: {expected}", flush=True)
    return index, expected


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if FINAL.exists() and FINAL.stat().st_size == SIZE:
        assert hashlib.md5(FINAL.read_bytes()).hexdigest() == MD5
        print(f"Already verified: {FINAL}")
        return
    chunks = ROOT / "chunks"
    chunks.mkdir(exist_ok=True)
    step = math.ceil(SIZE / N_WORKERS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        results = list(pool.map(lambda i: fetch(i, step, chunks), range(N_WORKERS)))
    assert sum(value for _, value in results) == SIZE
    assembled = ROOT / "lupus_spatial_output.range.h5ad"
    with assembled.open("wb") as output:
        for index in range(N_WORKERS):
            with (chunks / f"chunk_{index:02d}").open("rb") as source:
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
    assert assembled.stat().st_size == SIZE
    digest = hashlib.md5(assembled.read_bytes()).hexdigest()
    assert digest == MD5
    assembled.replace(FINAL)
    for path in chunks.glob("chunk_*"):
        path.unlink()
    chunks.rmdir()
    for name in ["lupus_spatial_output.h5ad.part", "lupus_spatial_output.segmented.h5ad",
                 "lupus_spatial_output.segmented.h5ad.aria2"]:
        path = ROOT / name
        if path.exists():
            path.unlink()
    print(f"Verified: {FINAL}; bytes={SIZE}; MD5={digest}; "
          f"SHA256={hashlib.sha256(FINAL.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
