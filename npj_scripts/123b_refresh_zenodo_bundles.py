#!/usr/bin/env python3
"""
123b_refresh_zenodo_bundles.py — rebuild the local derived-table and figure Zenodo zip files.

Includes every regular file in npj_tables and only current .pdf/.jpeg files in the manuscript main
and supplementary figure folders, plus the combined SI-figure PDF and figure documentation. Stale
.jpg/.png/.svg previews are excluded. Writes a SHA-256 manifest; no upload is performed.
Env: /home/meng/envs/sidish_env/bin/python; sequential compression only.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import zipfile

from config import NPJ

NPJ = Path(NPJ)
OUT = NPJ / "zenodo"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(name: str, files: list[Path]):
    destination = OUT / name
    temporary = OUT / f".{name}.tmp"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, path.relative_to(NPJ).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
    os.replace(temporary, destination)
    return {
        "file": name,
        "members": len(files),
        "bytes": destination.stat().st_size,
        "sha256": sha(destination),
    }


def main():
    tables = sorted(path for path in (NPJ / "npj_tables").iterdir() if path.is_file())
    figure_root = NPJ / "2026.12.22_manuscript" / "figures"
    figures = sorted(path for directory in [figure_root / "main", figure_root / "supplementary"]
                     for path in directory.iterdir() if path.suffix in {".pdf", ".jpeg"})
    figures += [figure_root / "Combined_Supplementary_Figures_S1-S4.pdf",
                figure_root / "README_figures.md", figure_root / "LEGENDS_combined_supplementary_figures.md"]
    result = {
        "built_at": datetime.now().astimezone().isoformat(),
        "bundles": [
            build("npjdm_derived_tables_v1.0.0.zip", tables),
            build("npjdm_figures_v1.0.0.zip", figures),
        ],
        "upload_performed": False,
        "stale_preview_extensions_excluded": [".jpg", ".png", ".svg"],
    }
    (OUT / "bundle_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
