#!/usr/bin/env python3
"""
123a_sync_public_mirrors.py — synchronise the local GitHub package and public clone.

Copies the current analysis scripts, active figure map, package metadata and 54 human-only
Supplementary Data CSV files. No git commit/push or remote operation is performed. The manifest records
byte identity. Env: /home/meng/envs/sidish_env/bin/python; sequential file I/O only.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil

from config import NPJ

NPJ = Path(NPJ)
GITHUB = NPJ / "github"
CLONE = Path.home() / "histology-programme-readout"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    assert sha(src) == sha(dst)


def main():
    assert (CLONE / ".git").exists()
    scripts = sorted((NPJ / "npj_scripts").glob("*.py"))
    for source in scripts:
        for root in [GITHUB, CLONE]:
            copy(source, root / "npj_scripts" / source.name)

    for root in [GITHUB, CLONE]:
        copy(NPJ / "npj_docs" / "FIGURES_NPJDM_MAIN.md", root / "docs" / "FIGURE_MAP.md")
    for name in ["README.md", "CITATION.cff", "ZENODO_UPLOAD.md", "requirements.txt", "LICENSE"]:
        copy(GITHUB / name, CLONE / name)

    source_tables = NPJ / "npj_submission" / "supplementary_tables"
    tables = sorted(source_tables.glob("T*.csv"))
    assert len(tables) == 54
    for root in [GITHUB, CLONE]:
        destination = root / "supplementary_data"
        destination.mkdir(parents=True, exist_ok=True)
        for old in destination.glob("T*.csv"):
            old.unlink()
        for source in tables:
            copy(source, destination / source.name)
        copy(source_tables / "INDEX.md", destination / "INDEX.md")

    result = {
        "synchronised_at": datetime.now().astimezone().isoformat(),
        "script_count": len(scripts),
        "supplementary_data_count": len(tables),
        "targets": [str(GITHUB), str(CLONE)],
        "byte_identity_checks": "passed for every copied file",
        "commit_or_push": False,
    }
    (NPJ / "npj_tables" / "123a_public_mirror_sync.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
