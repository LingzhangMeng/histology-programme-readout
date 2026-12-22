#!/usr/bin/env python3
"""
87a_queue_watch_extract.py — watcher for the GEO spatial download queue: as each queued series
lands, verify it, extract it, classify its deposit layout and write the inventory + the exact next
step. It never scores anything by itself.

Why it stops at the inventory: the six queued deposits are not the same shape (Visium FFPE,
Visium HD 8-µm bins, mouse ENSMUSG; one series ships a counts CSV with no scale factors), and the
fixed recipe's geometry step is per deposit (`77b` for Visium, `83c` for Visium HD, `60b` for
mouse). Picking the wrong branch silently would be worse than a human/agent decision — so the
watcher hands over a classified inventory with the command to run.

It is idempotent: a series already extracted (marker `.extracted_87a`) is skipped, and a tar that
is still downloading (an aria2c `.aria2` control file next to it) is not touched.

Queue (accession:expected_bytes:expected_members — the same table as dl_spatial_ext4.sh):
  GSE310547, GSE273978, GSE233513, GSE171406, GSE308511, GSE317226, GSE300895, GSE211785,
  GSE206306, GSE200115.

Inputs : /run/media/meng/.../0_Dataset/_training_spatial/<acc>/<acc>_RAW.tar (the queue root)
Outputs: 0_Dataset/<acc>/ (extracted), 0_Dataset/_training_spatial/LANDED_INVENTORY.md,
         0_Dataset/_training_spatial/queue_watch.log
Env : /usr/bin/python3 (stdlib only — no numpy/pandas needed).
Parallelism: not needed — one tar at a time, polled every 5 min.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

from config import DATASET as _DS  # noqa: E402

DATASET = str(_DS)
ROOT = f"{DATASET}/_training_spatial"
INVENTORY = f"{ROOT}/LANDED_INVENTORY.md"
LOG = f"{ROOT}/queue_watch.log"
POLL_SECONDS = 300
MARKER = ".extracted_87a"

# the six series still in flight on 2026-12-21 (GSE310547, GSE233513, GSE171406 and GSE317226
# were already verified in ROOT and are deliberately NOT re-extracted here)
QUEUE = {
    "GSE273978": (553492480, 72),
    "GSE308511": (739921920, 108),
    "GSE300895": (1083453440, 36), "GSE211785": (1239183360, 14),
    "GSE206306": (1552967680, 21), "GSE200115": (438026240, 45),
}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def landed(acc):
    """Tar present, complete (no aria2 control file) and the expected size."""
    want, _ = QUEUE[acc]
    tar = f"{ROOT}/{acc}/{acc}_RAW.tar"
    if not os.path.exists(tar) or os.path.exists(tar + ".aria2"):
        return None
    have = os.path.getsize(tar)
    return tar if have == want else None


def classify(members):
    """Coarse deposit class from the tar member names."""
    low = "\n".join(members).lower()
    if any(k in low for k in ("008um", "binned_outputs", "square_0")):
        return "visium_hd"
    # per-sample prefixes (GSM…) that carry a tissue image vs those that only have a matrix
    per = {}
    for m in members:
        key = m.split("_")[0]
        per.setdefault(key, False)
        if "tissue_hires" in m.lower() or "spatial/" in m.lower():
            per[key] = True
    with_img = sum(per.values())
    if per and with_img == len(per):
        return "visium"
    if with_img:
        return "mixed"          # some samples have histology, others are single-cell only
    if "counts" in low and (".csv" in low or ".tsv" in low):
        return "csv_counts"
    return "other"


def peek_species(dest):
    """ENSMUSG in any features file -> mouse."""
    for root, _, files in os.walk(dest):
        for fn in files:
            if "feature" in fn.lower() and fn.endswith((".tsv", ".csv", ".txt")) or "features" in fn.lower():
                p = os.path.join(root, fn)
                try:
                    with open(p, "rb") as fh:
                        head = fh.read(4096)
                except OSError:
                    continue
                if b"ENSMUSG" in head:
                    return "mouse"
                if b"ENSG" in head:
                    return "human"
    return "unknown"


def main():
    todo = [a for a in QUEUE if not os.path.exists(f"{DATASET}/{a}/{MARKER}")]
    for a in list(todo):
        d = f"{DATASET}/{a}"
        if os.path.isdir(d) and os.listdir(d):
            log(f"{a}: {d} already present — not re-extracting (drop it from the watch manually "
                f"if it needs the 87a inventory record)")
            todo.remove(a)
    log(f"watching {len(todo)} series: {', '.join(sorted(todo))}")
    while todo:
        for acc in list(todo):
            tar = landed(acc)
            if tar is None:
                continue
            dest = f"{DATASET}/{acc}"
            os.makedirs(dest, exist_ok=True)
            log(f"{acc}: tar verified → extracting to {dest}")
            members = subprocess.run(["tar", "-tf", tar], capture_output=True, text=True).stdout.splitlines()
            subprocess.run(["tar", "-xf", tar, "-C", dest], check=True)
            cls = classify(members)
            sp = peek_species(dest)
            top = sorted({m.split("/")[0] for m in members if m.strip()})
            rec = dict(accession=acc, tar_bytes=os.path.getsize(tar), n_members=len(members),
                       layout=cls, species=sp, top_level=top[:20])
            with open(f"{dest}/{MARKER}", "w", encoding="utf-8") as fh:
                json.dump(rec, fh, indent=2)
            nxt = {"visium": "77a-style spot scores (need programme 31c + MIN_COUNTS 200), then "
                             "77b tiles (per-deposit µm/px!), 77c Phikon, 77d validation",
                   "visium_hd": "83b–83e route (8-µm bins → 7×7 pseudo-spots, µm/px = "
                                "microns_per_pixel / tissue_hires_scalef)",
                   "csv_counts": "no scale factors — inspect before scoring (handoff: GSE171406)",
                   "mixed": "mixed deposit (histology + single-cell samples) — split the samples "
                            "before scoring",
                   "other": "inspect the member list before scoring"}[cls]
            if cls == "visium" and sp == "mouse":
                nxt = "mouse route: 60a (ortholog programme) → 60b tiles → 60c/86c cross-species"
            with open(INVENTORY, "a", encoding="utf-8") as fh:
                fh.write(f"\n## {acc} — landed {time.strftime('%Y-%m-%d %H:%M')}\n"
                         f"- layout: **{cls}** · species: **{sp}** · {len(members)} members, "
                         f"{os.path.getsize(tar):,} bytes\n"
                         f"- top level: {', '.join(top[:12])}\n- next: {nxt}\n")
            log(f"{acc}: landed · layout={cls} species={sp} · {len(members)} members")
            todo.remove(acc)
        if todo:
            time.sleep(POLL_SECONDS)
    log("queue complete — every watched series is extracted and inventoried")


if __name__ == "__main__":
    main()
