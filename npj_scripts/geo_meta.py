#!/usr/bin/env python3
"""
geo_meta.py — read a GEO ``*_series_matrix.txt.gz`` into a per-GSM annotation table.

Used by the new-cohort scripts (88a-88e) so that donor / condition / treatment come from the
deposit's own metadata instead of a hand-typed list (scientisttwo lesson: never hand-type
participant or slide IDs — derive them from the data and assert the expected counts).

    from geo_meta import read_series_matrix
    series, samples = read_series_matrix(f"{DATA}/GSE273978/GSE273978_series_matrix.txt.gz")
    samples.loc["GSM8440997"]        # title + every characteristics_ch1 field, split on ':'

Returns
    series  : dict of the !Series_* header fields
    samples : DataFrame indexed by GSM (columns: title + one column per characteristics key)
"""
from __future__ import annotations

import gzip

import pandas as pd


def _split_line(line: str) -> list[str]:
    return [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]


def read_series_matrix(path: str) -> tuple[dict, pd.DataFrame]:
    series: dict[str, str] = {}
    gsms: list[str] = []
    titles: list[str] = []
    char_rows: list[list[str]] = []

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!Series_"):
                key, _, val = line.partition("\t")
                series[key[len("!Series_"):]] = val.strip().strip('"')
            elif line.startswith("!Sample_geo_accession"):
                gsms = _split_line(line)
            elif line.startswith("!Sample_title"):
                titles = _split_line(line)
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append(_split_line(line))

    if not gsms:
        raise ValueError(f"no !Sample_geo_accession rows in {path}")
    df = pd.DataFrame({"gsm": gsms, "title": titles})

    seen: dict[str, int] = {}
    for i, row in enumerate(char_rows):
        key = row[0].split(":", 1)[0].strip().replace(" ", "_").lower() if ":" in row[0] else f"ch{i}"
        seen[key] = seen.get(key, 0) + 1
        col = key if seen[key] == 1 else f"{key}_{seen[key]}"
        df[col] = [v.split(":", 1)[1].strip() if ":" in v else v for v in row]

    if len(df) != len(char_rows[0]) if char_rows else False:
        raise ValueError("characteristics rows are not aligned with the GSM list")
    return series, df.set_index("gsm")


if __name__ == "__main__":  # manual smoke check
    import sys

    s, d = read_series_matrix(sys.argv[1])
    print("series:", s.get("title", ""))
    print(d.head().to_string())
    print(f"{len(d)} samples, columns: {list(d.columns)}")
