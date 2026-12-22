#!/usr/bin/env python3
"""
95a_references_nature_style.py — rewrite the npj DM reference list in Nature style.

npj Digital Medicine uses Nature reference style:
  * ≤5 authors → list every author; >5 → first author + et al.
  * initials with full stops, surname first ("de Boer, I. H.")
  * abbreviated italic journal, **bold volume**, pages, year in parentheses
  * DOI only where a paper has no volume/pages (preprints: "Preprint at https://doi.org/…")

Source: Crossref metadata (author lists are fetched in full here — the first build had been
truncated to three + et al.). The two ML-conference entries have no DOI and are formatted by hand.
Entry 39 (the companion manuscript, "in preparation") is dropped from the numbered list — it is
cited in the text instead.

Outputs: rewrites the `## References` block of npj_docs/MANUSCRIPT_DRAFT_NPJDM.md and
npj_docs/REFERENCES_NPJDM.md (prefix 95a_). Cache: /tmp/crossref_cache.json.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import urllib.request

from pathlib import Path

BASE = str(Path(__file__).resolve().parents[1])   # the manuscript folder (or the repo root)
DRAFT = f"{BASE}/npj_docs/MANUSCRIPT_DRAFT_NPJDM.md"
REFS = f"{BASE}/npj_docs/REFERENCES_NPJDM.md"
CACHE = "/tmp/crossref_cache.json"
MAILTO = "lzmeng@gxams.org.cn"

DOIS = {
    1: "10.1016/j.kint.2020.08.039",
    2: "10.1038/s41392-026-02653-0",
    3: "10.1016/j.kint.2026.03.020",
    4: "10.1093/jimmun/vkag100",
    5: "10.1016/j.csbj.2021.06.043",
    6: "10.1101/2023.07.21.23292757",
    7: "10.1038/s41591-024-02857-3",
    8: "10.1016/j.media.2022.102559",
    9: "10.1101/2025.02.09.25321567",
    10: "10.64898/2026.11.17.26368273",
    11: "10.1038/s41746-025-02020-3",
    12: "10.64898/2026.06.15.732498",
    13: "10.1016/j.media.2026.104197",
    14: "10.1038/s41467-026-78947-2",
    15: "10.52202/079017-1704",
    16: "10.1093/bioadv/vbag202",
    17: "10.64898/2026.09.07.749926",
    18: "10.64898/2026.10.23.760875",
    19: "10.64898/2026.09.30.755663",
    20: "10.64898/2026.10.27.762235",
    21: "10.1371/journal.pcbi.1014757",
    24: "10.1007/978-3-319-49409-8_35",
    25: "10.1609/aaai.v32i1.11784",
    26: "10.1016/j.compbiomed.2023.107912",
    27: "10.1093/biostatistics/kxj037",
    28: "10.1109/38.946629",
    29: "10.1111/his.15180",
    30: "10.1111/ecog.02881",
    31: "10.1080/01621459.2020.1801451",
    32: "10.1016/j.nbscr.2026.100152",
    33: "10.1038/s41598-020-59384-7",
    34: "10.1136/bmj.m441",
    35: "10.1002/sim.9025",
    36: "10.1136/bmj-2023-074821",
    37: "10.1016/j.landig.2025.01.013",
    38: "10.1136/bmj-2023-078378",
}

# Nature-style journal abbreviations (Crossref sometimes gives the full title)
ABBREV = {
    "BMJ": "BMJ",
    "Kidney International": "Kidney Int.",
    "Medical Image Analysis": "Med. Image Anal.",
    "Signal Transduction and Targeted Therapy": "Signal Transduct. Target. Ther.",
    "The Journal of Immunology": "J. Immunol.",
    "Computational and Structural Biotechnology Journal": "Comput. Struct. Biotechnol. J.",
    "Nature Medicine": "Nat. Med.",
    "npj Digital Medicine": "npj Digit. Med.",
    "Nature Communications": "Nat. Commun.",
    "Advances in Neural Information Processing Systems 37": "Adv. Neural Inf. Process. Syst. 37",
    "Bioinformatics Advances": "Bioinform. Adv.",
    "PLOS Computational Biology": "PLOS Comput. Biol.",
    "Lecture Notes in Computer Science": "Lect. Notes Comput. Sci.",
    "Proceedings of the AAAI Conference on Artificial Intelligence": "Proc. AAAI Conf. Artif. Intell.",
    "Computers in Biology and Medicine": "Comput. Biol. Med.",
    "Biostatistics": "Biostatistics",
    "IEEE Computer Graphics and Applications": "IEEE Comput. Graph. Appl.",
    "Histopathology": "Histopathology",
    "Ecography": "Ecography",
    "Journal of the American Statistical Association": "J. Am. Stat. Assoc.",
    "Neurobiology of Sleep and Circadian Rhythms": "Neurobiol. Sleep Circadian Rhythms",
    "Scientific Reports": "Sci. Rep.",
    "Statistics in Medicine": "Stat. Med.",
    "The Lancet Digital Health": "Lancet Digit. Health",
}

# entries without a DOI (hand-formatted, Nature style)
MANUAL = {
    22: "Ganin, Y. & Lempitsky, V. Unsupervised domain adaptation by backpropagation. "
        "In Proc. 32nd International Conference on Machine Learning (ICML) 1180\u20131189 "
        "(PMLR, 2015).",
    23: "Long, M., Cao, Y., Wang, J. & Jordan, M. I. Learning transferable features with deep "
        "adaptation networks. In Proc. 32nd International Conference on Machine Learning (ICML) "
        "97\u2013105 (PMLR, 2015).",
}


def fetch(doi):
    url = f"https://api.crossref.org/works/{doi}?mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": f"npjdm-refs/1.0 (mailto:{MAILTO})"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as fh:
                return json.load(fh)["message"]
        except Exception as exc:                       # noqa: BLE001
            print(f"   retry {attempt + 1} for {doi}: {exc}")
            time.sleep(2 * (attempt + 1))
    return None


def authors_nature(author_list):
    """Nature: ≤5 → all of them; >5 → first + et al."""
    names = []
    for a in author_list:
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if not fam:
            names.append(a.get("name", "").strip())
            continue
        initials = " ".join(f"{p[0]}." for p in re.split(r"[\s\-]+", giv) if p)
        names.append(f"{fam}, {initials}".strip().rstrip(","))
    if not names:
        return ""
    if len(names) > 5:
        return names[0] + " et al."
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " & " + names[-1]


def entry_from_crossref(m):
    au = authors_nature(m.get("author", []))
    title = html.unescape((m.get("title") or [""])[0]).replace("\u2010", "-").strip().rstrip(".")
    full = ((m.get("container-title") or [""])[0] or "").strip()
    short = ((m.get("short-container-title") or [""])[0] or "").strip()
    journal = ABBREV.get(full) or ABBREV.get(short) or short or full
    vol = (m.get("volume") or "").strip()
    page = (m.get("page") or "").strip() or (m.get("article-number") or "").strip()
    page = page.replace("-", "\u2013")
    issued = (m.get("issued", {}) or {}).get("date-parts", [[None]])[0]
    year = issued[0] if issued and issued[0] else ""
    doi = m.get("DOI", "")
    if m.get("type") == "posted-content" or full.lower() in ("biorxiv", "medrxiv", ""):
        return f"{au} {title}. Preprint at https://doi.org/{doi} ({year})."
    if journal not in ABBREV.values() and journal not in ABBREV:
        print(f"   [warn] unmapped journal: {journal!r}")
    if vol and page:
        tail = f"{journal} {vol}, {page} ({year})."
    elif vol:
        tail = f"{journal} {vol} ({year})."
    elif page:
        tail = f"{journal}, {page} ({year})."
    else:
        tail = f"{journal} ({year})."
    return f"{au} {title}. {tail}"


def main():
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    src = open(REFS).read()
    entries = {}
    for line in src.splitlines():
        m = re.match(r"^(\d+)\.\s+(.*)$", line.strip())
        if m:
            entries[int(m.group(1))] = m.group(2)
    print(f"parsed {len(entries)} reference entries")

    out = {}
    for n in sorted(entries):
        if n in MANUAL:
            out[n] = MANUAL[n]
            continue
        body = entries[n]
        doi = DOIS.get(n)
        if not doi:
            if n == 39:
                continue                               # companion manuscript -> cited in text
            print(f"  [{n}] no DOI, keeping as-is")
            out[n] = body
            continue
        if doi not in cache:
            cache[doi] = fetch(doi)
            json.dump(cache, open(CACHE, "w"))
        m = cache[doi]
        if not m:
            print(f"  [{n}] crossref failed for {doi} — keeping as-is")
            out[n] = body
            continue
        out[n] = entry_from_crossref(m)

    new_block = "\n".join(f"{n}. {out[n]}" for n in sorted(out))
    # draft: replace from the "## References" line up to the next "## "
    s = open(DRAFT).read()
    i = s.index("## References")
    j = s.index("\n## ", i + 5)
    block = ("## References\n\n" + new_block + "\n")
    open(DRAFT, "w").write(s[:i] + block + s[j:])
    # REFERENCES_NPJDM.md: keep the header note, replace the numbered list
    r = open(REFS).read()
    k = r.index("1. ")
    open(REFS, "w").write(
        "# References — npj Digital Medicine arm\n\n"
        "Nature style (npj Digital Medicine): ≤5 authors listed, >5 first author + et al.; initials\n"
        "with full stops; italic abbreviated journal, **bold volume**, year in parentheses.\n"
        "Author lists are complete (Crossref, rebuilt by `npj_scripts/95a_references_nature_style.py`).\n"
        "The companion manuscript is cited in the text, not numbered.\n\n" + new_block + "\n")
    print(f"wrote {len(out)} entries into both files")
    return out


if __name__ == "__main__":
    res = main()
    for n in sorted(res)[:6]:
        print(f"  {n}. {res[n][:180]}")
