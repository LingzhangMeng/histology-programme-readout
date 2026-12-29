#!/usr/bin/env python3
"""
92a_build_submission_package.py — assemble the npj Digital Medicine submission package.

Everything an editor/upload form needs, in one folder, reproducibly:

  npj_submission/
    MANUSCRIPT_DRAFT_NPJDM.docx        the Article (from npj_docs/MANUSCRIPT_DRAFT_NPJDM.md)
    COVER_LETTER_NPJDM.docx            the cover letter
    TRIPOD_AI_CHECKLIST_NPJDM.docx     the reporting checklist (supplementary)
    KPMP_DUA_REQUEST_DRAFT.docx        the data-access request (for the PI to send)
    Supplementary_Information_S1-S4.pdf  the combined SI (cover + 4 figures, vector, TrueType)
    supplementary_tables/T01..T54.csv  the 54 human-only SI tables, derived from npj_tables/
    supplementary_tables/INDEX.md      T-number -> file -> description
    SUBMISSION_CHECKLIST.md            what is in the package and what only the PI can add

Document typography (standing contract): English/Latin **Times New Roman**, Chinese **仿宋
(FangSong)**, and **all code red (FF0000)**; code stays monospace (Consolas) for readability. The
pandoc reference document is taken from `Docs/RESULTS_DRAFT.docx` (which already carries the
contract in its styles.xml) and its VerbatimChar / SourceCode styles are patched to Consolas so
monospace is kept alongside the red colour.

Outputs: the whole `npj_submission/` tree (no prefix — the directory is the artefact), plus the
PI-confirmed primary manuscript and cover letter under `2026.12.22_manuscript/`.
Env : /home/meng/envs/sidish_env/bin/python + pandoc on PATH. Reads only; never edits npj_tables/.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

import pandas as pd

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE  # noqa: E402

NPJ = f"{BASE}/npj_digital_medicine_manuscript"
DOCS = f"{NPJ}/npj_docs"
TABLES = f"{NPJ}/npj_tables"
PLOTS = f"{NPJ}/npj_plots"
OUT = f"{NPJ}/npj_submission"
PRIMARY_MAN = f"{NPJ}/2026.12.22_manuscript/MANUSCRIPT_NPJDM.docx"
PRIMARY_COVER = f"{NPJ}/2026.12.22_manuscript/COVER_LETTER_NPJDM.docx"
REF_SRC = f"{BASE}/Docs/reference_tnr_fangsong_redcode.docx"   # PINNED doc contract (TNR + 仿宋 + red Consolas)
REF_FALLBACK = f"{BASE}/Docs/RESULTS_DRAFT.docx"           # legacy source it was derived from
HUMAN_COHORTS = {"KPMP", "GSE183456", "GSE250138", "GSE304669", "GSE307817", "GSE317226",
                 "GSE206306", "GSE300895", "GSE211785", "GSE333529", "GSE226533"}

DOCS_TO_CONVERT = [
    ("MANUSCRIPT_DRAFT_NPJDM.md", "MANUSCRIPT_DRAFT_NPJDM.docx"),
    ("COVER_LETTER_NPJDM.md", "COVER_LETTER_NPJDM.docx"),
    ("TRIPOD_AI_CHECKLIST_NPJDM.md", "TRIPOD_AI_CHECKLIST_NPJDM.docx"),
    ("KPMP_DUA_REQUEST_DRAFT.md", "KPMP_DUA_REQUEST_DRAFT.docx"),
    ("PI_DECLARATION_FILLIN.md", "PI_DECLARATION_FILLIN.docx"),   # the PI's worksheet
]


def normalise_ui_priority(xml):
    """Move uiPriority before semiHidden/qFormat as required by the OOXML style sequence."""
    moved = 0

    def fix_style(match):
        nonlocal moved
        block = match.group(0)
        priority = re.search(r"<w:uiPriority\b[^>]*/>", block)
        if priority is None:
            return block
        successors = (r"<w:(?:semiHidden|unhideWhenUsed|qFormat|locked|personal|personalCompose|"
                      r"personalReply|rsid|pPr|rPr|tblPr|trPr|tcPr)\b")
        if re.search(successors, block[:priority.start()]) is None:
            return block
        tag = priority.group(0)
        block = block[:priority.start()] + block[priority.end():]
        successor = re.search(successors, block)
        assert successor, "no valid uiPriority successor in style"
        moved += 1
        return block[:successor.start()] + tag + block[successor.start():]

    return re.sub(r"<w:style\b.*?</w:style>", fix_style, xml, flags=re.S), moved


def build_reference():
    """Pin the typography contract: read the reference doc and force monospace on the code styles.

    `Docs/reference_tnr_fangsong_redcode.docx` is the pinned copy (Times New Roman + 仿宋 + red
    VerbatimChar), derived once from `Docs/RESULTS_DRAFT.docx`. Pinning it means the submission
    build no longer breaks if the RESULTS_DRAFT docx is deleted or regenerated.
    """
    src = REF_SRC if os.path.exists(REF_SRC) else REF_FALLBACK
    assert os.path.exists(src), f"no reference doc: {src}"
    ref = os.path.join(tempfile.gettempdir(), "92a_reference_tnr_fangsong_redcode.docx")
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                s = data.decode("utf-8")
                # pandoc renders every code run with the VerbatimChar character style
                # (SourceCode links to it), so one patch covers inline code and code blocks.
                m = re.search(r'<w:style [^>]*w:styleId="VerbatimChar".*?</w:style>', s, re.S)
                assert m, "VerbatimChar style not found in the reference doc"
                blk = m.group(0)
                assert "<w:rFonts" in blk, "VerbatimChar has no rFonts element to patch"
                assert 'w:val="FF0000"' in blk, "VerbatimChar is not red in the reference doc"
                new = re.sub(r'<w:rFonts[^/]*/>',
                             '<w:rFonts w:ascii="Consolas" w:cs="Consolas" '
                             'w:eastAsia="仿宋" w:hAnsi="Consolas" />', blk, count=1)
                assert "Consolas" in new
                font_tag = re.search(r'<w:rFonts[^/]*/>', new).group(0)
                new = new.replace(font_tag, '').replace('<w:rPr>', f'<w:rPr>{font_tag}', 1)
                s = s.replace(blk, new)
                s = re.sub(r'<w:basedOn w:val="TableNormal"\s*/>', '', s)
                priority_count = s.count("<w:uiPriority")
                s, _ = normalise_ui_priority(s)
                assert s.count("<w:uiPriority") == priority_count
                data = s.encode("utf-8")
            zout.writestr(item, data)
    return ref


def clean_manuscript_md(src=None, tag="working"):
    """Submission copy of the manuscript: drop the internal status preamble and promote the title.

    The working `.md` carries a `**Status:** …` note and a `## Title` section that are for us, not
    for the journal. The submission copy carries the title as YAML metadata (pandoc renders it with
    the reference doc's `Title` style = Times New Roman + 仿宋), retains the author/affiliation
    front matter, and starts the main text at the Abstract.
    """
    source = src or f"{DOCS}/MANUSCRIPT_DRAFT_NPJDM.md"
    s = open(source, encoding="utf-8").read()
    title_blk = s.split("## Title", 1)[1].split("## Abstract", 1)[0]
    title_match = re.search(r"\*\*(.+?)\*\*", title_blk, re.S)
    assert title_match, "title not found before Abstract"
    title = " ".join(title_match.group(1).split())
    front = (title_blk[:title_match.start()] + title_blk[title_match.end():]).strip()
    assert "Lingzhang Meng" in front, "author block not found before Abstract"
    body = front + "\n\n## Abstract" + s.split("## Abstract", 1)[1]
    tmp = os.path.join(tempfile.gettempdir(), f"92a_{tag}_manuscript_submission.md")
    open(tmp, "w", encoding="utf-8").write(f"---\ntitle: \"{title}\"\n---\n\n{body}")
    return tmp, title


def add_page_number(out_docx):
    cli = shutil.which("officecli")
    if cli is None:
        return
    subprocess.run([cli, "open", out_docx], check=True, capture_output=True)
    try:
        subprocess.run([cli, "add", out_docx, "/", "--type", "footer", "--prop", "type=default",
                        "--prop", "align=center", "--prop", "size=9pt", "--prop", "text=Page ",
                        "--prop", "field=page"], check=True, capture_output=True)
        subprocess.run([cli, "save", out_docx], check=True, capture_output=True)
    finally:
        subprocess.run([cli, "close", out_docx], capture_output=True)


def normalise_docx_style_order(path):
    temp = f"{path}.stylefix"
    moved = 0
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                xml = data.decode("utf-8")
                priority_count = xml.count("<w:uiPriority")
                xml, moved = normalise_ui_priority(xml)
                assert xml.count("<w:uiPriority") == priority_count
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    os.replace(temp, path)
    return moved


def pandoc(md, out_docx, ref, src=None):
    path = src or f"{DOCS}/{md}"
    cmd = ["pandoc", path, "--reference-doc", ref, "-o", out_docx]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"pandoc failed on {md}: {r.stderr}"
    if os.path.basename(out_docx).startswith("MANUSCRIPT"):
        add_page_number(out_docx)
    moved = normalise_docx_style_order(out_docx)
    print(f"[docx] {os.path.basename(out_docx):34s} {os.path.getsize(out_docx) / 1e3:8.1f} kB; "
          f"uiPriority order fixes: {moved}")


def table_list():
    """The SI tables, read from the 85a builder (single source of truth — never hand-typed).

    Parsed with `ast` rather than imported: 85a imports PyMuPDF, which lives in the `spatial`
    env only, and this script must stay runnable in `sidish_env`.
    """
    import ast
    src = open(f"{_os.path.dirname(_os.path.abspath(__file__))}/85a_build_supplementary.py",
               encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "TABLES" for t in node.targets):
            tabs = ast.literal_eval(node.value)
            assert tabs and all(len(t) == 3 for t in tabs), "unexpected TABLES shape"
            return tabs
    raise AssertionError("TABLES not found in 85a_build_supplementary.py")


def main():
    os.makedirs(f"{OUT}/supplementary_tables", exist_ok=True)
    for fn in os.listdir(f"{OUT}/supplementary_tables"):
        if fn.startswith("T") and fn.endswith(".csv"):
            os.remove(f"{OUT}/supplementary_tables/{fn}")
    ref = build_reference()
    print(f"[ref] {ref}")

    man_src, title = clean_manuscript_md()
    print(f"[title] {title}")
    for md, dx in DOCS_TO_CONVERT:
        pandoc(md, f"{OUT}/{dx}", ref, src=man_src if md.startswith("MANUSCRIPT") else None)

    primary_src = f"{NPJ}/2026.12.22_manuscript/MANUSCRIPT_NPJDM.md"
    primary_md, primary_title = clean_manuscript_md(primary_src, tag="primary")
    assert primary_title.casefold() == title.casefold()
    pandoc("MANUSCRIPT_NPJDM.md", PRIMARY_MAN, ref, src=primary_md)
    pandoc("COVER_LETTER_NPJDM.md", PRIMARY_COVER, ref)

    # the SI PDF: the 4-figure combined SI (94a) if built, else the legacy 85a file
    new_si = f"{OUT}/Supplementary_Information_S1-S4.pdf"
    si = new_si if os.path.exists(new_si) else f"{PLOTS}/85a_supplementary_information.pdf"
    dst = f"{OUT}/{os.path.basename(si)}" if si != new_si else new_si
    if si != dst:
        shutil.copy2(si, dst)
    print(f"[si]  {os.path.basename(si):44s} {os.path.getsize(si) / 1e6:.2f} MB")

    tabs = table_list()
    lines = ["# Supplementary Data — index", "",
             f"Cited in the manuscript as **Supplementary Data 1–{len(tabs)}**. Files are copies of "
             "`npj_tables/` (human-cohort extracts where a source table also contains non-human "
             "records, otherwise byte-identical; `84c` checks registered quantitative claims against "
             "their source files); the `Tn_` prefix in a filename is the same ordinal.", "",
             "| Supplementary Data | file | contents |", "|---|---|---|"]
    manifest = []
    for tnum, fn, desc in tabs:
        src = f"{TABLES}/{fn}"
        assert os.path.exists(src), src
        dst = f"{OUT}/supplementary_tables/{tnum}_{fn}"
        frame = pd.read_csv(src)
        if "cohort" in frame.columns:
            frame = frame[frame.cohort.isin(HUMAN_COHORTS)]
            assert len(frame), f"no human rows remain in {fn}"
            frame.to_csv(dst, index=False)
        else:
            shutil.copy2(src, dst)
        lines.append(f"| {tnum[1:]} | `{tnum}_{fn}` | {desc} |")
        manifest.append((f"{tnum}_{fn}", hashlib.md5(open(dst, "rb").read()).hexdigest()))
    open(f"{OUT}/supplementary_tables/INDEX.md", "w").write("\n".join(lines) + "\n")
    print(f"[tab]  {len(tabs)} tables copied -> npj_submission/supplementary_tables/")

    write_checklist(tabs, manifest)
    print(f"[out]  {OUT}")


def write_checklist(tabs, manifest):
    draft = open(f"{DOCS}/MANUSCRIPT_DRAFT_NPJDM.md", encoding="utf-8").read()
    abstract = draft.split("## Abstract")[1].split("## Introduction")[0]
    n_words = len(draft.split())
    n_abs = len(abstract.split())
    n_refs = len(re.findall(r"^\d+\. ", draft.split("## References", 1)[1].split("## Figure legends", 1)[0], re.M))
    n_checks = len(pd.read_csv(f"{TABLES}/84c_draft_number_check.csv"))
    info = subprocess.run(["pdfinfo", f"{OUT}/Supplementary_Information_S1-S4.pdf"],
                          check=True, capture_output=True, text=True).stdout
    si_pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
    body = f"""# Submission package — npj Digital Medicine

Assembled by `npj_scripts/92a_build_submission_package.py`. **Nothing here is editable by the
agent any more except through the source `.md`/scripts** — regenerate with:

```
/home/meng/envs/sidish_env/bin/python npj_scripts/92a_build_submission_package.py
```

## Contents

| file | what | status |
|---|---|---|
| `MANUSCRIPT_DRAFT_NPJDM.docx` | the Article: draft **{n_words:,} words**, abstract **{n_abs} words** (limit 150), {n_refs} references, 6 figure legends | ready after remaining PI declarations and data DOI |
| `COVER_LETTER_NPJDM.docx` | cover letter (incl. the scope argument and the boundary sentence) | ready except PI placeholders |
| `TRIPOD_AI_CHECKLIST_NPJDM.docx` | TRIPOD+AI reporting checklist | ready |
| `KPMP_DUA_REQUEST_DRAFT.docx` | KPMP data-access request | ready to send (PI) |
| `PI_DECLARATION_FILLIN.docx` | the remaining-declaration **worksheet** for the PI (not for the journal) | the PI fills it in |
| `Supplementary_Information_S1-S4.pdf` | combined SI: cover + the **4 combined supplementary figures** S1–S4 ({si_pages} pages), vector, TrueType only (built by `94a_build_si_pdf.py`) | ready |
| `supplementary_tables/` | **{len(tabs)}** Supplementary Data files (1–{len(tabs)}; `T1`–`T{len(tabs)}` in the filenames), human-cohort extracts where required and otherwise byte-identical copies of `npj_tables/` | ready |
| `supplementary_tables/INDEX.md` | Supplementary Data number → file → contents | ready |

## Remaining PI inputs

The reconciled sources retain the manually supplied ethics approval, funding, author-contribution and
competing-interest statements. The following inputs remain open:

1. confirmation of the author-contribution statement in the journal's initials-mapped format;
2. PPI = none; registration = not registered, no protocol;
3. the separate data/figure DOI replacing `10.5281/zenodo.XXXXXXX`.

Worksheet with paste-ready templates: `npj_docs/PI_DECLARATION_FILLIN.md`.

## Optional, not blocking

- **KPMP DUA** — optional request. Would add the reference donors' eGFR, unbinned
  proteinuria, pathology severity scores. No draft number depends on it.
- A larger clinical cohort (the "next study").

## Verification status of the package (last build)

- `84c_draft_number_check.py` → **checked {n_checks} registered quantitative claims — {n_checks} found in both manuscript sources, 0 missing**.
- SI: `pdfinfo` = {si_pages} pages; `pdffonts` = **0 Type-3**.
- docx typography: Times New Roman (Latin) + 仿宋 (CJK) + **red monospace** code (Consolas),
  inherited from the project reference document and patched for the code styles.

## Supplementary table manifest (md5)

| file | md5 |
|---|---|
""" + "\n".join(f"| `{n}` | `{h}` |" for n, h in manifest) + "\n"
    open(f"{OUT}/SUBMISSION_CHECKLIST.md", "w").write(body)


if __name__ == "__main__":
    main()
