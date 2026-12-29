#!/usr/bin/env python3
"""
121a_reconstruct_primary_source.py — reconstruct both Markdown sources from the authoritative DOCX.

The current primary DOCX supplies the title, author layout, the manually edited declaration/code
paragraphs and, since the second reconciliation, the abstract and the ethics statement. The working
Markdown template supplies markup for the rest of the scientific body. Both outputs share the same
title, front matter and scientific body; only their internal status preambles differ. Superscript
markers are written in pandoc's caret syntax, because pandoc drops raw <sup> tags when it writes DOCX.
Env: /home/meng/envs/sidish_env/bin/python.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from config import NPJ

NPJ = Path(NPJ)
WORKING = NPJ / "npj_docs" / "MANUSCRIPT_DRAFT_NPJDM.md"
PRIMARY = NPJ / "2026.12.22_manuscript" / "MANUSCRIPT_NPJDM.md"
CURRENT = NPJ / "2026.12.22_manuscript" / "MANUSCRIPT_NPJDM.docx"
BACKUP_ROOT = NPJ / "npj_obj" / "p0_source_reconciliation_20261229b" / "source_before"
BACKUP = BACKUP_ROOT / "2026.12.22_manuscript" / "MANUSCRIPT_NPJDM.docx"
WORKING_TEMPLATE = BACKUP_ROOT / "npj_docs" / "MANUSCRIPT_DRAFT_NPJDM.md"
EXPECTED_AUTHORITATIVE_SHA256 = "be2d2079dc856e66ab58d98d553bfc7dde6185d9c501520b4eed9559894b6614"
MANIFEST = NPJ / "npj_tables" / "121a_source_reconciliation.json"
RECONCILED = "2026-12-29 (second reconciliation)"
MANUAL_SECTIONS = ["Code availability", "Acknowledgments", "Author contributions", "Competing interests"]
DOCX_SECTIONS = ["Abstract", "Ethics"]
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paragraphs(path: Path) -> list[ET.Element]:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    return list(root.iter(W + "p"))


def text(paragraph: ET.Element) -> str:
    return "".join(node.text or "" for node in paragraph.iter(W + "t")).strip()


def markdown_runs(paragraph: ET.Element) -> str:
    """Paragraph text as Markdown, superscript runs in pandoc's caret syntax.

    Pandoc drops raw <sup> tags when it writes DOCX, so the first reconciliation's output lost the
    affiliation and correspondence markers in the rebuilt manuscript. `^…^` becomes a real
    superscript run; a literal asterisk inside a marker is escaped.
    """
    parts = []
    for run in paragraph.findall(W + "r"):
        value = "".join(node.text or "" for node in run.iter(W + "t"))
        if not value:
            continue
        valign = run.find(f"./{W}rPr/{W}vertAlign")
        if valign is not None and valign.get(W + "val") == "superscript":
            value = "^" + value.replace("*", "\\*") + "^"
        parts.append(value)
    return "".join(parts).strip()


def following_paragraph(items: list[str], heading: str) -> str:
    start = items.index(heading)
    for value in items[start + 1:]:
        if value:
            return value
    raise AssertionError(f"no paragraph after {heading}")


def replace_section(markdown: str, heading: str, paragraph: str, level: str = "##") -> str:
    marker = f"{level} {heading}\n"
    start = markdown.index(marker)
    next_heading = markdown.find(f"\n{level} ", start + len(marker))
    assert next_heading >= 0, heading
    return markdown[:start] + f"{marker}\n{paragraph}\n" + markdown[next_heading:]


def main():
    assert BACKUP.exists() and WORKING_TEMPLATE.exists()
    current_hash = sha256(BACKUP)
    assert current_hash == EXPECTED_AUTHORITATIVE_SHA256, "unexpected authoritative DOCX backup hash"

    docx = paragraphs(BACKUP)
    values = [text(p) for p in docx]
    title = values[0]
    assert title == ("Matched Evaluation of Transductive Deep Adaptation Networks for Cross Cohort "
                     "Kidney Histology Programme Readout")
    assert values[2] == "Affiliations"
    assert values[8] == "#These authors contributed equally to this study."
    assert values[9].startswith("*Correspondence should be addressed to Peng Huang")

    original_working = WORKING_TEMPLATE.read_text(encoding="utf-8")
    assert "ten human cohorts (99 capture units, 83 donors)" in original_working
    assert "GSE333529 [35]" in original_working and "GSE226533" in original_working

    manual = {heading: following_paragraph(values, heading) for heading in MANUAL_SECTIONS}
    # the four typographic corrections of the 2026-12-29 morning pass are now in the DOCX itself
    assert "figure scripts)" in manual["Code availability"] and "GitHub" in manual["Code availability"]
    assert "was funded" in manual["Acknowledgments"]
    assert "conceived the study; Lingzhang" in manual["Author contributions"]
    typographic_corrections = []

    revised_working = original_working
    for heading, paragraph in manual.items():
        revised_working = replace_section(revised_working, heading, paragraph)
    # the PI's revised abstract and ethics statement come from the DOCX, not from the template
    from_docx = {heading: following_paragraph(values, heading) for heading in DOCX_SECTIONS}
    revised_working = replace_section(revised_working, "Abstract", from_docx["Abstract"])
    revised_working = replace_section(revised_working, "Ethics", from_docx["Ethics"], level="###")

    body = "## Abstract" + revised_working.split("## Abstract", 1)[1]
    abstract = body.split("## Abstract", 1)[1].split("## Introduction", 1)[0].strip()
    assert " ".join(abstract.split()) == " ".join(from_docx["Abstract"].split())
    assert len(abstract.split()) == 150
    assert "【" not in body, "a PI placeholder is still in the body"

    affiliations = "\n\n".join(markdown_runs(p) for p in docx[3:8])
    front = f"""## Title

**{title}**

{markdown_runs(docx[1])}

**Affiliations**

{affiliations}

{markdown_runs(docx[8])}

{" ".join(markdown_runs(docx[9]).split())}

"""
    common = front + body
    primary_status = f"""# Manuscript — npj Digital Medicine (histology-AI arm)

**Status:** primary source reconstructed {RECONCILED} from the current authoritative DOCX. Title case,
author layout, equal-contribution and correspondence notes, abstract, ethics approval, code
availability, funding, author contributions and competing interests are taken from that DOCX.
PPI/registration statements, the journal's initials-mapped contribution format and the separate
data/figure DOI remain PI-controlled inputs.

---

"""
    working_status = f"""# Manuscript draft — npj Digital Medicine (histology-AI arm)

**Status:** working source reconciled {RECONCILED} with the current authoritative primary DOCX, formatted
for the npj Digital Medicine *Article* content type. The narrative covers ten human cohorts and five
later boundary deposits, including two prospectively evaluated cohorts. Figures: `npj_plots/82a…82f_*`;
prospective feasibility is in main Fig. 2f, with per-donor and external clinical detail in Supplementary
Fig. S4d–f. PPI/registration statements, the journal's initials-mapped contribution format and the
separate data/figure DOI remain PI-controlled inputs.

---

"""
    primary_text = primary_status + common
    working_text = working_status + common
    assert primary_text.split("## Title", 1)[1] == working_text.split("## Title", 1)[1]
    assert primary_text.split("## Abstract", 1)[1] == working_text.split("## Abstract", 1)[1]

    PRIMARY.write_text(primary_text, encoding="utf-8")
    WORKING.write_text(working_text, encoding="utf-8")
    result = {
        "reconstructed_at": datetime.now().astimezone().isoformat(),
        "source_authority": "preserved authoritative primary DOCX captured before reconciliation",
        "authoritative_docx": str(BACKUP),
        "rebuilt_output_docx": str(CURRENT),
        "authoritative_docx_backup": str(BACKUP),
        "authoritative_docx_sha256": current_hash,
        "working_markdown_template_sha256": hashlib.sha256(original_working.encode()).hexdigest(),
        "primary_markdown": str(PRIMARY),
        "primary_markdown_sha256": sha256(PRIMARY),
        "working_markdown": str(WORKING),
        "working_markdown_sha256": sha256(WORKING),
        "abstract_words": len(abstract.split()),
        "title": title,
        "manual_sections_preserved": manual,
        "docx_sections": from_docx,
        "superscript_markup": "pandoc caret syntax (^…^); <sup> tags are dropped by pandoc in DOCX output",
        "typographic_corrections": typographic_corrections,
        "scientific_body_shared": True,
        "author_front_shared": True,
    }
    MANIFEST.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
