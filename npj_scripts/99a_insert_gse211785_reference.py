#!/usr/bin/env python3
"""Insert the GSE211785 primary paper as reference 23 and preserve first-appearance ordering."""
from pathlib import Path
import re

from config import NPJ

NEW = ("22. Abedini, A. et al. Single-cell multi-omic and spatial profiling of human kidneys "
       "implicates the fibrotic microenvironment in kidney disease progression. Nat. Genet. 56, "
       "1712–1724 (2024). https://doi.org/10.1038/s41588-024-01802-x")
PATHS = [Path(NPJ) / "2026.12.22_manuscript/MANUSCRIPT_NPJDM.md",
         Path(NPJ) / "npj_docs/MANUSCRIPT_DRAFT_NPJDM.md"]


def increment_bracket(match):
    return re.sub(r"\d+", lambda n: str(int(n.group()) + 1) if int(n.group()) >= 22
                  else n.group(), match.group())


def citation_numbers(body):
    numbers = []
    for group in re.findall(r"\[([0-9,;\s–-]+)\]", body):
        for token in re.split(r"[,;]", group):
            bounds = re.split(r"[–-]", token.strip())
            if len(bounds) == 2:
                numbers.extend(range(int(bounds[0]), int(bounds[1]) + 1))
            elif bounds[0]:
                numbers.append(int(bounds[0]))
    return numbers


def main():
    for path in PATHS:
        text = path.read_text(encoding="utf-8")
        if "Single-cell multi-omic and spatial profiling of human kidneys" not in text:
            body, references = text.split("## References", 1)
            body = re.sub(r"\[[0-9,;\s–-]+\]", increment_bracket, body)
            references = re.sub(r"(?m)^(\d+)\.", lambda m: f"{int(m.group(1)) + 1}."
                                if int(m.group(1)) >= 22 else m.group(), references)
            marker = "23. Nair, V. et al."
            assert marker in references
            references = references.replace(marker, NEW + "\n" + marker, 1)
            text = body + "## References" + references
        elif "23. Abedini" in text:
            body, references = text.split("## References", 1)
            body = body.replace("[22]", "[TEMP_GSE211785]").replace("[23]", "[22]")
            body = body.replace("[TEMP_GSE211785]", "[23]")
            references = re.sub(r"(?m)^23\. Abedini,.*\n", "", references)
            marker = "22. Nair, V. et al."
            assert marker in references
            references = references.replace(marker, NEW + "\n23. Nair, V. et al.", 1)
            text = body + "## References" + references

        paragraph_match = re.search(r"An independent boundary cohort, GSE211785.*?(?=\n\n)",
                                    text, re.S)
        assert paragraph_match
        paragraph = paragraph_match.group()
        text = text.replace(paragraph + "\n\n", "", 1)
        marker = "A fifth human cohort, GSE317226"
        assert marker in text
        text = text.replace(marker, paragraph + "\n\n" + marker, 1)
        text = text.replace("[NEW_GSE211785]", "[22]")
        path.write_text(text, encoding="utf-8")

        body, refs = text.split("## References", 1)
        first = []
        for n in citation_numbers(body):
            if n not in first:
                first.append(n)
        assert first == list(range(1, 40)), first
        numbers = [int(n) for n in re.findall(r"(?m)^(\d+)\.", refs)]
        assert numbers == list(range(1, 40)), numbers
        print(f"Verified 39 references in first-appearance order: {path}")


if __name__ == "__main__":
    main()
