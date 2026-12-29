#!/usr/bin/env python3
"""Insert the GSE323994/GSE233512 primary papers as references 36/37 with ordered citations."""
from pathlib import Path
import re

from config import NPJ

NEW = ("36. Harris, P. S. et al. Spatial transcriptomics reveals renal ER stress in alcohol-associated "
       "kidney injury. Alcohol 137, 107462 (2026).\n"
       "37. Gharaie, S. et al. Single cell and spatial transcriptomics analysis of kidney double negative "
       "T lymphocytes in normal and ischemic mouse kidneys. Sci. Rep. 13, 20888 (2023).\n")
PATHS = [Path(NPJ) / "2026.12.22_manuscript/MANUSCRIPT_NPJDM.md",
         Path(NPJ) / "npj_docs/MANUSCRIPT_DRAFT_NPJDM.md"]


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


def validate(text, path):
    body, refs = text.split("## References", 1)
    first = []
    for n in citation_numbers(body):
        if n not in first:
            first.append(n)
    assert first == list(range(1, 42)), (path, first)
    numbers = [int(n) for n in re.findall(r"(?m)^(\d+)\.", refs)]
    assert numbers == list(range(1, 42)), (path, numbers)
    assert "[[" not in text and "NEW_GSE" not in text
    print(f"Verified 41 references in first-appearance order: {path}")


def main():
    for path in PATHS:
        text = path.read_text(encoding="utf-8")
        if "Spatial transcriptomics reveals renal ER stress in alcohol-associated" not in text:
            body, refs = text.split("## References", 1)
            body = re.sub(r"\[[0-9,;\s–-]+\]", lambda m: re.sub(
                r"\d+", lambda n: str(int(n.group()) + 2) if int(n.group()) >= 36 else n.group(),
                m.group()), body)
            refs = re.sub(r"(?m)^(\d+)\.", lambda m: f"{int(m.group(1)) + 2}."
                          if int(m.group(1)) >= 36 else m.group(), refs)
            marker = "38. Roberts, D. R. et al."
            assert marker in refs
            refs = refs.replace(marker, NEW + marker, 1)
            text = body + "## References" + refs
        text = text.replace("[NEW_GSE323994, NEW_GSE233512]", "[36, 37]")
        text = text.replace("[NEW_GSE323994]", "[36]").replace("[NEW_GSE233512]", "[37]")
        path.write_text(text, encoding="utf-8")
        validate(text, path)


if __name__ == "__main__":
    main()
