# What to upload where — GitHub vs Zenodo

Companion to the npj Digital Medicine submission. Two different jobs:

| | **GitHub** (this folder) | **Zenodo** (DOI, archival) |
|---|---|---|
| purpose | living code + small shareable tables | citable, versioned record of exactly what the paper used |
| contents | `npj_scripts/` (the 97-script pipeline), the 760-gene programme, the 30 Supplementary Data files, figure map | the derived-table dump (154 CSV, ~67 MB) + a snapshot of this repository + the figures |
| size | 1.6 MB | ~20 MB (zipped) |
| who cites it | Code availability (URL) | Data availability + Code availability (DOI) |

---

## 1 · GitHub — repository `histology-programme-readout`

Push the contents of this `github/` folder as the root of a new repository
(`github.com/LingzhangMeng/histology-programme-readout`):

```bash
cd /run/media/meng/Bioinformatics/Lupus/Paper_1/npj_digital_medicine_manuscript/github
git init && git add -A && git commit -m "v1.0.0 — analysis code and derived tables (npj DM submission)"
git branch -M main
git remote add origin https://github.com/LingzhangMeng/histology-programme-readout.git
git push -u origin main
git tag -a v1.0.0 -m "v1.0.0" && git push origin v1.0.0
```

**In GitHub:** `README.md`, `LICENSE` (MIT), `CITATION.cff`, `requirements.txt`, `.gitignore`,
`npj_scripts/`, `Tables/`, `supplementary_data/`, `docs/`, this file.

**NOT in GitHub** (deliberately): the 45 GB frozen-embedding / tile arrays (`npj_obj/`), the
67 MB derived-table dump (Zenodo), the manuscript documents (`npj_docs/`).

**Before pushing**, check the one remaining personal item: the license holder (currently
"Lingzhang Meng"). The repository name is confirmed: `histology-programme-readout`.

Suggested GitHub *About* text: "Pipeline and derived tables for reading a conserved
760-gene kidney-injury programme from H&E histology with a frozen foundation model
and a fixed domain-adaptation recipe." Topics: `computational-pathology`,
`histology`, `foundation-model`, `domain-adaptation`, `spatial-transcriptomics`,
`kidney`, `ucell`, `phikon`.

## 2 · Zenodo — two deposits

### 2a · Code release (automatic DOI from GitHub)

Zenodo ↔ GitHub integration: log in to Zenodo with GitHub → *Settings → GitHub* → toggle the
repository ON → then, on GitHub, create a **Release** from the `v1.0.0` tag. Zenodo archives the
tarball and issues a DOI (e.g. `10.5281/zenodo.XXXXXXX`). Use the **concept DOI** in the paper so
it always resolves to the latest version.

### 2b · Derived tables + figures (manual upload, ~20 MB)

Build the bundle (already prepared in `../zenodo/`, see below), then *New upload* on Zenodo:

- **file** `npjdm_derived_tables_v1.0.0.zip` — all 154 files of `npj_tables/` (per-spot
  programme scores, tile indices and geometry, every summary/sweep, the master results table
  and the 84c number-check table)
- **file** `npjdm_figures_v1.0.0.zip` — the 6 main figures + 4 combined SI figures (vector PDF
  and 300-dpi JPEG)

**Title**: *Derived tables and figures — A histology foundation model reads a conserved kidney
injury programme across cohorts only after domain adaptation*

**Description** (paste, then fill the DOI):

> Derived tables and figures for the npj Digital Medicine manuscript "A histology foundation
> model reads a conserved kidney injury programme across cohorts only after domain adaptation".
>
> All 154 derived CSV tables (per-spot programme scores, tile indices and geometry, per-slide
> and donor-level results, the master results table, the 84c number-check table) and the six
> main / four supplementary figures (vector PDF + 300-dpi JPEG).
>
> Raw data are public on NCBI GEO: GSE183456 (KPMP), GSE250138, GSE304669, GSE307817,
> GSE317226, GSE206306, GSE300895 (human); GSE322686, GSE273978, GSE308511, GSE200115 (mouse).
> Analysis code: https://github.com/LingzhangMeng/histology-programme-readout
> (archived: DOI …). Frozen-embedding arrays (~45 GB) are not deposited; they are regenerated
> deterministically from the public tile data by the archived scripts (seed 0).
>
> License: CC-BY 4.0. Contact: lzmeng@gxams.org.cn

**Keywords**: computational pathology, histology foundation model, domain adaptation, kidney,
spatial transcriptomics, H&E, benchmark.
**License**: CC-BY 4.0 (data) — the code deposit keeps MIT.
**Related identifiers**: the GitHub repository (supplement).

## 3 · Statements for the manuscript (paste after the DOIs exist)

**Data availability**

> All datasets analysed here are publicly available from NCBI GEO: GSE183456 (KPMP), GSE250138,
> GSE304669, GSE307817, GSE317226, GSE206306 and GSE300895 (human), and GSE322686, GSE273978,
> GSE308511 and GSE200115 (mouse). Derived tables — spot scores, tile indices and geometry,
> per-slide and donor-level results, the master results table and the number-check table — are
> provided as **Supplementary Data 1–30** (CSV) and archived on Zenodo
> (https://doi.org/10.5281/zenodo.XXXXXXX). Frozen-embedding arrays (~45 GB) are not deposited;
> they are regenerated deterministically from the public tile data by the archived scripts
> (seed 0).

**Code availability**

> The analysis code (97 scripts in numbered pipeline order, including the number-check script
> that ties every quoted number to its source table, `84c_draft_number_check.py`, and the six
> figure scripts `82a`–`82f`) is at
> https://github.com/LingzhangMeng/histology-programme-readout and archived on Zenodo
> (https://doi.org/10.5281/zenodo.YYYYYYY). The scoring toolkit is published at
> https://github.com/LingzhangMeng/pyomnikit and https://github.com/LingzhangMeng/omnikit.

## 4 · Checklist before the DOI is inserted

- [ ] `github/` pushed; `v1.0.0` tag created; Zenodo–GitHub integration ON
- [ ] derived-table zip + figure zip uploaded to Zenodo; CC-BY 4.0 selected
- [ ] concept DOI recorded here and in the manuscript (both statements)
- [ ] `CITATION.cff` updated with the final DOI and author list
- [ ] the two URLs in the manuscript match the repository that was actually created
