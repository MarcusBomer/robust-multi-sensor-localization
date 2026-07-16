# Journal Submission Materials

This directory contains the journal-oriented version of the DA-OGF work.
After the latest restructuring, `daogf_npts_manuscript.md` is the source of
truth for the KISS-ICP/DA-OGF risk-routing version. Run
`python journal/build_manuscript_artifacts.py` to regenerate reviewable
artifacts. When Pandoc and XeLaTeX are available, the script builds the PDF
through the journal Markdown source and TeX helpers; otherwise it falls back to
a plain review PDF for machines without a TeX environment.

## Main Deliverables

| File | Purpose |
|---|---|
| `daogf_npts_manuscript.docx` | Editable journal manuscript |
| `daogf_npts_manuscript.odt` | OpenDocument version |
| `daogf_npts_manuscript.pdf` | PDF for quick visual review |
| `cover_letter.docx` | Cover letter draft |
| `reproducibility_supplement.docx` | Reproducibility supplement |
| `anonymous_repository_readme.md` | Template for an anonymous code repository |
| `reference_format_check.md` | Reference formatting check record |
| `submission_checklist.md` | Submission checklist |
| `artifact_build_report.json` | Latest fallback artifact build report |

## Source Files

- `daogf_npts_manuscript.md`: manuscript source.
- `style_npts_docx.py`: DOCX styling helper.
- `npts_pdf_filter.lua` and `pandoc_npts_pdf_header.tex`: preferred Pandoc/XeLaTeX PDF rendering helpers.
- `build_manuscript_artifacts.py`: DOCX/PDF artifact builder with Pandoc/XeLaTeX
  PDF output when available and a fallback PDF path when TeX tools are absent.
- `assets/`: figures used by the manuscript.

The original thesis PDF is kept separately at `../thesis/main.pdf`.
