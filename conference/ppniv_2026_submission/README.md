# PPNIV 2026 Anonymous Submission Package

This directory contains the anonymous source and PDF prepared for the 16th Workshop on Planning, Perception and Navigation for Intelligent Vehicles (PPNIV 2026), held with IEEE/RSJ IROS 2026.

## Package Contents

- `ppniv_2026.tex`: anonymous manuscript using the official IEEEtran conference class.
- `IEEEtran.cls`: IEEEtran class obtained from the CTAN IEEEtran distribution.
- `assets/fig_kiss_daogf_degradation-1.png`: the manuscript's local figure asset.
- `ppniv_2026.pdf`: the PDF to upload to PPNIV OpenReview.
- `openreview_upload.md`: manual upload checklist and current policy boundary.
- `organizer_inquiry.md`: email template for the current OpenReview portal issue.

## Public PPNIV Requirements

The [PPNIV CFP](https://ppniv.github.io/) requires an IROS double-column PDF, at most 8 pages including references and appendices, and at most 6 MB. The [IEEE RAS/PaperCept guidance](https://ras.papercept.net/conferences/support/support.php) additionally requires US Letter paper, embedded fonts, no Type 3 or oriental fonts, no password protection, and PDF compliance checking.

The CFP's linked OpenReview venue currently reports `Group Not Found` (checked 16 July 2026). The PDF remains ready for upload, but wait for the organizers to publish a working PPNIV 2026 venue; do not use the PPNIV 2025 venue.

## Build

Run from this directory with PDFLaTeX, which preserves the Type 1 font path expected by IEEEtran:

```bash
pdflatex -interaction=nonstopmode ppniv_2026.tex
pdflatex -interaction=nonstopmode ppniv_2026.tex
```

The output is `ppniv_2026.pdf`. The class file is local to this directory, so the package does not depend on a system-wide IEEEtran installation.

The source uses IEEEtran's documented reference-column break to improve the final-page layout. Recheck the last page if references are added, removed, or substantially edited.

## Local Preflight

```bash
pdfinfo ppniv_2026.pdf
pdffonts ppniv_2026.pdf
pdftotext ppniv_2026.pdf - | rg -n "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}|ORCID|Acknowledg"
```

Confirm US Letter page size, no more than 8 pages, a file smaller than 6 MB, no encryption, embedded non-Type-3 fonts, and no author-identifying text. Manually scan the extracted text for names and institutions before upload. The PaperCept online PDF test can be used as an additional check, but the actual OpenReview upload must be performed manually by an authorized corresponding author.
