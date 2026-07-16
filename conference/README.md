# IEEE Conference / Workshop Submission Package

This directory contains a PPNIV 2026-targeted IEEE/IROS workshop draft for the DA-OGF project.

## Recommended Positioning

The selected venue is the 16th Workshop on Planning, Perception and Navigation for Intelligent Vehicles (PPNIV 2026), held with IEEE/RSJ IROS 2026. The call requests an IROS double-column PDF of at most eight pages, including references and appendices, by 1 September 2026. See [PPNIV 2026 submission notes](ppniv_2026_submission_notes.md) for the official links and operational checks.

The current paper should be positioned as:

> a risk-aware fusion and failure-protection layer on top of KISS-ICP, not a replacement for full LIO/SLAM.

PPNIV is a workshop submission rather than a substitute for a full archival conference paper. Do not claim IEEE Xplore, EI/Compendex, or remote author presentation status until the organizers confirm those policies in writing.

## Files

| File | Purpose |
|---|---|
| `ieee_workshop_paper.tex` | English IEEE-style workshop/conference paper draft |
| `ieee_workshop_paper.pdf` | Generated PDF after local compilation |
| `submission_gap_checklist.md` | Remaining items before full IEEE conference submission |
| `ppniv_2026_submission_notes.md` | PPNIV CFP facts, portal, and required organizer confirmations |

## Build

From this directory:

```bash
xelatex -interaction=nonstopmode ieee_workshop_paper.tex
xelatex -interaction=nonstopmode ieee_workshop_paper.tex
```

The LaTeX file uses `IEEEtran.cls` when it is installed. If the local TeX environment does not include IEEEtran, it falls back to a two-column `article` layout so the draft can still be compiled and reviewed. For final IEEE submission, compile with the official IEEE conference template or Overleaf.

## Anonymous Mode

The draft is anonymous by default. Keep it that way until PPNIV confirms the review policy:

```tex
\anonymoustrue
```

For single-blind review or camera-ready submission, switch to:

```tex
\anonymousfalse
```

and verify the author block, affiliation, email, ORCID, acknowledgments, and funding statement.

## Current Evidence Scope

The draft uses:

- KITTI 00/01/02/04/05/06/07 short protocol as the main evidence;
- selected controlled navigation-degradation results;
- route diagnostics for dropout and gyro-bias behavior;
- Hilti Run2 300-frame prefix as an OOD pressure test;
- explicit limitations for strong dropout, long sequences, and missing full LIO baselines.

It deliberately does not report FAST-LIO2, LIO-SAM, or robust factor-graph values until they are run under the same sequence-prefix, frame, and alignment protocol.

## PPNIV Policy Checks

The PPNIV CFP identifies a workshop presentation and a possible *Journal of Intelligent & Robotic Systems* special-issue invitation for selected papers. It does not state IEEE Xplore/EI indexing, review anonymity, remote author presentation, registration, or supplementary-material policy. These are explicit `[NEEDS_CHECK]` items in the venue notes and final checklist.
