# IEEE Conference / Workshop Gap Checklist

## PPNIV 2026 Venue Contract

- [ ] Confirm with PPNIV organizers whether accepted workshop papers are archival proceedings and whether they are submitted to IEEE Xplore, EI/Compendex, or any other index.
- [ ] Confirm the review model and anonymity policy; keep `\anonymoustrue` until this is answered.
- [ ] Confirm whether remote author presentation is permitted; the CFP's virtual-contribution note is not sufficient evidence.
- [ ] Confirm registration, in-person attendance, and no-show policy for accepted papers.
- [ ] Confirm whether anonymous supplementary video, code, and data links are allowed.
- [ ] Submit the final IROS double-column PDF through the PPNIV OpenReview portal by 1 September 2026; the submission must be at most 8 pages including references and appendices, and at most 6 MB.

## Workshop-Ready Before Submission

- [x] Select PPNIV 2026 as the target workshop and record its current CFP requirements in `ppniv_2026_submission_notes.md`.
- [ ] Decide whether the submission should stay anonymous after PPNIV confirms its review policy. If double blind, keep `\anonymoustrue` and remove identifying repository links.
- [ ] Check whether the title should be narrowed to robust intelligent-vehicle localization after reading the final PPNIV scope and organizer guidance.
- [ ] Check every numerical claim against the latest generated outputs:
  - `outputs/tables/short/table_kiss_daogf_main.tex`
  - `outputs/tables/short/table_kiss_daogf_metric_summary.tex`
  - `outputs/tables/short/table_kiss_daogf_degradation.tex`
  - `outputs/risk_protection_summary_short.json`
  - `outputs/tables/short/table_hilti_external.tex`
- [ ] Prepare an anonymous code package with `scripts/package_anonymous_repo.py`.
- [ ] Add a short video or GIF if the workshop allows supplementary media.
- [ ] Run `pytest -q`.
- [ ] Compile `conference/ieee_workshop_paper.tex` twice and inspect the PDF.

## Needed Before Strong IEEE Full Conference Submission

- [ ] Run FAST-LIO2 under the same KITTI sequence-prefix protocol and export trajectories.
- [ ] Run LIO-SAM under the same protocol and export trajectories.
- [ ] Add at least one robust factor-graph, adaptive-KF, or fault-tolerant state-estimation baseline.
- [ ] Import external baselines with `scripts/import_external_baseline_results.py` instead of hand-editing numbers.
- [ ] Regenerate `outputs/tables/short/table_external_strong_baselines.tex` only after real trajectories are available.
- [ ] Extend Hilti beyond a 300-frame prefix, or clearly keep it as a pressure test rather than a benchmark.
- [ ] Rerun LiDAR-degradation and seed-stability supplements for KITTI 01/02/04 if they are used as main-paper evidence.
- [ ] Add ablations for:
  - split translation/rotation weighting;
  - gyro-bias guard;
  - KISS-derived quality gating;
  - known-dropout episode guard;
  - low-intervention KISS preservation.
- [ ] Add statistical confidence intervals or paired tests for the main seven-record protocol.
- [ ] Recheck page count against the target venue after adding baselines.

## Claims To Avoid

- Do not claim that DA-OGF replaces LIO-SAM, FAST-LIO2, or full SLAM.
- Do not claim full cross-dataset generalization from the current Hilti 300-frame pressure test.
- Do not use the `FAST-LIO2 reported 0.00` placeholder table value as a result.
- Do not hide the strong GPS/OXTS dropout tail failure or the full-protocol boundary.
