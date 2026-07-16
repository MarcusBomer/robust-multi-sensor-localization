# IEEE Submission Readiness Notes

## Current Status

The project is now organized for an IEEE-style revision path, and the seven-record KITTI short protocol has been regenerated for the KISS-ICP, minimal-intervention KISS-DAOGF, navigation-degradation, route-quality, dropout-episode guard, scene-profile, and risk-summary outputs. The paper should still not be submitted to a selective IEEE venue until the pending external strong-baseline rows are filled with real results and the heavy supplemental LiDAR-degradation / seed-stability sweeps are either rerun for 01/02/04 or explicitly kept as four-record supplements.

## Added For IEEE Revision

| Requirement | Current artifact |
|---|---|
| Strong-baseline protocol | `configs/external_baselines_template.json`, `scripts/build_external_baseline_table.py`, `outputs/tables/short/table_external_strong_baselines.tex` |
| Strong-baseline trajectory import | `configs/external_baseline_import_manifest.example.json`, `scripts/import_external_baseline_results.py` |
| Risk-protection metrics beyond mean ATE | `scripts/summarize_risk_protection.py`, `outputs/risk_protection_summary_short.json`, `outputs/tables/short/table_dropout_episode_guard.tex` |
| Minimal-intervention routing | `src/msloc/imu_lidar/degradation_routing.py`, `outputs/kiss_daogf_results_short.json` fields `minimal_intervention_rate` and `route_counts.kiss_passthrough` |
| KISS-ICP native quality metric interface | `src/msloc/imu_lidar/kiss_frontend.py::extract_kiss_quality` |
| Code/data reproducibility guide | `REPRODUCIBILITY.md`, `journal/reproducibility_supplement.md` |
| IEEE cover-letter draft | `journal/ieee_cover_letter.md` |

## Data And Code Availability Statement

The code protocol now recognizes public KITTI odometry sequences 00, 01, 02, 04, 05, 06, and 07. The manuscript's short-protocol main, navigation-degradation, route-quality, dropout-episode guard, scene-profile, and risk-summary tables now correspond to the expanded seven-record run with `minimal_intervention=True` in the KISS-DAOGF mainline; full protocol and the current LiDAR-degradation / seed-stability supplements remain 00/05/06/07 four-record boundary experiments unless rerun. External strong baselines can now be imported from independently run FAST-LIO2/LIO-SAM trajectory exports through `scripts/import_external_baseline_results.py`, but the actual strong-baseline values remain pending until those methods are run under the same sequence prefix and pose-export protocol. Optional OOD pressure testing uses the Hilti SLAM Challenge Run2 sequence. Raw datasets are not redistributed because they must be obtained from their official sources. The authors will provide source code, scripts, compact output JSON files, generated tables, and an anonymous reproduction guide during review. The code repository excludes raw datasets, generated caches, virtual environments, and local rosbag files.

## Strong-Baseline Rows Still Required Before IEEE Submission

The following rows must be filled only after independent execution under the same sequence prefix, alignment, and metric protocol:

- FAST-LIO2
- LIO-SAM
- Robust factor graph or adaptive-KF/fault-tolerant state-estimation baseline

The current table intentionally marks these as `pending` rather than inventing values.

## Suggested IEEE Positioning

Target the paper as a risk-aware fusion and failure-protection study on top of a strong LiDAR frontend, not as a new full LIO/SLAM system. The core contribution should be framed as:

1. Known-degradation versus unknown-OOD routing.
2. Split translation/rotation trust allocation with gyro-bias protection.
3. Minimal-intervention KISS passthrough on low-risk frames.
4. Worst-case and failure-rate reduction under controlled degradation.
5. Episode-level GPS/OXTS dropout guard diagnostics that separate correct routing from remaining long-state-estimation limits.
6. A reproducible protocol that exposes both benefits and boundaries.

## Submission Package Checklist

- [ ] Convert the full manuscript into the target IEEE journal LaTeX or Word template.
- [ ] Replace domestic-journal metadata such as Chinese classification number and Chinese author biography with IEEE-required metadata.
- [ ] Add ORCID and final corresponding-author information.
- [ ] Run FAST-LIO2/LIO-SAM externally, export KITTI or TUM trajectories, and import them with `scripts/import_external_baseline_results.py`.
- [ ] Decide whether to rerun LiDAR-degradation and seed-stability supplements for 01/02/04 or keep them explicitly labeled as four-record supplements.
- [ ] Confirm whether the target venue is single blind or double blind.
- [ ] Run `.venv/bin/pytest -q`.
- [ ] Run `python journal/build_manuscript_artifacts.py`.
- [ ] Package anonymous repository with `scripts/package_anonymous_repo.py`.
