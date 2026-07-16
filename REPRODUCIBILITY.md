# Reproducibility Guide

This repository supports the manuscript **Risk-Aware LiDAR-OXTS/IMU Fusion for Robust Urban Localization under Degradation**.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional document export dependencies:

```bash
pip install -e ".[docs]"
```

## Data

Download KITTI odometry sequences 00, 01, 02, 04, 05, 06, and 07 from the official KITTI source. The local workspace now expects them under `dataset/` by default. If the data lives elsewhere, set:

```bash
export MSLOC_DATA_ROOT=/path/to/kitti_odometry
```

The manuscript tables must not be updated to seven-record results until the KISS-ICP caches, DA-OGF caches, degradation outputs, risk summaries, and scene profiles have been regenerated. Hilti Run2 is optional and is used only as an external OOD pressure test. Raw KITTI and Hilti files are not redistributed.

## Core Commands

```bash
python scripts/run_kiss_icp_baseline.py
python scripts/build_kiss_daogf_cache.py
python scripts/run_kiss_daogf_evaluation.py
PROTOCOL=full KISS_DAOGF_DEGRADATIONS=0 python scripts/run_kiss_daogf_evaluation.py
python scripts/run_kiss_daogf_statistical_stability.py
python scripts/run_kiss_lidar_degradation_evaluation.py
python scripts/summarize_risk_protection.py --protocol short
python scripts/build_external_baseline_table.py --protocol short
python scripts/run_hilti_external_evaluation.py
python scripts/summarize_scene_profiles.py
.venv/bin/pytest -q
```

## Important Outputs

| Purpose | Output |
|---|---|
| Main KISS-DAOGF results | `outputs/kiss_daogf_results_short.json` |
| Full-protocol boundary | `outputs/kiss_daogf_results_full.json` |
| Risk-protection summary | `outputs/risk_protection_summary_short.json` |
| Risk-protection tables | `outputs/tables/short/table_risk_protection_summary.tex`, `outputs/tables/short/table_risk_route_summary.tex` |
| Strong-baseline protocol | `outputs/tables/short/table_external_strong_baselines.tex` |
| Hilti pressure test | `outputs/hilti_external_results_short.json` |

## External Strong Baselines

FAST-LIO2, LIO-SAM, and robust factor-graph results must be generated independently under the same sequence prefix, alignment, and metric protocol. Use `configs/external_baselines_template.json` as the schema and write completed results to:

```text
outputs/external_baselines/strong_baselines_short.json
```

Then regenerate:

```bash
python scripts/build_external_baseline_table.py --protocol short --input outputs/external_baselines/strong_baselines_short.json
```

Do not fill these rows until external methods have actually been run.

## KISS-ICP Quality Metrics

`scripts/run_kiss_icp_baseline.py` exports KISS-derived post-registration quality channels such as `registration_rmse`, `fitness`, `inlier_ratio`, `correspondences`, `condition_number`, and `covariance_trace`. `src/msloc/imu_lidar/kiss_frontend.py` stores them as `kiss_quality_*` arrays and `src/msloc/imu_lidar/robust_training.py` passes them into the DA-OGF router. Poor quality blocks low-risk `kiss_passthrough` and routes the frame through the LiDAR-geometry guard. If the cache only contains poses, DA-OGF falls back to the LiDAR-navigation disagreement proxy described in the manuscript. Native KISS-ICP internal covariance or local-map degeneracy logs can replace these derived fields when available.
