# DA-OGF: Degradation-Aware OOD-Guarded Fusion

This anonymous repository contains the code and experiment outputs for the manuscript:

**Risk-Aware LiDAR-OXTS/IMU Fusion for Robust Urban Localization under Degradation**

The project studies a lightweight LiDAR-OXTS/IMU localization setting for urban road degradation on top of a KISS-ICP point-cloud frontend. The key method, KISS-DAOGF, separates known navigation-prior degradation, LiDAR geometric degradation, persistent gyro-bias risk, dynamic IMU risk, and unknown out-of-distribution frames. Low-risk in-distribution frames can preserve KISS-ICP directly through `kiss_passthrough` only when native KISS quality, if available, or the fallback disagreement proxy remains reliable; known GPS/OXTS dropout is handled by a degradation-augmented MLP, LiDAR degradation reduces geometry-branch trust, persistent rotational innovation activates a lightweight gyro-bias state and split translation/rotation fusion weights, and unknown OOD frames are detected by Mahalanobis feature distance and routed to KISS geometry or an interpretable fallback.

## Main Claims

| Claim | Evidence |
|---|---|
| KISS-DAOGF improves mean ATE over KISS-ICP LiDAR and OXTS/IMU | `outputs/kiss_daogf_results_short.json` and `outputs/tables/short/table_kiss_daogf_main.tex` |
| Velocity noise remains stable under KISS-DAOGF; strong GPS/OXTS dropout exposes the main tail-risk boundary | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| Medium/strong gyro bias is guarded by rotational innovation, lightweight bias state, and split fusion weights; mild bias remains a calibration boundary | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| Worst-case, failure-rate, minimal-intervention, and dropout-episode risk protection are reported beyond mean ATE | `outputs/risk_protection_summary_short.json`, `outputs/kiss_daogf_results_short.json`, `outputs/tables/short/table_risk_protection_summary.tex`, `outputs/tables/short/table_dropout_episode_guard.tex` |
| Detection quality is reported with precision/recall/F1 and a confusion matrix | `outputs/tables/short/table_kiss_daogf_detection_f1.tex`, `outputs/tables/short/table_kiss_daogf_detection_confusion.tex` |
| Hilti non-road validation reveals the need for geometry-aware fallback | `outputs/hilti_external_results_short.json` |
| FAST-LIO2/LIO-SAM comparison rows can be imported after independent runs | `configs/external_baseline_import_manifest.example.json`, `scripts/import_external_baseline_results.py`, `outputs/tables/short/table_external_strong_baselines.tex` |
| KITTI records are described by road-scene role and OXTS quality fields | `outputs/scene_profiles_short.json` |
| KISS-ICP is the journal mainline LiDAR branch under the same DA-OGF interface | `scripts/build_kiss_daogf_cache.py`, `scripts/run_kiss_daogf_evaluation.py` |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Data

Download KITTI odometry records 00, 01, 02, 04, 05, 06, and 07. The local
default layout is `dataset/`; set `MSLOC_DATA_ROOT` only when the data is stored
elsewhere:

```bash
export MSLOC_DATA_ROOT=/path/to/kitti_odometry
```

Optional external validation uses Hilti 2021 `uzh_tracking_area_run2.bag`. Raw datasets are not redistributed in this repository. The short-protocol main, navigation-degradation, route-quality, dropout-episode guard, scene-profile, and risk-summary tables correspond to the seven-record KITTI run with minimal-intervention KISS-DAOGF enabled; current LiDAR-degradation and seed-stability supplements remain four-record reruns unless regenerated.

## Reproduction

```bash
python scripts/run_unified_evaluation.py
python scripts/run_ood_fallback_evaluation.py
python scripts/run_degradation_experiments.py
python scripts/run_robust_training_evaluation.py
python scripts/run_kiss_icp_baseline.py
python scripts/build_kiss_daogf_cache.py
python scripts/run_kiss_daogf_evaluation.py
python scripts/summarize_risk_protection.py --protocol short
python scripts/build_external_baseline_table.py --protocol short
python scripts/run_hilti_external_evaluation.py
python scripts/benchmark_runtime.py
python scripts/summarize_scene_profiles.py
.venv/bin/pytest -q
```

Detailed mapping between scripts, outputs, tables and figures is provided in `REPRODUCIBILITY.md`.

To add real FAST-LIO2 or LIO-SAM results, first export each trajectory as KITTI 12-column poses or TUM poses, replace the paths in `configs/external_baseline_import_manifest.example.json`, then run:

```bash
python scripts/import_external_baseline_results.py --manifest configs/external_baseline_import_manifest.example.json
```

## Scope

This repository is a research evaluation platform for lightweight fusion safety. It is not intended to replace full scan-to-map LiDAR-inertial odometry systems such as LIO-SAM or FAST-LIO2.
