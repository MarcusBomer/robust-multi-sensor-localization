# msloc — Risk-Aware DA-OGF Robust Urban Localization

[English](README.md) | [中文](README_CN.md)

Research-oriented independent project with a technical report and reproducible experiment code:
**Risk-Aware LiDAR-OXTS/IMU Fusion Localization for Degraded Urban-Road Scenarios**

> For a structured review, start with [PROJECT_REVIEW_GUIDE.md](PROJECT_REVIEW_GUIDE.md), which organizes the reading path through the technical report, code, experiment results, and reproduction entry points.
>
> This public repository contains source code, tests, configurations, technical-report materials, and compact experiment artifacts. Raw KITTI data, Hilti bags, model caches, and local environments are not redistributed. See [DATA_LAYOUT.md](DATA_LAYOUT.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the data layout and download requirements.

This repository documents an independent research project. Its results are reproducible experimental findings, not a peer-reviewed publication or a production-ready SLAM system.

This project studies a practical deployment problem: the OXTS/GNSS-IMU navigation prior, the KISS-ICP LiDAR geometric frontend, and learned fusion models can each fail under particular urban-road conditions. Its core method is **KISS-DAOGF** (KISS-ICP + Degradation-Aware OOD-Guarded Fusion). Learned fusion is used for nominal in-distribution frames; observable GPS/OXTS velocity outages are handled by a degradation-trained MLP; LiDAR geometric degradation reduces reliance on the geometric branch; persistent gyroscope bias is handled by a rolling-rotation-innovation trigger, a gyro-bias guard, and a lightweight gyro-bias state; rotation and translation fusion weights are separated; and unknown out-of-distribution frames trigger an interpretable Mahalanobis-OOD fallback to the geometric branch when KISS-ICP quality is reliable.

The most appropriate research framing is **a lightweight risk-protection layer on top of a strong KISS-ICP frontend**. Short-protocol averages improve, but the gains primarily come from a scene-shift stress record and controlled degradations. On clean short segments where KISS-ICP is already strong, DA-OGF is not consistently better than the standalone geometric frontend. The project therefore should not be presented as a complete LIO/SLAM system or a universal SOTA replacement.

## Project Highlights

- **Clear main method:** DA-OGF separates known navigation degradation from unknown OOD conditions, avoiding the error of a naive Robust+OOD policy that sends velocity outages back to analytical rules. Its risk router explains when to use the MLP and when to fall back to analytical, EKF, or geometric branches.
- **Clear scene narrative:** KITTI records are interpreted as a long urban loop, urban turns/intersections, a scene-shift stress record, and a low-speed urban short route rather than as a list of sequence identifiers.
- **More complete degradation theme:** Supports OXTS velocity noise, gyroscope bias, and velocity outages, together with synthetic LiDAR random point loss, radial noise, planarization, and corridor-like lateral compression.
- **Complete experiment chain:** The main line standardizes KISS-ICP as the point-cloud frontend and compares KISS-ICP LiDAR, Analytical, SE(3)-EKF, Clean/Robust MLP, OOD-Guarded MLP, and KISS-DAOGF.
- **Explicit boundary analysis:** Reports useful cases while also documenting full-protocol long-horizon consistency, short segments where KISS-ICP wins, limits of the lightweight gyro-bias state, inadequate fallback behavior on non-road Hilti scenes, and the fact that current KISS-derived quality fields do not replace KISS-ICP internal covariance or degradation logs.
- **Clear reproduction entry points:** Main experiment scripts, output JSON files, LaTeX tables, and technical-report PDFs are retained.

## Core Findings

| Question | Finding | Evidence |
|------|------|------|
| Is KISS-DAOGF effective? | Its four-sequence short-protocol mean ATE is 0.49m, below KISS-ICP LiDAR's 0.64m; the gain is primarily from the scene-shift stress record. | `outputs/kiss_daogf_results_short.json` |
| How is scene-shift stress handled? | On the scene-shift stress record, KISS-DAOGF reduces KISS-ICP LiDAR ATE from 1.72m to 0.45m. | `outputs/tables/short/table_kiss_daogf_main.tex` |
| When is learned fusion used? | Clean/Robust MLP is useful in some conditions, but OOD, gyroscope bias, and fixed fallbacks can fail; a risk router must select the branch. | `outputs/kiss_daogf_results_short.json` |
| Is it stable under degradation? | KISS-DAOGF remains stable under velocity noise, GPS/OXTS dropout, and moderate-to-strong gyroscope bias. | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| Does risk protection help? | Across the degradation grid, KISS-DAOGF has worst-case ATE 1.72m and 0.0% failure rate; Robust MLP has worst-case ATE 17.44m and 18.8% failure rate. | `outputs/risk_protection_summary_short.json` |
| How is routing quality quantified? | Routing-label F1 and confusion matrices diagnose branch selection; dropout F1 is 100.0% and gyroscope-bias F1 is 64.5%, which is not a general degradation-detector evaluation. | `outputs/tables/short/table_kiss_daogf_detection_f1.tex` |
| Where is the failure boundary? | The full-protocol mean is 2.82m, still slightly above KISS-ICP's 2.76m; long-horizon consistency still needs state modeling. | `outputs/kiss_daogf_results_full.json` |
| What happens out of distribution? | The Hilti non-road scene is classified as OOD 100% of the time; when geometry quality is good, the method should fall back to the LiDAR geometric branch. | `outputs/hilti_external_results_short.json` |
| How are road records described? | OXTS quality fields are nominal in the 500-frame prefixes; road roles organize evaluation and are not measured degradation labels. | `outputs/scene_profiles_short.json` |
| Can KISS-ICP be the main line? | Yes. The main evaluation is standardized on KISS-ICP + DA-OGF. | `scripts/run_kiss_daogf_evaluation.py` |
| How should FAST-LIO2/LIO-SAM be added? | Provide a same-protocol integration table first; do not fabricate results. Populate `outputs/external_baselines/strong_baselines_short.json` after running external methods. | `configs/external_baselines_template.json`, `scripts/build_external_baseline_table.py` |

## Key Results (Legacy Four-Sequence, 500-Frame Unified Evaluation with Fixed LORO)

| Method | Long urban loop | Urban turns / intersections | Scene-shift stress | Low-speed urban short route |
|------|:-----------:|:-----------:|:-----------:|:-----------:|
| OXTS/IMU Only (integrated navigation) | 1.01 | 0.79 | 1.44 | 0.86 |
| KISS-ICP LiDAR | 0.45 | 0.22 | 1.72 | 0.16 |
| KISS-DAOGF/Analytical | 0.56 | 0.42 | 1.26 | 0.44 |
| KISS-DAOGF/EKF | 1.00 | 0.76 | 1.46 | 0.85 |
| KISS-DAOGF/Clean MLP | 0.48 | 0.36 | 1.12 | 0.51 |
| KISS-DAOGF/Robust MLP | 0.46 | 0.36 | 1.38 | 0.30 |
| KISS-DAOGF/OOD-Guarded MLP | 0.45 | 0.36 | 2.17 | 0.33 |
| KISS-DAOGF | 0.64 | 0.64 | 0.45 | 0.24 |

The correct interpretation is not that DA-OGF wins on every segment. On short 00/05/07 segments where KISS-ICP is already strong, the standalone geometric frontend remains lower. DA-OGF's primary value is repairing the sequence-06 scene-shift stress case and preventing a learned branch or fixed fallback from collapsing under controlled degradation. The next method iteration should favor risk-triggered minimal intervention: retain the strong geometric output when no clear risk is present, and enter fusion or fallback only when risk is detected.

## Method Overview

```text
OXTS (GPS/IMU) -> navigation prior --------------------.
                                                       |
Velodyne point cloud -> KISS-ICP -> LiDAR increments --+-> DA-OGF fusion head -> KITTI pose

fusion head:
  Analytical / SE(3)-EKF / MLP / Robust MLP / DA-OGF

DA-OGF:
  known velocity dropout -> Robust MLP
  LiDAR geometry degraded -> navigation/EKF guard
  persistent gyro bias    -> gyro-bias state + split rotation/translation guard
  dynamic IMU risk        -> KISS geometry guard when LiDAR is reliable
  unknown OOD frame       -> geometry fallback when reliable, otherwise Analytical/EKF fallback
  normal frame            -> learned fusion
```


The point-cloud frontend is KISS-ICP, which estimates consecutive LiDAR increments for the journal main line.

Fusion strategies are Analytical fusion, SE(3) EKF, MLP, degradation-trained MLP, and DA-OGF.

## Reproducible Experiments

Python 3.10+:

```bash
pip install -e ".[dev]"
```

Data requirements:

- KITTI odometry: the local protocol includes 00, 01, 02, 04, 05, 06, and 07; raw data is not included in this repository. Existing technical-report main tables still report the legacy four-sequence 00/05/06/07 results; new sequences must be rerun before being added to the technical report.
- Optional external validation: Hilti 2021 `uzh_tracking_area_run2.bag`
- The default data root is the repository's `dataset/`; alternatively, set `MSLOC_DATA_ROOT` to another KITTI data root.
- See [DATA_LAYOUT.md](DATA_LAYOUT.md) for the local data layout.

Main entry points:

```bash
python scripts/run_unified_evaluation.py
python scripts/run_ood_fallback_evaluation.py
python scripts/run_degradation_experiments.py
python scripts/run_robust_training_evaluation.py
python scripts/run_hilti_external_evaluation.py
python scripts/run_kiss_icp_baseline.py
python scripts/benchmark_runtime.py
python scripts/summarize_scene_profiles.py
python scripts/build_kiss_daogf_cache.py
python scripts/run_kiss_daogf_evaluation.py
```

Compile the technical report:

```bash
cd thesis
xelatex -interaction=nonstopmode main.tex
```

Run tests:

```bash
.venv/bin/pytest -q
```

## Portfolio Reading Path

- Project summary: [docs/portfolio_summary.md](docs/portfolio_summary.md)
- Technical report PDF: [thesis/main.pdf](thesis/main.pdf)
- Main method implementation and experiment script: `scripts/run_kiss_daogf_evaluation.py`
- Unified evaluation results: `outputs/kiss_daogf_results_short.json`
- KISS-DAOGF main table: `outputs/tables/short/table_kiss_daogf_main.tex`
- KISS-DAOGF degradation table: `outputs/tables/short/table_kiss_daogf_degradation.tex`
- DA-OGF ablation table: `outputs/tables/short/table_da_ogf_ablation.tex`
- Routing-quality table: `outputs/tables/short/table_kiss_daogf_detection_quality.tex`
- Routing-label F1/confusion matrix: `outputs/tables/short/table_kiss_daogf_detection_f1.tex`, `outputs/tables/short/table_kiss_daogf_detection_confusion.tex`
- Hilti external-validation table: `outputs/tables/short/table_hilti_external.tex`
- Road-scene profiles: `outputs/tables/short/table_scene_profiles.tex`

## Limitations

- This system is a lightweight risk-aware fusion research platform on top of a strong LiDAR frontend, not a replacement for LIO-SAM or FAST-LIO.
- The main point-cloud frontend is KISS-ICP; historical weak-frontend code remains only for ablation and compatibility entry points.
- The short-protocol average gain mainly comes from the scene-shift stress record; on clean short segments with strong KISS-ICP, DA-OGF can perturb the geometric frontend.
- The MLP uses roughly 500 frames and six hand-engineered features per road record, so generalization depends on scene coverage.
- KITTI OXTS does not provide raw GNSS pseudoranges or multipath labels. Multipath is a motivation for degraded navigation priors and controlled simulation, not a condition that can be asserted from a record identifier.
- The sampled 500-frame prefixes of 00/01/02/04/05/06/07 all have nominal OXTS quality fields, so real navigation degradation is still evaluated primarily through controlled injection.
- DA-OGF is stable under velocity noise, GPS/OXTS velocity outages, and gyroscope bias, but full-protocol long-horizon consistency still requires explicit state modeling.
- Hilti external validation shows that the fallback policy needs geometry-quality awareness in non-road scenes.
- KISS-ICP quality routing is integrated: short-protocol caches export KISS-derived `registration_rmse`, `fitness`, `inlier_ratio`, and related fields. DA-OGF preferentially uses these quantities to block unreliable pass-through or geometric fallback; caches containing only poses use a LiDAR-navigation disagreement proxy. Native KISS-ICP internal covariance and local-map degradation logs remain future enhancements.

## License

MIT
