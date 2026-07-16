# DA-OGF Robust Localization Portfolio Summary

## One-Line Pitch

This project studies risk-aware lightweight LiDAR-OXTS/IMU localization on top
of a KISS-ICP LiDAR frontend under urban road-scene shift, navigation-prior
degradation, LiDAR geometric degradation, and dynamic IMU risk. It proposes
KISS-DAOGF, a degradation-aware OOD-guarded fusion strategy that separates
known navigation faults, LiDAR degradation, and unknown out-of-distribution
scenes. The project should be framed as a risk-protection layer above a strong
LiDAR frontend, not as a replacement for full LIO/SLAM.

## Research Question

Learning-based fusion can outperform hand-crafted rules when training and test
scenes are similar. The key question is whether such gains can be made safer
when the test scene changes or one sensor branch degrades. This project answers
that question by using KISS-ICP as the common point-cloud frontend and studying
the fusion head without claiming to replace full loop-closure or pose-graph
systems. A key part of the answer is negative: when KISS-ICP is already very
strong on clean short segments, the extra fusion head can perturb the geometry
result, so the method's strongest value is in stress cases and controlled
degradation rather than uniform wins everywhere.

## Method

DA-OGF uses a risk router:

1. Normal frames use learned MLP fusion weights.
2. Known GPS/OXTS velocity-dropout frames use a degradation-aware robust MLP.
3. LiDAR geometry-degraded frames reduce the geometry-branch weight or use a
   navigation/EKF guard.
4. Persistent gyro-bias risk updates a lightweight gyro-bias state and uses
   split translation/rotation fusion weights.
5. Dynamic IMU-risk frames use the KISS geometry branch when it is reliable,
   rather than being blindly routed to MLP.
6. Unknown OOD frames are detected by Mahalanobis feature distance and routed to
   analytical or geometry-aware fallback.

The key design choice is that known degradations and unknown OOD scenes are not
treated as the same failure mode. This avoids the failure of a naive Robust+OOD
cascade, which sends known velocity-dropout frames back to an analytical rule
that cannot repair the corrupted prior.

## Evidence

| Evidence Type | What It Shows | Project Artifact |
|---|---|---|
| KISS-DAOGF mainline | KISS-DAOGF improves short-protocol mean ATE, mainly by fixing the distribution-shift stress record | `outputs/tables/short/table_kiss_daogf_main.tex` |
| KISS degradation evaluation | Velocity noise, GPS/OXTS dropout, and gyro bias remain stable with split weights and lightweight bias state | `outputs/tables/short/table_kiss_daogf_degradation.tex` |
| Route-label diagnosis | Precision/recall/F1 and the confusion matrix expose which branch decisions are explicit; this is not a full generic degradation-detector benchmark | `outputs/tables/short/table_kiss_daogf_detection_f1.tex` |
| Route interpretability | Route counts show when MLP, geometry guard, or fallback is used | `outputs/kiss_daogf_results_short.json` |
| KISS-ICP and Pareto | KISS-ICP is the preferred LiDAR frontend for the journal version | `outputs/runtime_pareto_short.json` |
| KISS front-end bridge | KISS-ICP feeds the same DA-OGF interface | `scripts/build_kiss_daogf_cache.py`, `scripts/run_kiss_daogf_evaluation.py` |
| Hilti external validation | Non-road OOD scenes require geometry-aware fallback | `outputs/hilti_external_results_short.json` |
| Scene profiles | KITTI records are described by road role and OXTS quality fields | `outputs/scene_profiles_short.json` |

## What Makes It Portfolio-Worthy

- It contains a complete research loop: hypothesis, method, baselines,
  ablations, failure cases, external validation and a written thesis.
- It does not hide negative results. Segment-level losses versus KISS-ICP,
  full-protocol consistency, lightweight bias-state limits and Hilti all expose
  important boundaries of the method.
- It separates algorithmic contribution from engineering scope. KISS-ICP is used
  as the strong LiDAR frontend, while DA-OGF contributes risk-aware fusion and
  trustworthy branch selection on top.
- It is reproducible through scripts and saved outputs rather than only through
  screenshots or hand-written tables.

## Best Use in a Portfolio

Present it as a research engineering project, not as a production SLAM system.
The strongest framing is:

> A lightweight robust localization platform that diagnoses when learned
> LiDAR-OXTS/IMU fusion succeeds, when it fails, and how degradation-aware OOD
> guarding can make the learned branch safer.

Recommended display order:

1. Show the DA-OGF system diagram or README method overview.
2. Show the KISS-DAOGF main table, but explain that the average gain is driven by the distribution-shift stress-record improvement.
3. Show the degradation table, especially GPS/OXTS dropout and the gyro-bias state result.
4. Show route interpretability from `kiss_daogf_results_short.json`.
5. Show KISS-ICP/Pareto and Hilti as honest boundary evidence.

## Current Publication Position

The project is suitable for a graduate thesis and is close to an application
journal submission if framed as degradation-aware lightweight fusion rather than
as a new state-of-the-art LIO system. Its publication strength comes from the
systematic experimental design, route interpretability, and boundary analysis.
The main remaining risks are limited dataset scale, incomplete KISS-ICP quality
diagnostics, segment-level losses when KISS-ICP is already strong, and the fact
that DA-OGF still uses a lightweight gyro-bias state rather than full IMU preintegration
bias modeling. The journal extension now uses KISS-ICP as the default LiDAR branch;
the historical weaker frontend is retained only for ablation/compatibility.
