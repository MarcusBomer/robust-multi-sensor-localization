# Journal Mainline Restructure

## Proposed Title

Risk-Aware LiDAR-OXTS/IMU Fusion for Robust Urban Localization under Degradation

中文可写为：

面向城市道路退化场景的风险感知LiDAR-OXTS/IMU融合定位方法

## Core Story

The journal paper should not present the work as a broad collection of old
frontends, preprocessing, EKF, MLP, KISS-ICP, and degradation experiments.  The
central story should be:

1. Urban localization contains multiple risk sources: navigation-prior
   degradation, LiDAR geometric degradation, and learning-model scene shift.
2. Known navigation degradation, LiDAR geometric degradation, dynamic IMU risk,
   and unknown OOD should be handled differently.
3. DA-OGF implements this distinction: known GPS/OXTS velocity dropout is routed
   to a degradation-aware MLP, LiDAR degradation reduces the geometry branch,
   dynamic/vibration risk uses the KISS geometry branch when reliable, and
   persistent gyro-bias risk uses a lightweight bias state plus split
   translation/rotation fusion weights; unknown feature OOD falls back to
   geometry or an interpretable branch.
4. The strongest claim is not that DA-OGF beats KISS-ICP on every clean segment.
   The claim is that it provides an inspectable protection layer that fixes the
   distribution-shift stress case and avoids major failures under controlled
   navigation degradations.

## Main Contributions

1. A risk-aware degradation/OOD-guarded fusion strategy, DA-OGF, for lightweight
   LiDAR-OXTS/IMU urban localization on top of a KISS-ICP LiDAR frontend.
2. A unified comparison of analytical fusion, SE(3)-EKF, clean-only MLP,
   robust MLP, and DA-OGF under fixed leave-one-record-out evaluation.
3. A systematic robustness analysis showing that DA-OGF improves the short
   protocol mean and controlled GPS/OXTS dropout and gyro-bias cases, while
   per-record losses against strong KISS-ICP, full-protocol consistency, and
   severe LiDAR degradation remain boundaries requiring stronger state and
   geometry-quality modeling.
4. A scene-profile layer that describes KITTI records by road role and OXTS
   quality fields instead of treating record numbers as the scientific claim.
5. A KISS-ICP mainline where the same-sensor LiDAR branch is fixed and DA-OGF
   is evaluated as the risk router on top of it.
6. An explicit negative-result layer: route-label F1/diagnostics, Hilti fixed
   fallback failure, and full-protocol results constrain the paper's claims.

## Suggested Journal Paper Structure

1. Introduction
2. Related Work
3. Method
   - KISS-ICP LiDAR and OXTS/IMU fusion framework
   - Supervised fusion weight learning
   - Degradation-aware training
   - DA-OGF risk router: when to use MLP, analytical/EKF fallback, or geometry
     fallback
4. Experiments
   - Setup and metrics
   - KISS-ICP + DA-OGF main results by road scene role
   - Degradation robustness and route counts
   - KISS-ICP/Pareto positioning and same-sensor fusion analysis as supplement
5. Discussion
   - What DA-OGF solves
   - Why DA-OGF should be interpreted as a risk-protection layer, not a uniform
     clean-segment accuracy booster
   - Why the lightweight gyro-bias state still does not replace full IMU preintegration
   - Runtime and engineering limits
6. Conclusion

## What To De-emphasize For Submission

- Preprocessing ablation should be shortened to an implementation/ablation
  subsection, not a main contribution.
- Historical point-cloud frontends should be kept as supporting ablations, not
  the title contribution.
- KISS-ICP is now the preferred LiDAR front end for the journal extension, but
  the central claim remains DA-OGF risk routing rather than KISS-ICP itself.
- Stereo VO, YOLO, dynamic-object visual masking, and old visual figures should
  not appear in the journal mainline.
- Detection F1 tables should be described as route-label diagnostics because
  unknown OOD and dynamic-risk categories do not have independent positive
  samples in the controlled degradation grid.
- Hilti Run2 300-frame results should be described as an OOD fallback stress
  test, not as cross-dataset generalization proof.
