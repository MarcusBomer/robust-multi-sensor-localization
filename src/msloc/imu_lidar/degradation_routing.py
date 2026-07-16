"""Decision rules for degradation-aware OOD-guarded fusion.

The routing layer is intentionally lightweight: it does not estimate a pose by
itself, but decides which fusion branch should be trusted for one frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class DegradationKind(str, Enum):
    """Frame-level risk categories used by DA-OGF."""

    IN_DISTRIBUTION = "in_distribution"
    NAVIGATION_DROPOUT = "navigation_dropout"
    NAVIGATION_DYNAMIC = "navigation_dynamic"
    GYRO_BIAS = "gyro_bias"
    LIDAR_GEOMETRY_DEGRADED = "lidar_geometry_degraded"
    UNKNOWN_OOD = "unknown_ood"


class FusionStrategy(str, Enum):
    """Fusion branch selected after degradation and OOD checks."""

    CLEAN_MLP = "clean_mlp"
    ROBUST_MLP = "robust_mlp"
    KISS_PASSTHROUGH = "kiss_passthrough"
    ANALYTICAL_FALLBACK = "analytical_fallback"
    NAVIGATION_GUARD = "navigation_guard"
    GEOMETRY_GUARD = "geometry_guard"
    GYRO_BIAS_GUARD = "gyro_bias_guard"
    ADAPTIVE_STATE_MODEL = "adaptive_state_model"


@dataclass(frozen=True)
class DAOGFDecision:
    """Result of routing a single frame through DA-OGF."""

    degradation: DegradationKind
    strategy: FusionStrategy
    use_mlp: bool
    reason: str
    ood_score: float | None = None
    ood_threshold: float | None = None


def is_navigation_dropout_signature(
    feature: np.ndarray,
    *,
    vel_norm_max: float = 0.05,
    nav_speed_max: float = 0.05,
    lidar_speed_min: float = 0.2,
) -> bool:
    """Recognize an OXTS/GNSS velocity-dropout signature in fusion features.

    Feature order follows :func:`msloc.imu_lidar.mlp.fusion_features`:
    ``[nav_speed, lidar_speed, lidar_rmse, gyro_norm, vel_norm, dt]``.
    """
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    if x.shape[0] < 5:
        raise ValueError("navigation-dropout signature requires at least 5 features")
    nav_speed = float(x[0])
    lidar_speed = float(x[1])
    vel_norm = float(x[4])
    return vel_norm < vel_norm_max and nav_speed < nav_speed_max and lidar_speed > lidar_speed_min


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def route_da_ogf(
    feature: np.ndarray,
    *,
    ood_detector=None,
    ood_score: float | None = None,
    ood_threshold: float | None = None,
    gyro_bias_score: float | None = None,
    lidar_planarity: float | None = None,
    lidar_repetition: float | None = None,
    lidar_fitness: float | None = None,
    lidar_inlier_ratio: float | None = None,
    lidar_condition_number: float | None = None,
    lidar_covariance_trace: float | None = None,
    lidar_num_inliers: float | None = None,
    lidar_correspondences: float | None = None,
    lidar_rmse_high: float = 1.5,
    lidar_rmse_low: float = 0.3,
    gyro_bias_threshold: float = 0.02,
    planarity_high: float = 0.90,
    repetition_high: float = 0.85,
    fitness_low: float = 0.30,
    inlier_ratio_low: float = 0.30,
    condition_number_high: float = 1.0e4,
    covariance_trace_high: float = 1.0,
    min_num_inliers: float | None = None,
    min_correspondences: float | None = None,
    dynamic_gyro_threshold: float = 0.35,
    dynamic_speed_threshold: float = 25.0,
    prefer_geometry_on_ood: bool = False,
    minimal_intervention: bool = False,
    minimal_intervention_rmse_max: float | None = None,
    minimal_intervention_speed_gap_max: float = 0.25,
) -> DAOGFDecision:
    """Choose the DA-OGF fusion branch for one frame.

    Known, directly observable degradation is handled before OOD. This is the
    key DA-OGF distinction: known degradation can be routed to a trained robust
    branch, while truly unknown scenes should fall back to interpretable logic.
    """
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    if x.shape[0] < 6:
        raise ValueError("DA-OGF routing expects the 6-D fusion feature vector")

    if ood_detector is not None:
        ood_score = float(ood_detector.score(x))
        ood_threshold = float(ood_detector.threshold)
    is_ood = (
        ood_score is not None
        and ood_threshold is not None
        and float(ood_score) > float(ood_threshold)
    )

    nav_speed, lidar_speed, lidar_rmse, gyro_norm, vel_norm, _dt = map(float, x[:6])

    if is_navigation_dropout_signature(x):
        return DAOGFDecision(
            degradation=DegradationKind.NAVIGATION_DROPOUT,
            strategy=FusionStrategy.ROBUST_MLP,
            use_mlp=True,
            reason="navigation velocity is near zero while LiDAR still observes motion",
            ood_score=ood_score,
            ood_threshold=ood_threshold,
        )

    lidar_geometry_bad = lidar_rmse >= lidar_rmse_high
    if lidar_planarity is not None and lidar_planarity >= planarity_high:
        lidar_geometry_bad = True
    if lidar_repetition is not None and lidar_repetition >= repetition_high:
        lidar_geometry_bad = True
    native_quality_flags: list[str] = []
    finite_fitness = _finite_or_none(lidar_fitness)
    finite_inlier_ratio = _finite_or_none(lidar_inlier_ratio)
    finite_condition_number = _finite_or_none(lidar_condition_number)
    finite_covariance_trace = _finite_or_none(lidar_covariance_trace)
    finite_num_inliers = _finite_or_none(lidar_num_inliers)
    finite_correspondences = _finite_or_none(lidar_correspondences)
    if finite_fitness is not None and finite_fitness < fitness_low:
        native_quality_flags.append("fitness")
    if finite_inlier_ratio is not None and finite_inlier_ratio < inlier_ratio_low:
        native_quality_flags.append("inlier_ratio")
    if (
        finite_condition_number is not None
        and finite_condition_number > condition_number_high
    ):
        native_quality_flags.append("condition_number")
    if (
        finite_covariance_trace is not None
        and finite_covariance_trace > covariance_trace_high
    ):
        native_quality_flags.append("covariance_trace")
    if (
        min_num_inliers is not None
        and finite_num_inliers is not None
        and finite_num_inliers < min_num_inliers
    ):
        native_quality_flags.append("num_inliers")
    if (
        min_correspondences is not None
        and finite_correspondences is not None
        and finite_correspondences < min_correspondences
    ):
        native_quality_flags.append("correspondences")
    if native_quality_flags:
        lidar_geometry_bad = True
    if lidar_geometry_bad:
        reason = "LiDAR residual or geometry score indicates unreliable scan matching"
        if native_quality_flags:
            reason = (
                "KISS-ICP native quality indicates unreliable scan matching: "
                + ", ".join(native_quality_flags)
            )
        return DAOGFDecision(
            degradation=DegradationKind.LIDAR_GEOMETRY_DEGRADED,
            strategy=FusionStrategy.NAVIGATION_GUARD,
            use_mlp=False,
            reason=reason,
            ood_score=ood_score,
            ood_threshold=ood_threshold,
        )

    if gyro_bias_score is not None and float(gyro_bias_score) >= gyro_bias_threshold:
        return DAOGFDecision(
            degradation=DegradationKind.GYRO_BIAS,
            strategy=FusionStrategy.GYRO_BIAS_GUARD,
            use_mlp=False,
            reason="persistent rotation innovation indicates gyroscope bias, so the KISS-ICP geometry branch is preferred",
            ood_score=ood_score,
            ood_threshold=ood_threshold,
        )

    dynamic_navigation = gyro_norm >= dynamic_gyro_threshold or vel_norm >= dynamic_speed_threshold
    if dynamic_navigation:
        if is_ood:
            return DAOGFDecision(
                degradation=DegradationKind.UNKNOWN_OOD,
                strategy=FusionStrategy.ANALYTICAL_FALLBACK,
                use_mlp=False,
                reason="navigation dynamics are outside the training distribution, so an interpretable fallback is safer than trusting one branch",
                ood_score=ood_score,
                ood_threshold=ood_threshold,
            )
        return DAOGFDecision(
            degradation=DegradationKind.NAVIGATION_DYNAMIC,
            strategy=FusionStrategy.GEOMETRY_GUARD,
            use_mlp=False,
            reason="navigation dynamics are risky while LiDAR residual remains usable, so the geometry branch is preferred",
            ood_score=ood_score,
            ood_threshold=ood_threshold,
        )

    if is_ood:
        strategy = (
            FusionStrategy.GEOMETRY_GUARD
            if prefer_geometry_on_ood and lidar_rmse <= lidar_rmse_low
            else FusionStrategy.ANALYTICAL_FALLBACK
        )
        return DAOGFDecision(
            degradation=DegradationKind.UNKNOWN_OOD,
            strategy=strategy,
            use_mlp=False,
            reason="feature is outside the training distribution",
            ood_score=ood_score,
            ood_threshold=ood_threshold,
        )

    if minimal_intervention:
        rmse_max = lidar_rmse_low if minimal_intervention_rmse_max is None else minimal_intervention_rmse_max
        low_risk_lidar = lidar_rmse <= rmse_max
        speed_agrees = abs(nav_speed - lidar_speed) <= minimal_intervention_speed_gap_max
        if low_risk_lidar and speed_agrees:
            return DAOGFDecision(
                degradation=DegradationKind.IN_DISTRIBUTION,
                strategy=FusionStrategy.KISS_PASSTHROUGH,
                use_mlp=False,
                reason="low-risk in-distribution frame, preserving the KISS-ICP geometry estimate",
                ood_score=ood_score,
                ood_threshold=ood_threshold,
            )

    return DAOGFDecision(
        degradation=DegradationKind.IN_DISTRIBUTION,
        strategy=FusionStrategy.CLEAN_MLP,
        use_mlp=True,
        reason=f"nominal agreement between navigation speed {nav_speed:.3f} and LiDAR speed {lidar_speed:.3f}",
        ood_score=ood_score,
        ood_threshold=ood_threshold,
    )
