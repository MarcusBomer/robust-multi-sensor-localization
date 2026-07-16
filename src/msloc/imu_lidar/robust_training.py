"""Utilities for degradation-aware MLP training."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from typing import Callable

import numpy as np

from .degradation_routing import FusionStrategy, is_navigation_dropout_signature, route_da_ogf
from .gyro_bias import GyroBiasState, rolling_gyro_bias_estimates
from .kiss_frontend import kiss_quality_route_kwargs
from .mlp import analytical_fusion_alpha, blend_SE3, blend_SE3_split, collect_training_samples
from .ood import MahalanobisOOD


def _condition_indices(n_rows: int, max_samples: int | None) -> np.ndarray:
    if max_samples is None or n_rows <= max_samples:
        return np.arange(n_rows, dtype=np.int64)
    if max_samples <= 0:
        raise ValueError("max_samples_per_condition must be positive")
    return np.linspace(0, n_rows - 1, max_samples, dtype=np.int64)


def collect_balanced_training_samples(
    caches_by_condition: Mapping[str, Mapping[str, object]],
    *,
    max_samples_per_condition: int | None = None,
    return_labels: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect supervised fusion samples while capping each condition equally.

    The input mapping order is preserved so experiment scripts can build stable
    condition groups and reproducible JSON/table outputs.
    """
    if not caches_by_condition:
        raise ValueError("at least one training condition is required")

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    labels: list[str] = []

    for label, cache in caches_by_condition.items():
        X, y = collect_training_samples(
            cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"]
        )
        idx = _condition_indices(len(y), max_samples_per_condition)
        X_parts.append(X[idx])
        y_parts.append(y[idx])
        labels.extend([label] * len(idx))

    X_out = np.concatenate(X_parts, axis=0)
    y_out = np.concatenate(y_parts, axis=0)
    if return_labels:
        return X_out, y_out, np.asarray(labels, dtype=object)
    return X_out, y_out


def is_velocity_dropout_signature(
    feature: np.ndarray,
    *,
    vel_norm_max: float = 0.05,
    imu_speed_max: float = 0.05,
    icp_speed_min: float = 0.2,
) -> bool:
    """Recognize a known GPS/OXTS velocity-dropout feature signature."""
    return is_navigation_dropout_signature(
        feature,
        vel_norm_max=vel_norm_max,
        nav_speed_max=imu_speed_max,
        lidar_speed_min=icp_speed_min,
    )


def guarded_mlp_deltas(
    cache: Mapping[str, object],
    mlp,
    ood: MahalanobisOOD,
    *,
    rmse_low: float = 0.3,
    rmse_high: float = 1.5,
    max_alpha: float = 0.5,
    bypass_ood: Callable[[np.ndarray], bool] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Fuse cached deltas with an MLP guarded by analytical fallback.

    Returns:
        (deltas, fallback_rate), where each delta is ``(R, t)`` in the cache
        frame and fallback_rate is the fraction of frames routed to Analytical.
    """
    features = cache["features"]
    n = len(features)
    deltas: list[tuple[np.ndarray, np.ndarray]] = []
    fallback_count = 0

    for i in range(n):
        feature = np.asarray(features[i], dtype=np.float64)
        if ood.is_ood(feature) and not (bypass_ood is not None and bypass_ood(feature)):
            alpha = analytical_fusion_alpha(
                cache["rmse"][i],
                rmse_low=rmse_low,
                rmse_high=rmse_high,
                t_imu=cache["t_imu"][i],
                t_icp=cache["t_icp"][i],
            )
            alpha = min(alpha, max_alpha)
            fallback_count += 1
        else:
            alpha = mlp.forward_numpy(feature)

        deltas.append(
            blend_SE3(
                R_imu=cache["R_imu"][i],
                t_imu=cache["t_imu"][i],
                R_icp=cache["R_icp"][i],
                t_icp=cache["t_icp"][i],
                alpha=alpha,
            )
        )

    return deltas, float(fallback_count / max(n, 1))


def routed_da_ogf_deltas(
    cache: Mapping[str, object],
    clean_mlp,
    robust_mlp,
    ood: MahalanobisOOD,
    *,
    rmse_low: float = 0.3,
    rmse_high: float = 1.5,
    max_alpha: float = 0.5,
    route_kwargs: Mapping[str, object] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, float | dict[str, int]]]:
    """Fuse deltas using the explicit DA-OGF routing layer.

    This is a more inspectable sibling of :func:`guarded_mlp_deltas`. It reports
    which branch is used, so experiments can answer when MLP is trusted and when
    analytical, navigation-guard, or geometry-guard fallback is safer.
    """
    features = cache["features"]
    n = len(features)
    deltas: list[tuple[np.ndarray, np.ndarray]] = []
    route_counts: dict[str, int] = {}
    fallback_count = 0
    minimal_intervention_count = 0
    kiss_quality_count = 0
    kwargs = dict(route_kwargs or {})
    navigation_episode_guard = bool(kwargs.pop("navigation_episode_guard", True))
    gyro_bias_guard = bool(kwargs.pop("gyro_bias_guard", True))
    gyro_bias_window = int(kwargs.pop("gyro_bias_window", 20))
    gyro_bias_threshold = float(kwargs.pop("gyro_bias_threshold", 0.02))
    split_alpha = bool(kwargs.pop("split_alpha", False))
    gyro_bias_state_enabled = bool(kwargs.pop("gyro_bias_state", False))
    gyro_bias_state_threshold = float(kwargs.pop("gyro_bias_state_threshold", 0.005))
    gyro_bias_state_gain = float(kwargs.pop("gyro_bias_state_gain", 0.2))
    gyro_bias_translation_alpha = float(kwargs.pop("gyro_bias_translation_alpha", 1.0))
    known_navigation_episode = navigation_episode_guard and any(
        is_navigation_dropout_signature(np.asarray(feature, dtype=np.float64))
        for feature in features
    )
    dt_list = cache.get("dt_list", [1.0] * n)
    gyro_estimates = (
        rolling_gyro_bias_estimates(
            cache["R_imu"],
            cache["R_icp"],
            dt_list,
            window=gyro_bias_window,
        )
        if gyro_bias_guard
        else []
    )
    gyro_state = GyroBiasState(update_gain=gyro_bias_state_gain) if gyro_bias_state_enabled else None
    gyro_state_scores: list[float] = []

    for i in range(n):
        feature = np.asarray(features[i], dtype=np.float64)
        gyro_score = gyro_estimates[i].score_rad_s if gyro_estimates else None
        kiss_quality_kwargs = kiss_quality_route_kwargs(cache, i)
        frame_route_kwargs = {**kiss_quality_kwargs, **kwargs}
        if kiss_quality_kwargs:
            kiss_quality_count += 1
        decision = route_da_ogf(
            feature,
            ood_detector=ood,
            lidar_rmse_low=rmse_low,
            lidar_rmse_high=rmse_high,
            gyro_bias_score=gyro_score,
            gyro_bias_threshold=gyro_bias_threshold,
            **frame_route_kwargs,
        )
        strategy = decision.strategy
        if (
            known_navigation_episode
            and strategy
            not in (
                FusionStrategy.NAVIGATION_GUARD,
                FusionStrategy.GYRO_BIAS_GUARD,
            )
        ):
            strategy = FusionStrategy.ROBUST_MLP
        route_counts[strategy.value] = route_counts.get(strategy.value, 0) + 1

        if strategy == FusionStrategy.ROBUST_MLP:
            alpha = robust_mlp.forward_numpy(feature)
        elif strategy == FusionStrategy.CLEAN_MLP:
            alpha = clean_mlp.forward_numpy(feature)
        elif strategy == FusionStrategy.KISS_PASSTHROUGH:
            alpha = 1.0
            minimal_intervention_count += 1
        elif strategy in (FusionStrategy.GEOMETRY_GUARD, FusionStrategy.GYRO_BIAS_GUARD):
            alpha = 1.0
            fallback_count += 1
        elif strategy in (FusionStrategy.NAVIGATION_GUARD, FusionStrategy.ADAPTIVE_STATE_MODEL):
            alpha = min(
                analytical_fusion_alpha(
                    cache["rmse"][i],
                    rmse_low=rmse_low,
                    rmse_high=rmse_high,
                    t_imu=cache["t_imu"][i],
                    t_icp=cache["t_icp"][i],
                ),
                0.2,
            )
            fallback_count += 1
        else:
            alpha = analytical_fusion_alpha(
                cache["rmse"][i],
                rmse_low=rmse_low,
                rmse_high=rmse_high,
                t_imu=cache["t_imu"][i],
                t_icp=cache["t_icp"][i],
            )
            alpha = min(alpha, max_alpha)
            fallback_count += 1

        alpha_t = alpha_r = float(alpha)
        if split_alpha and strategy == FusionStrategy.GYRO_BIAS_GUARD:
            alpha_t = gyro_bias_translation_alpha
            alpha_r = 1.0

        R_imu = cache["R_imu"][i]
        apply_gyro_state = (
            gyro_state is not None
            and gyro_estimates
            and strategy == FusionStrategy.GYRO_BIAS_GUARD
        )
        if apply_gyro_state:
            estimate = gyro_estimates[i]
            if estimate.score_rad_s >= gyro_bias_state_threshold:
                gyro_state.update(estimate.bias_rad_s)
            if gyro_state.bias_rad_s is not None:
                gyro_state_scores.append(float(np.linalg.norm(gyro_state.bias_rad_s)))
                R_imu = gyro_state.correct_rotation(R_imu, float(dt_list[i]))

        fuse = blend_SE3_split if split_alpha else blend_SE3
        fuse_kwargs = (
            {
                "alpha_translation": alpha_t,
                "alpha_rotation": alpha_r,
            }
            if split_alpha
            else {"alpha": alpha}
        )
        deltas.append(
            fuse(
                R_imu=R_imu,
                t_imu=cache["t_imu"][i],
                R_icp=cache["R_icp"][i],
                t_icp=cache["t_icp"][i],
                **fuse_kwargs,
            )
        )

    summary = {
        "fallback_rate": float(fallback_count / max(n, 1)),
        "minimal_intervention_rate": float(minimal_intervention_count / max(n, 1)),
        "kiss_quality_available_rate": float(kiss_quality_count / max(n, 1)),
        "route_counts": route_counts,
    }
    if gyro_estimates:
        scores = [estimate.score_rad_s for estimate in gyro_estimates]
        summary["mean_gyro_bias_score"] = float(np.mean(scores))
        summary["max_gyro_bias_score"] = float(np.max(scores))
    if gyro_state_scores:
        summary["mean_gyro_bias_state_rad_s"] = float(np.mean(gyro_state_scores))
        summary["max_gyro_bias_state_rad_s"] = float(np.max(gyro_state_scores))
    return deltas, summary


def summarize_ablation_results(
    results: Mapping[str, object],
    *,
    scenario_groups: Mapping[str, Sequence[tuple[str, str]]],
    methods: Sequence[str],
    sequences: Sequence[str],
    fallback_method: str,
) -> list[dict[str, float | str]]:
    """Average method ATE and fallback rates for DA-OGF ablation tables."""
    rows: list[dict[str, float | str]] = []
    by_condition = results["by_condition"]

    for scenario, condition_refs in scenario_groups.items():
        row: dict[str, float | str] = {"scenario": scenario}
        for method in methods:
            vals = [
                by_condition[group][level][seq][method]["ate_sim3"]
                for group, level in condition_refs
                for seq in sequences
            ]
            row[method] = float(np.mean(vals))

        clean = float(row["clean_mlp"])
        guarded = float(row[fallback_method])
        row["delta_vs_clean_pct"] = (guarded - clean) / clean * 100.0 if clean > 0 else 0.0

        fallback_vals = [
            by_condition[group][level][seq][fallback_method].get("fallback_rate", 0.0)
            for group, level in condition_refs
            for seq in sequences
        ]
        row["fallback_pct"] = 100.0 * float(np.mean(fallback_vals))
        rows.append(row)

    return rows
