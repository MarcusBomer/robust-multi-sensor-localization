"""Utilities for using KISS-ICP poses as the LiDAR branch in DA-OGF."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from .mlp import fusion_features


_RMSE_QUALITY_KEYS = (
    "registration_rmse",
    "kiss_registration_rmse",
    "icp_rmse",
    "rmse",
    "residual_rmse",
    "mean_residual",
    "residual",
)
_AUX_QUALITY_KEYS = (
    "fitness",
    "inlier_ratio",
    "num_inliers",
    "correspondences",
    "condition_number",
    "covariance_trace",
)
_QUALITY_ROUTE_KEYS = {
    "fitness": "lidar_fitness",
    "inlier_ratio": "lidar_inlier_ratio",
    "condition_number": "lidar_condition_number",
    "covariance_trace": "lidar_covariance_trace",
    "num_inliers": "lidar_num_inliers",
    "correspondences": "lidar_correspondences",
}


@dataclass(frozen=True)
class KissQuality:
    """Optional KISS-ICP native quality channels aligned to frame deltas."""

    rmse: np.ndarray | None
    rmse_source: str | None
    metrics: dict[str, np.ndarray]


def _quality_vector(value: object, n: int) -> np.ndarray | None:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == n:
        return arr.copy()
    if arr.size == n + 1:
        return arr[1:].copy()
    return None


def extract_kiss_quality(kiss_quality: Mapping[str, object] | None, *, n: int) -> KissQuality:
    """Extract optional native KISS-ICP quality metrics.

    KISS-ICP cache variants in the wild do not share one fixed quality schema.
    This helper accepts common per-frame registration fields when present and
    leaves the downstream code on the previous disagreement proxy otherwise.
    """
    if not kiss_quality:
        return KissQuality(rmse=None, rmse_source=None, metrics={})

    metrics: dict[str, np.ndarray] = {}
    rmse = None
    rmse_source = None
    for key in (*_RMSE_QUALITY_KEYS, *_AUX_QUALITY_KEYS):
        if key not in kiss_quality:
            continue
        vector = _quality_vector(kiss_quality[key], n)
        if vector is None:
            continue
        metrics[key] = vector
        if rmse is None and key in _RMSE_QUALITY_KEYS:
            rmse = vector
            rmse_source = key
    return KissQuality(rmse=rmse, rmse_source=rmse_source, metrics=metrics)


def _frame_quality_value(value: object, index: int) -> float | None:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if arr.ndim == 0:
        out = float(arr)
    else:
        flat = arr.reshape(-1)
        if index < 0 or index >= flat.size:
            return None
        out = float(flat[index])

    return out if np.isfinite(out) else None


def kiss_quality_route_kwargs(cache: Mapping[str, object], index: int) -> dict[str, float]:
    """Return native KISS quality values as DA-OGF route keyword arguments."""
    kwargs: dict[str, float] = {}
    for metric_key, route_key in _QUALITY_ROUTE_KEYS.items():
        cache_key = f"kiss_quality_{metric_key}"
        if cache_key in cache:
            value = _frame_quality_value(cache[cache_key], index)
        elif metric_key in cache:
            value = _frame_quality_value(cache[metric_key], index)
        else:
            value = None
        if value is not None:
            kwargs[route_key] = value
    return kwargs


def cache_has_kiss_quality(cache: Mapping[str, object]) -> bool:
    """Return True when a cache contains numeric KISS quality channels."""
    for key, value in cache.items():
        if not str(key).startswith("kiss_quality_") or key == "kiss_quality_source":
            continue
        if _frame_quality_value(value, 0) is not None:
            return True
    return False


def _as_homogeneous_poses(poses: np.ndarray) -> np.ndarray:
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("poses must have shape (N, 3, 4) or (N, 4, 4)")
    if arr.shape[1:] == (4, 4):
        return arr.copy()
    if arr.shape[1:] != (3, 4):
        raise ValueError(f"unsupported pose shape {arr.shape}")
    out = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], arr.shape[0], axis=0)
    out[:, :3, :4] = arr
    return out


def poses34_to_relative_deltas(poses: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert global KITTI-format poses to frame-to-frame relative deltas."""
    T = _as_homogeneous_poses(poses)
    if T.shape[0] < 2:
        return []
    deltas: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(T.shape[0] - 1):
        T_rel = np.linalg.inv(T[i]) @ T[i + 1]
        deltas.append((T_rel[:3, :3].copy(), T_rel[:3, 3].copy()))
    return deltas


def replace_lidar_branch_with_kiss(
    cache: Mapping[str, object],
    kiss_poses: np.ndarray,
    *,
    kiss_quality: Mapping[str, object] | None = None,
    convert_camera_delta_to_cache_frame: bool = False,
    output_camera_frame: bool = False,
) -> dict[str, object]:
    """Return a cache whose LiDAR deltas are derived from KISS-ICP poses.

    Existing experiment caches keep IMU/OXTS deltas, ground truth, and timing.
    This helper swaps only ``R_icp``, ``t_icp``, ``rmse`` and ``features`` so the
    same MLP/EKF/DA-OGF evaluation code can be reused with a KISS-ICP front end.
    When KISS-ICP native quality channels such as ``registration_rmse`` are
    provided, the RMSE channel uses them. Otherwise it falls back to the
    disagreement proxy ``||t_kiss - t_nav||`` because basic cached KISS outputs
    often expose only poses.

    When ``output_camera_frame`` is true, both the OXTS/IMU prior and KISS
    deltas are expressed in the KITTI camera frame and ``T_CI`` is set to the
    identity. This makes the KISS LiDAR row exactly reproduce the standalone
    KISS-ICP baseline while keeping the downstream fusion interface unchanged.
    """
    kiss_deltas = poses34_to_relative_deltas(kiss_poses)
    n = min(len(kiss_deltas), len(cache["t_imu"]))

    out: dict[str, object] = dict(cache)
    for key in ("t_imu", "R_imu", "t_gt", "dt_list"):
        if key in cache:
            out[key] = list(cache[key])[:n]
    if "T_WC_gt" in cache:
        out["T_WC_gt"] = np.asarray(cache["T_WC_gt"])[: n + 1]

    T_CI = np.asarray(cache.get("T_CI", np.eye(4)), dtype=np.float64)
    T_IC = np.linalg.inv(T_CI)
    R_kiss: list[np.ndarray] = []
    t_kiss: list[np.ndarray] = []
    R_nav: list[np.ndarray] = []
    t_nav_list: list[np.ndarray] = []
    t_gt_list: list[np.ndarray] = []
    rmse_proxy: list[float] = []
    features: list[np.ndarray] = []

    native_quality = extract_kiss_quality(kiss_quality, n=n)

    for i, (R_cam, t_cam) in enumerate(kiss_deltas[:n]):
        T_rel = np.eye(4, dtype=np.float64)
        T_rel[:3, :3] = R_cam
        T_rel[:3, 3] = t_cam
        if convert_camera_delta_to_cache_frame and not output_camera_frame:
            T_rel = T_IC @ T_rel @ T_CI

        R = T_rel[:3, :3].copy()
        t = T_rel[:3, 3].copy()
        T_nav = np.eye(4, dtype=np.float64)
        T_nav[:3, :3] = np.asarray(out["R_imu"][i], dtype=np.float64)
        T_nav[:3, 3] = np.asarray(out["t_imu"][i], dtype=np.float64)
        if output_camera_frame:
            T_nav = T_CI @ T_nav @ T_IC
        t_nav = T_nav[:3, 3].copy()
        dt = float(out["dt_list"][i]) if "dt_list" in out else 1.0
        gyro_norm = float(cache["features"][i][3]) if "features" in cache else 0.0
        vel_norm = float(cache["features"][i][4]) if "features" in cache else float(np.linalg.norm(t_nav) / max(dt, 1e-3))
        disagreement = float(np.linalg.norm(t - t_nav))

        if output_camera_frame and "T_WC_gt" in out:
            T_gt = np.linalg.inv(np.asarray(out["T_WC_gt"])[i]) @ np.asarray(out["T_WC_gt"])[i + 1]
            t_gt_list.append(T_gt[:3, 3].copy())
        elif "t_gt" in out:
            t_gt_list.append(np.asarray(out["t_gt"][i], dtype=np.float64).copy())

        R_nav.append(T_nav[:3, :3].copy())
        t_nav_list.append(t_nav)
        R_kiss.append(R)
        t_kiss.append(t)
        rmse_value = float(native_quality.rmse[i]) if native_quality.rmse is not None else disagreement
        rmse_proxy.append(rmse_value)
        features.append(
            fusion_features(
                t_imu=t_nav,
                t_icp=t,
                icp_rmse=rmse_value,
                gyro_norm=gyro_norm,
                vel_norm=vel_norm,
                dt=dt,
            )
        )

    out["R_imu"] = R_nav
    out["t_imu"] = t_nav_list
    if t_gt_list:
        out["t_gt"] = t_gt_list
    out["R_icp"] = R_kiss
    out["t_icp"] = t_kiss
    out["rmse"] = np.asarray(rmse_proxy, dtype=np.float64)
    out["features"] = features
    if output_camera_frame:
        out["T_CI"] = np.eye(4, dtype=np.float64)
        out["cache_frame"] = "camera"
    else:
        out["cache_frame"] = "legacy_cache"
    out["lidar_frontend"] = "kiss_icp"
    if native_quality.rmse_source:
        out["rmse_semantics"] = f"kiss_native_{native_quality.rmse_source}"
        out["kiss_quality_source"] = native_quality.rmse_source
    else:
        out["rmse_semantics"] = "kiss_navigation_disagreement_proxy"
        out["kiss_quality_source"] = "navigation_disagreement_proxy"
    for key, value in native_quality.metrics.items():
        out[f"kiss_quality_{key}"] = value
    return out
