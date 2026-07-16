"""KISS-derived registration quality metrics for DA-OGF routing."""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields

import numpy as np


_MAX_QUALITY_ABS_VALUE = 1.0e6


@dataclass(frozen=True)
class KissRegistrationQuality:
    """Per-frame post-registration quality measured against the pre-update map."""

    registration_rmse: float
    fitness: float
    inlier_ratio: float
    correspondences: float
    condition_number: float
    covariance_trace: float

    @classmethod
    def empty(cls) -> "KissRegistrationQuality":
        return cls(
            registration_rmse=float("nan"),
            fitness=float("nan"),
            inlier_ratio=float("nan"),
            correspondences=0.0,
            condition_number=float("nan"),
            covariance_trace=float("nan"),
        )


def _transform_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(pose, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("pose must have shape (4, 4)")
    return pts @ T[:3, :3].T + T[:3, 3]


def _within_quality_scale(*arrays: np.ndarray) -> bool:
    for arr in arrays:
        if arr.size and float(np.max(np.abs(arr))) > _MAX_QUALITY_ABS_VALUE:
            return False
    return True


def _condition_number(points: np.ndarray) -> float:
    if points.shape[0] < 3:
        return float("nan")
    centered = points - np.mean(points, axis=0, keepdims=True)
    covariance = centered.T @ centered / max(points.shape[0] - 1, 1)
    eigvals = np.linalg.eigvalsh(covariance)
    largest = float(np.max(eigvals))
    smallest = float(max(np.min(eigvals), 1.0e-12))
    return largest / smallest


def _stride_sample(points: np.ndarray, max_points: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    indices = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
    return points[indices]


def _nearest_distances(
    points: np.ndarray,
    target: np.ndarray,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    if points.size == 0 or target.size == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(points.shape[0], dtype=np.float64)
    for start in range(0, points.shape[0], chunk_size):
        chunk = points[start : start + chunk_size]
        diff = chunk[:, None, :] - target[None, :, :]
        sq_dists = np.einsum("ijk,ijk->ij", diff, diff)
        out[start : start + chunk.shape[0]] = np.sqrt(np.min(sq_dists, axis=1))
    return out


def estimate_registration_quality(
    source_points: np.ndarray,
    map_points: np.ndarray,
    pose: np.ndarray,
    *,
    max_correspondence_distance: float,
    max_source_points: int = 256,
    max_map_points: int = 2048,
) -> KissRegistrationQuality:
    """Estimate KISS registration quality from nearest neighbours in the map.

    The KISS-ICP Python API does not expose C++ internal residuals. This helper
    computes deterministic post-registration nearest-neighbour residuals against
    the local map before it is updated with the current frame.
    """
    pose_arr = np.asarray(pose, dtype=np.float64)
    if (
        pose_arr.shape != (4, 4)
        or not np.all(np.isfinite(pose_arr))
        or not _within_quality_scale(pose_arr)
    ):
        return KissRegistrationQuality.empty()

    source = np.asarray(source_points, dtype=np.float64).reshape(-1, 3)
    target = np.asarray(map_points, dtype=np.float64).reshape(-1, 3)
    source = source[np.all(np.isfinite(source), axis=1)]
    target = target[np.all(np.isfinite(target), axis=1)]
    if source.size == 0 or target.size == 0:
        return KissRegistrationQuality.empty()
    if not _within_quality_scale(source, target):
        return KissRegistrationQuality.empty()

    transformed = _stride_sample(_transform_points(source, pose_arr), max_source_points)
    transformed = transformed[np.all(np.isfinite(transformed), axis=1)]
    target = _stride_sample(target, max_map_points)
    if transformed.size == 0 or target.size == 0:
        return KissRegistrationQuality.empty()
    dists = _nearest_distances(transformed, target)
    finite = np.isfinite(dists)
    inlier_mask = finite & (dists <= float(max_correspondence_distance))
    n_source = max(transformed.shape[0], 1)
    n_inliers = int(np.count_nonzero(inlier_mask))
    if n_inliers == 0:
        return KissRegistrationQuality(
            registration_rmse=float("nan"),
            fitness=0.0,
            inlier_ratio=0.0,
            correspondences=0.0,
            condition_number=float("nan"),
            covariance_trace=float("nan"),
        )

    inlier_residuals = np.asarray(dists[inlier_mask], dtype=np.float64)
    rmse = float(np.sqrt(np.mean(inlier_residuals**2)))
    ratio = float(n_inliers / n_source)
    return KissRegistrationQuality(
        registration_rmse=rmse,
        fitness=ratio,
        inlier_ratio=ratio,
        correspondences=float(n_inliers),
        condition_number=_condition_number(transformed[inlier_mask]),
        covariance_trace=float(np.var(inlier_residuals)),
    )


def quality_records_to_arrays(
    records: list[KissRegistrationQuality],
) -> dict[str, np.ndarray]:
    """Convert quality records to cache-ready arrays."""
    names = [field.name for field in fields(KissRegistrationQuality)]
    columns = {name: [] for name in names}
    for record in records:
        for name, value in zip(names, astuple(record), strict=True):
            columns[name].append(float(value))
    return {
        name: np.asarray(values, dtype=np.float64)
        for name, values in columns.items()
    }
