"""Relative Pose Error (RPE) per KITTI odometry benchmark.

Computes translation (%) and rotation (deg/100m) RPE over distance-based
segments (100 m to 800 m), compatible with the standard KITTI evaluation.
"""

from __future__ import annotations

import numpy as np


def _to_SE3(pose34: np.ndarray) -> np.ndarray:
    """Convert (3,4) or (N,3,4) to (4,4) or (N,4,4) homogeneous matrices."""
    if pose34.ndim == 2:
        mat = np.eye(4, dtype=pose34.dtype)
        mat[:3, :] = pose34
        return mat
    n = pose34.shape[0]
    mats = np.zeros((n, 4, 4), dtype=pose34.dtype)
    mats[:, :3, :] = pose34
    mats[:, 3, 3] = 1.0
    return mats


def _translation_norm(T: np.ndarray) -> float:
    """Extract translation norm from a 4x4 SE(3) matrix."""
    return float(np.linalg.norm(T[:3, 3]))


def _rotation_angle_deg(T: np.ndarray) -> float:
    """Extract rotation angle in degrees from a 4x4 SE(3) matrix."""
    R = T[:3, :3]
    cos = (np.trace(R) - 1.0) / 2.0
    cos = max(-1.0, min(1.0, cos))
    return float(np.degrees(np.arccos(cos)))


def rpe_kitti(
    pred_poses34: np.ndarray,
    gt_poses34: np.ndarray,
    *,
    distances: tuple[float, ...] = (100, 200, 300, 400, 500, 600, 700, 800),
    delta: float = 0.10,  # fraction tolerance around target distance
) -> dict[str, float | dict[str, float]]:
    """KITTI-style Relative Pose Error on full (N,3,4) pose matrices.

    For each target distance, finds all frame pairs (i,j) whose GT
    cumulative travel distance falls within ±delta fraction of the target,
    then averages the relative translation / rotation errors over those pairs.

    Parameters
    ----------
    pred_poses34, gt_poses34 :
        (N, 3, 4) pose arrays (KITTI convention).
    distances :
        Target segment lengths in meters.
    delta :
        Fractional tolerance for matching target distances.

    Returns
    -------
    dict with keys:
      - ``rpe_t``: average translation RPE (%)
      - ``rpe_r``: average rotation RPE (deg/100m)
      - ``per_distance``: ``{dist_m: {"t": %, "r": deg/100m, "n_pairs": int}}``
    """
    if pred_poses34.shape != gt_poses34.shape:
        msg = f"Shape mismatch: pred {pred_poses34.shape}, gt {gt_poses34.shape}"
        raise ValueError(msg)
    n = pred_poses34.shape[0]

    # ground truth cumulative arc length for each frame
    gt_xyz = gt_poses34[:, :, 3]
    arc = np.zeros(n, dtype=np.float64)
    arc[1:] = np.cumsum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1))

    pred_SE3 = _to_SE3(pred_poses34)
    gt_SE3 = _to_SE3(gt_poses34)

    all_t_pct: list[float] = []
    all_r_dpm: list[float] = []
    per_dist: dict[str, dict[str, float]] = {}

    for d_target in distances:
        t_errs: list[float] = []
        r_errs: list[float] = []
        lo = d_target * (1.0 - delta)
        hi = d_target * (1.0 + delta)

        i = 0
        for j in range(1, n):
            while i < j and arc[j] - arc[i] > hi:
                i += 1
            if i >= j:
                continue
            dist_ij = arc[j] - arc[i]
            if dist_ij < lo:
                continue
            # relative poses
            dP = np.linalg.inv(gt_SE3[i]) @ gt_SE3[j]
            dQ = np.linalg.inv(pred_SE3[i]) @ pred_SE3[j]
            E = np.linalg.inv(dQ) @ dP   # relative error
            t_err = _translation_norm(E)
            r_err = _rotation_angle_deg(E)
            t_errs.append(t_err)
            r_errs.append(r_err)

        if t_errs:
            mean_t = float(np.mean(t_errs))
            mean_r = float(np.mean(r_errs))
            t_pct = mean_t / d_target * 100.0
            r_dpm = mean_r / d_target * 100.0
            all_t_pct.append(t_pct)
            all_r_dpm.append(r_dpm)
            per_dist[str(int(d_target))] = {
                "t": t_pct, "r": r_dpm, "n_pairs": len(t_errs),
            }

    rpe_t = float(np.mean(all_t_pct)) if all_t_pct else float("nan")
    rpe_r = float(np.mean(all_r_dpm)) if all_r_dpm else float("nan")
    return {"rpe_t": rpe_t, "rpe_r": rpe_r, "per_distance": per_dist}


def rpe_trajectory(
    pred_poses34: np.ndarray,
    gt_poses34: np.ndarray,
    *,
    step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame relative pose error (no distance binning).

    Returns ``(trans_err_m, rot_err_deg)`` arrays of length N-step.
    Each entry is the relative error between frames i and i+step.
    """
    if pred_poses34.shape != gt_poses34.shape:
        msg = f"Shape mismatch: pred {pred_poses34.shape}, gt {gt_poses34.shape}"
        raise ValueError(msg)
    n = pred_poses34.shape[0]
    pred_SE3 = _to_SE3(pred_poses34)
    gt_SE3 = _to_SE3(gt_poses34)

    t_errs = np.empty(n - step, dtype=np.float64)
    r_errs = np.empty(n - step, dtype=np.float64)
    for i in range(n - step):
        j = i + step
        dP = np.linalg.inv(gt_SE3[i]) @ gt_SE3[j]
        dQ = np.linalg.inv(pred_SE3[i]) @ pred_SE3[j]
        E = np.linalg.inv(dQ) @ dP
        t_errs[i] = _translation_norm(E)
        r_errs[i] = _rotation_angle_deg(E)
    return t_errs, r_errs
