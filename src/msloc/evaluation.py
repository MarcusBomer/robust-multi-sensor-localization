"""Shared evaluation utilities: metrics computation, pose chaining.

Used by run_unified_evaluation.py and the standalone experiment scripts
(kiss-icp baseline, degradation experiments).
"""

from __future__ import annotations

import numpy as np

from msloc.io.poses import translation_vectors
from msloc.metrics.alignment import apply_sim3, umeyama_sim3
from msloc.metrics.rpe import rpe_kitti


def compute_metrics(poses: np.ndarray, T_WC_gt: np.ndarray) -> dict:
    """Compute ATE(Sim3), ATE(SE3 no-scale), and KITTI RPE.

    Parameters:
        poses: (N, 3, 4) KITTI camera-frame poses.
        T_WC_gt: (N, 4, 4) or (N, 3, 4) ground-truth poses.

    Returns:
        dict with keys ate_sim3, ate_se3, rpe_t, rpe_r, sim3_scale.
    """
    pred_xyz = translation_vectors(poses)
    if T_WC_gt.ndim == 3 and T_WC_gt.shape[1:] == (4, 4):
        gt_xyz = T_WC_gt[:len(pred_xyz), :3, 3]
    else:
        gt_xyz = translation_vectors(T_WC_gt[:len(pred_xyz)])
    n = min(pred_xyz.shape[0], gt_xyz.shape[0])
    pred_xyz = pred_xyz[:n]
    gt_xyz = gt_xyz[:n]

    # ATE with Sim(3) alignment (scale allowed)
    s_sim, R_sim, t_sim = umeyama_sim3(pred_xyz, gt_xyz, with_scale=True)
    aligned_sim = apply_sim3(pred_xyz, s_sim, R_sim, t_sim)
    ate_sim3 = float(np.sqrt(np.mean(np.linalg.norm(aligned_sim - gt_xyz, axis=1)**2)))

    # ATE with SE(3) alignment (no scale)
    _, R_se3, t_se3 = umeyama_sim3(pred_xyz, gt_xyz, with_scale=False)
    aligned_se3 = apply_sim3(pred_xyz, 1.0, R_se3, t_se3)
    ate_se3 = float(np.sqrt(np.mean(np.linalg.norm(aligned_se3 - gt_xyz, axis=1)**2)))

    # KITTI-style RPE (distance-based segments)
    gt_34 = T_WC_gt[:, :3, :] if T_WC_gt.shape[1:] == (4, 4) else T_WC_gt
    rpe_result = rpe_kitti(poses, gt_34)

    return {
        "ate_sim3": ate_sim3,
        "ate_se3": ate_se3,
        "rpe_t": rpe_result["rpe_t"],
        "rpe_r": rpe_result["rpe_r"],
        "sim3_scale": float(s_sim),
    }


def chain_poses(deltas: list[tuple[np.ndarray, np.ndarray]],
                T_IC: np.ndarray) -> np.ndarray:
    """Chain relative IMU-frame deltas into camera-frame global poses.

    Parameters:
        deltas: list of (R, t) pairs in IMU frame.
        T_IC: 4x4 IMU-to-camera extrinsics.

    Returns:
        (N+1, 3, 4) camera-frame poses.
    """
    T_WI = np.eye(4, dtype=np.float64)
    poses_list = [T_WI @ T_IC]
    for R, t in deltas:
        T_rel = np.eye(4)
        T_rel[:3, :3] = R
        T_rel[:3, 3] = t
        T_WI = T_WI @ T_rel
        poses_list.append(T_WI @ T_IC)
    out = np.zeros((len(poses_list), 3, 4), dtype=np.float64)
    for i, T in enumerate(poses_list):
        out[i] = T[:3, :4]
    return out
