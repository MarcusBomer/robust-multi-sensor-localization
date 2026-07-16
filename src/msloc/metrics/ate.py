"""Absolute trajectory error (ATE) on positions after Sim(3) alignment."""

from __future__ import annotations

import numpy as np

from msloc.metrics.alignment import apply_sim3, umeyama_sim3


def ate_rmse(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    *,
    with_scale: bool = True,
) -> tuple[float, dict[str, float]]:
    """Root-mean-square ATE after Umeyama alignment of `pred_xyz` to `gt_xyz`.

    Returns
    -------
    rmse :
        sqrt(mean(|| q_i - p_gt_i ||^2)) with q_i the aligned predictions.
    info :
        diagnostics: rmse, mean error, scale, Frobenius rotation error placeholder.
    """
    if pred_xyz.shape != gt_xyz.shape:
        msg = f"Shape mismatch pred {pred_xyz.shape} vs gt {gt_xyz.shape}."
        raise ValueError(msg)
    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))
    info = {
        "ate_rmse": rmse,
        "ate_mean": float(err.mean()),
        "ate_max": float(err.max()),
        "alignment_scale": float(s),
    }
    return rmse, info
