"""Sim(3) alignment via Umeyama's closed form (Horn's method on positions).

Reference:
  Umeyama, S. (1991). Least-squares estimation of transformation parameters
  between two point patterns. IEEE PAMI 13(4), 376–380.
"""

from __future__ import annotations

import numpy as np


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, *, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate s, R, t minimizing sum || s * R @ src_i + t - dst_i ||^2.

    Parameters
    ----------
    src, dst :
        (N, 3) corresponding points (same count).
    with_scale :
        If False, fix scale s = 1 (SE(3) on positions via Procrustes without scaling).
    """
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        msg = f"Expected (N,3) arrays with identical shape, got {src.shape}, {dst.shape}."
        raise ValueError(msg)
    n = src.shape[0]
    if n == 0:
        msg = "Need at least one point."
        raise ValueError(msg)

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    cov = np.einsum("ni,nj->ij", dst_c, src_c, optimize=False) / n
    u, d, vt = np.linalg.svd(cov)
    d_mat = np.diag(d)
    s_mat = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        s_mat[2, 2] = -1.0
    r = u @ s_mat @ vt
    if with_scale:
        var_s = (src_c**2).sum() / n
        scale = float(np.trace(d_mat @ s_mat) / var_s) if var_s > 0 else 1.0
    else:
        scale = 1.0
    t = mu_d - scale * (r @ mu_s)
    return scale, r, t


def apply_sim3(points: np.ndarray, scale: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply X' = s * R @ X + t to each row of points (N,3)."""
    rotated = np.einsum("ij,nj->ni", np.asarray(r, dtype=np.float64), np.asarray(points, dtype=np.float64), optimize=False)
    return (scale * rotated) + t
