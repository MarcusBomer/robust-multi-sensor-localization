"""Lightweight ICP variants: point-to-point (Kabsch) and point-to-plane (linearised).

All functions return ``(R, t, rmse)`` where ``target ≈ R @ source + t``.
"""

from __future__ import annotations

import numpy as np

from .rotation import rotvec_to_matrix


def _nearest_neighbors(query: np.ndarray, target: np.ndarray, *, k: int = 1, batch_size: int = 1024):
    """Return nearest-neighbour distances and indices using NumPy batches."""
    query = np.asarray(query, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if target.ndim != 2 or target.shape[1] != 3 or target.shape[0] == 0:
        raise ValueError("target must be a non-empty (N, 3) array")
    k = int(max(1, min(k, target.shape[0])))
    if query.shape[0] == 0:
        shape = (0,) if k == 1 else (0, k)
        return np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.int64)
    dist_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    for start in range(0, query.shape[0], batch_size):
        block = query[start:start + batch_size]
        d2 = np.sum((block[:, None, :] - target[None, :, :]) ** 2, axis=2)
        if k == 1:
            idx = np.argmin(d2, axis=1)
            dist_parts.append(np.sqrt(d2[np.arange(block.shape[0]), idx]))
            idx_parts.append(idx)
        else:
            idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            vals = np.take_along_axis(d2, idx, axis=1)
            order = np.argsort(vals, axis=1)
            idx = np.take_along_axis(idx, order, axis=1)
            vals = np.take_along_axis(vals, order, axis=1)
            dist_parts.append(np.sqrt(vals))
            idx_parts.append(idx)
    return np.concatenate(dist_parts, axis=0), np.concatenate(idx_parts, axis=0)


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform mapping ``src`` (Nx3) close to ``dst`` (Nx3), rows correspond."""
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        msg = f"src/dst must match (N, 3), got {src.shape} vs {dst.shape}."
        raise ValueError(msg)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    ss = src - mu_s
    dd = dst - mu_d
    h = np.einsum("ni,nj->ij", ss, dd, optimize=False)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = mu_d - np.einsum("ij,j->i", r, mu_s, optimize=False)
    return r.astype(np.float64), t.astype(np.float64)


def estimate_normals_knn(
    xyz: np.ndarray,
    *,
    k: int = 10,
    view_origin: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate surface normals via PCA on k nearest neighbours.

    Parameters
    ----------
    xyz : (N, 3) point cloud.
    k : Number of neighbours for the local covariance.
    view_origin : If given, flip normals so they point toward this point
        (sensor-centric convention: normal should face the LiDAR).

    Returns
    -------
    normals : (N, 3) unit-norm normal vectors.
    """
    _, idx = _nearest_neighbors(xyz, xyz, k=k)
    neighbours = xyz[idx]  # (N, k, 3)
    centred = neighbours - neighbours.mean(axis=1, keepdims=True)  # (N, k, 3)
    # Covariance per point: (N, 3, 3)
    cov = np.einsum("nki,nkj->nij", centred, centred) / (k - 1)

    # Smallest eigenvalue → eigenvector = normal
    eigvals, eigvecs = np.linalg.eigh(cov)  # eigh returns ascending eigenvalues
    normals = eigvecs[:, :, 0]  # (N, 3) — smallest eigenvalue column

    # Flip toward view origin
    if view_origin is not None:
        vo = np.asarray(view_origin, dtype=np.float64).reshape(1, 3)
        dots = np.sum(normals * (vo - xyz), axis=1)
        normals[dots < 0] *= -1.0

    # Normalise (already unit from eigh, but be safe)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return normals / norms


def icp_point_to_plane(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    R_init: np.ndarray | None = None,
    t_init: np.ndarray | None = None,
    max_iterations: int = 8,
    outlier_std: float = 3.0,
    normal_k: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align ``source`` to ``target`` minimising point-to-plane distance.

    Minimises  Σ_i ||(R·p_i + t − q_i)·n_i||²  using a linearised
    least-squares solve per iteration (Low, 2004).

    Parameters
    ----------
    normal_k : Number of neighbours for target normal estimation.
    """
    src = np.asarray(source_xyz, dtype=np.float64).copy()
    tgt = np.asarray(target_xyz, dtype=np.float64)
    R = np.eye(3, dtype=np.float64) if R_init is None else np.asarray(R_init, dtype=np.float64).copy()
    t = np.zeros(3, dtype=np.float64) if t_init is None else np.asarray(t_init, dtype=np.float64).copy()

    # Precompute target normals (sensor at origin for KITTI Velodyne)
    tgt_normals = estimate_normals_knn(tgt, k=normal_k, view_origin=np.zeros(3))

    rmse = 0.0
    for _ in range(max_iterations):
        # Transform source
        pts = np.einsum("ij,nj->ni", R, src, optimize=False) + t
        dist, idx = _nearest_neighbors(pts, tgt, k=1)
        corr = tgt[idx]          # closest target points
        n_pt = tgt_normals[idx]  # normals at those points

        # Outlier rejection (same MAD-based scheme as point-to-point)
        if outlier_std > 0 and len(dist) > 10:
            med = np.median(dist)
            mad = np.median(np.abs(dist - med))
            thresh = med + outlier_std * mad * 1.4826
            keep = dist < thresh
            if np.sum(keep) >= 6:  # need ≥ 6 for a determined 6×6 system
                pts = pts[keep]
                corr = corr[keep]
                n_pt = n_pt[keep]
                dist = dist[keep]

        # Build linear system for [Δω, Δt]:
        #   [-(R·p_i × n_i)ᵀ, n_iᵀ] · [Δω, Δt] = (q_i − R·p_i − t)·n_i
        n_corr = pts.shape[0]
        # (p' × n)·ω + n·v = (q − p')·n
        cr = np.cross(pts, n_pt)
        A = np.zeros((n_corr, 6), dtype=np.float64)
        A[:, :3] = cr     # + (p' × n)
        A[:, 3:6] = n_pt  # n
        b = np.sum((corr - pts) * n_pt, axis=1)

        # Solve A @ x = b (6-DOF update)
        try:
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            break

        domega = x[:3]
        dtrans = x[3:6]

        # Clamp update to prevent divergence
        max_angle = 0.5   # rad (~30°)
        max_trans = 2.0   # m
        angle = float(np.linalg.norm(domega))
        if angle > max_angle:
            domega *= max_angle / angle
        trans_norm = float(np.linalg.norm(dtrans))
        if trans_norm > max_trans:
            dtrans *= max_trans / trans_norm

        # Apply update
        R = rotvec_to_matrix(domega).astype(np.float64) @ R
        t = t + dtrans

        rmse = float(np.sqrt(np.mean(dist ** 2))) if len(dist) > 0 else rmse

    return R, t, rmse


def icp_point_to_point(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    R_init: np.ndarray | None = None,
    t_init: np.ndarray | None = None,
    max_iterations: int = 8,
    outlier_std: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align ``source`` to ``target``; return ``R, t`` with ``target ≈ R @ source + t``.

    Parameters
    ----------
    outlier_std :
        Number of standard deviations above the median distance for outlier
        rejection.  Correspondences with distance > median + outlier_std*std
        are excluded from the Kabsch step.  Set to 0 to disable.
    """
    if source_xyz.ndim != 2 or target_xyz.ndim != 2:
        msg = "Expected 2-D arrays."
        raise ValueError(msg)
    src = np.asarray(source_xyz, dtype=np.float64).copy()
    tgt = np.asarray(target_xyz, dtype=np.float64)
    R = np.eye(3, dtype=np.float64) if R_init is None else np.asarray(R_init, dtype=np.float64).copy()
    t = np.zeros(3, dtype=np.float64) if t_init is None else np.asarray(t_init, dtype=np.float64).copy()

    rmse = 0.0
    for _ in range(max_iterations):
        pts = np.einsum("ij,nj->ni", R, src, optimize=False) + t
        dist, idx = _nearest_neighbors(pts, tgt, k=1)
        corr = tgt[idx]

        if outlier_std > 0 and len(dist) > 10:
            med = np.median(dist)
            mad = np.median(np.abs(dist - med))
            thresh = med + outlier_std * mad * 1.4826  # 1.4826 scales MAD to STD
            keep = dist < thresh
            if np.sum(keep) >= 3:
                pts = pts[keep]
                corr = corr[keep]
                dist = dist[keep]

        Rn, tn = _kabsch(pts, corr)
        R = Rn @ R
        t = Rn @ t + tn
        rmse = float(np.sqrt(np.mean(dist**2)))

    return R, t, rmse
