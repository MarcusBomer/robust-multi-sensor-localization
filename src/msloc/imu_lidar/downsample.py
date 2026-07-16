"""Optional point cloud downsampling."""

from __future__ import annotations

import numpy as np


def random_downsample(
    xyz: np.ndarray,
    max_points: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Uniform random subset without replacement; no-op if ``N <= max_points``."""
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        msg = f"Expected (N, 3), got {xyz.shape}."
        raise ValueError(msg)
    n = xyz.shape[0]
    if n <= max_points:
        return xyz
    gen = rng if rng is not None else np.random.default_rng()
    idx = gen.choice(n, size=max_points, replace=False)
    return xyz[idx]


def voxel_downsample(
    xyz: np.ndarray,
    voxel_size: float,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Downsample by taking one random point per voxel cell.

    Preserves spatial distribution better than pure random sampling,
    which is important for ICP rotation estimation.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        msg = f"Expected (N, 3), got {xyz.shape}."
        raise ValueError(msg)
    if xyz.shape[0] == 0:
        return xyz
    gen = rng if rng is not None else np.random.default_rng()

    inv_vs = 1.0 / voxel_size
    voxel_indices = np.floor(xyz * inv_vs).astype(np.int64)

    # Hash each voxel to a single integer key
    keys = (
        voxel_indices[:, 0].astype(np.int64) * 73856093
        ^ voxel_indices[:, 1].astype(np.int64) * 19349663
        ^ voxel_indices[:, 2].astype(np.int64) * 83492791
    )

    # For each voxel, select one random point
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    n_voxels = len(unique_keys)
    selected = np.zeros(n_voxels, dtype=np.int64)
    for k in range(n_voxels):
        in_voxel = np.where(inverse == k)[0]
        selected[k] = in_voxel[gen.integers(len(in_voxel))]

    return xyz[selected]
