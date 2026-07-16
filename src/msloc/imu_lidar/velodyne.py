"""KITTI Velodyne `.bin` scan loader (Nx4 float32)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_velodyne_bin(path: Path | str, *, dtype: np.dtype = np.float32) -> np.ndarray:
    """Load a Velodyne scan as ``(N, 4)`` array ``x, y, z, intensity``."""
    path = Path(path)
    raw = np.fromfile(path, dtype=dtype)
    if raw.size % 4 != 0:
        msg = f"{path}: byte length not divisible by 4 (got {raw.size} floats-worth)."
        raise ValueError(msg)
    return raw.reshape(-1, 4)
