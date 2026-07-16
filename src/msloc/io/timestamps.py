"""Timestamp utilities for KITTI `times.txt` and optional raw sync."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_kitti_times(path: Path | str) -> np.ndarray:
    """Load KITTI `times.txt`: one time-of-day offset per frame (seconds), shape (N,)."""
    path = Path(path)
    vals: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        vals.append(float(s))
    return np.asarray(vals, dtype=np.float64)


def align_index_series(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return indices into `b` closest to each value in `a` (same length assumptions)."""
    if a.ndim != 1 or b.ndim != 1:
        msg = "Expected 1-D arrays."
        raise ValueError(msg)
    idx = np.searchsorted(b, a, side="left")
    idx = np.clip(idx, 0, len(b) - 1)
    left = np.maximum(idx - 1, 0)
    choose_right = np.abs(b[idx] - a) < np.abs(b[left] - a)
    out = np.where(choose_right, idx, left)
    return out
