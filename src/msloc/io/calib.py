"""Load KITTI calibration files (P0–P3, R_rect, Tr_*)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class KittiCalib:
    """Parsed KITTI `calib.txt` with 3x4 projection matrices."""

    P0: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    P3: np.ndarray
    raw_lines: dict[str, np.ndarray]

    @property
    def K2(self) -> np.ndarray:
        """Intrinsic 3x3 for left rectified camera (P2)."""
        p = self.P2[:, :3]
        return p


def load_kitti_calib(path: Path | str) -> KittiCalib:
    path = Path(path)
    raw: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        vals = np.asarray(rest.split(), dtype=np.float64)
        raw[key] = vals

    def m34(name: str) -> np.ndarray:
        v = raw[name]
        if v.size != 12:
            msg = f"Expected 12 values for {name}, got {v.size}."
            raise ValueError(msg)
        return v.reshape(3, 4)

    return KittiCalib(
        P0=m34("P0"),
        P1=m34("P1"),
        P2=m34("P2"),
        P3=m34("P3"),
        raw_lines={k: v for k, v in raw.items()},
    )
