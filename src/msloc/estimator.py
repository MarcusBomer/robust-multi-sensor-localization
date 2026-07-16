"""Estimator protocol for VO / VIO / LIO backends.

Concrete implementations live under ``msloc.baselines`` (including LiDAR–IMU
course pipelines ``imu_lidar_icp`` and ``imu_lidar_mlp``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class SequencePaths:
    data_root: Path
    sequence_dir: Path
    calib: Path
    times: Path
    ground_truth: Path | None
    image_left_glob: str | None = None
    image_right_glob: str | None = None
    raw_sync_dir: Path | None = None


@runtime_checkable
class TrajectoryEstimator(Protocol):
    """Produces KITTI-style poses (N, 3, 4) given on-disk sequence layout."""

    name: str

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray: ...
