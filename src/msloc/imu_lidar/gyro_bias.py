"""Gyroscope-bias proxy utilities for DA-OGF routing.

The project does not yet run a full inertial preintegration backend.  This
module therefore estimates a lightweight bias proxy from the persistent
rotation innovation between the OXTS/IMU prior and the KISS-ICP LiDAR branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from .rotation import matrix_to_rotvec, rotvec_to_matrix


@dataclass(frozen=True)
class GyroBiasEstimate:
    """Rolling estimate of persistent gyro-rate innovation."""

    bias_rad_s: np.ndarray
    score_rad_s: float
    innovation_rad: np.ndarray


@dataclass
class GyroBiasState:
    """Small online state for correcting persistent gyro-rate innovation.

    This is intentionally lighter than a full inertial preintegration state:
    it tracks only the rate vector that rotates the navigation increment toward
    the KISS-ICP rotation increment.
    """

    bias_rad_s: np.ndarray | None = None
    update_gain: float = 0.2

    def update(self, measurement_rad_s: np.ndarray) -> np.ndarray:
        measurement = np.asarray(measurement_rad_s, dtype=np.float64).reshape(3)
        gain = float(np.clip(self.update_gain, 0.0, 1.0))
        if self.bias_rad_s is None:
            self.bias_rad_s = measurement.copy()
        else:
            self.bias_rad_s = (1.0 - gain) * self.bias_rad_s + gain * measurement
        return self.bias_rad_s

    def correct_rotation(self, R_nav: np.ndarray, dt: float, *, min_dt: float = 1e-3) -> np.ndarray:
        if self.bias_rad_s is None:
            return np.asarray(R_nav, dtype=np.float64)
        return np.asarray(R_nav, dtype=np.float64) @ rotvec_to_matrix(self.bias_rad_s * max(float(dt), min_dt))


def rotation_innovation_rate(
    R_nav: np.ndarray,
    R_lidar: np.ndarray,
    dt: float,
    *,
    min_dt: float = 1e-3,
) -> np.ndarray:
    """Return the LiDAR-vs-navigation rotation innovation as rad/s."""
    R_err = np.asarray(R_nav, dtype=np.float64).T @ np.asarray(R_lidar, dtype=np.float64)
    return matrix_to_rotvec(R_err) / max(float(dt), min_dt)


def rolling_gyro_bias_estimates(
    R_nav_list: Sequence[np.ndarray],
    R_lidar_list: Sequence[np.ndarray],
    dt_list: Sequence[float],
    *,
    window: int = 20,
) -> list[GyroBiasEstimate]:
    """Estimate persistent gyro-rate disagreement with a rolling mean.

    A constant gyro bias produces a coherent signed innovation over a short
    window, while ordinary scan-to-scan noise tends to average out.  The score
    is the norm of the rolling mean in rad/s.
    """
    if window <= 0:
        raise ValueError("gyro bias rolling window must be positive")
    n = min(len(R_nav_list), len(R_lidar_list), len(dt_list))
    innovations = [
        rotation_innovation_rate(R_nav_list[i], R_lidar_list[i], float(dt_list[i]))
        for i in range(n)
    ]
    estimates: list[GyroBiasEstimate] = []
    for i, innovation in enumerate(innovations):
        start = max(0, i - window + 1)
        bias = np.mean(innovations[start : i + 1], axis=0)
        estimates.append(
            GyroBiasEstimate(
                bias_rad_s=np.asarray(bias, dtype=np.float64),
                score_rad_s=float(np.linalg.norm(bias)),
                innovation_rad=np.asarray(innovation, dtype=np.float64),
            )
        )
    return estimates
