"""Sensor degradation simulation for OXTS/GPS-IMU and LiDAR signals.

Models low-cost IMU characteristics by degrading OXTS velocity and angular-rate
measurements before they are used for motion-prior computation.  It also
provides lightweight LiDAR point-cloud degradation operators for controlled
rain/fog sparsity and geometry-degeneration studies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DegradationConfig:
    """Degradation parameters applied per-axis to OXTS signals.

    All fields default to zero (clean signal).  A frozen dataclass so it is
    hashable and cache-key-safe.

    Attributes:
        vel_noise_std: Gaussian noise std per velocity axis (m/s).  Added to
            (vf, vl, vu) before delta computation.
        gyro_bias: Constant bias added to each angular-rate axis (rad/s).
        gps_dropout_interval: Period of dropout cycle (s).  0 = never drop.
        gps_dropout_duration: Duration within each cycle where velocity is
            zeroed (s).  Only active when *gps_dropout_interval* > 0.
    """

    vel_noise_std: float = 0.0
    gyro_bias: float = 0.0
    gps_dropout_interval: float = 0.0
    gps_dropout_duration: float = 0.0

    def __repr__(self) -> str:
        parts: list[str] = []
        if self.vel_noise_std > 0:
            parts.append(f"vn{self.vel_noise_std:.3f}")
        if self.gyro_bias > 0:
            parts.append(f"gb{self.gyro_bias:.3f}")
        if self.gps_dropout_interval > 0 and self.gps_dropout_duration > 0:
            parts.append(f"gps{self.gps_dropout_interval:.0f}s{self.gps_dropout_duration:.0f}s")
        return "_".join(parts) if parts else "clean"


@dataclass(frozen=True)
class LidarDegradationConfig:
    """Controlled LiDAR degradation parameters.

    Attributes:
        random_dropout_ratio: Fraction of points removed at random. This
            approximates rain/fog return loss or partial field degradation.
        range_noise_std: Radial Gaussian range noise in metres.
        planar_z_std: If non-negative, collapse points toward a horizontal
            plane with this vertical standard deviation. This approximates
            large-plane or weak-vertical-structure geometric degeneracy.
        lateral_scale: Scale around the median lateral coordinate. Values below
            one reduce lateral parallax and approximate corridor-like geometry.
    """

    random_dropout_ratio: float = 0.0
    range_noise_std: float = 0.0
    planar_z_std: float = -1.0
    lateral_scale: float = 1.0

    def __repr__(self) -> str:
        parts: list[str] = []
        if self.random_dropout_ratio > 0:
            parts.append(f"ldrop{self.random_dropout_ratio:.2f}")
        if self.range_noise_std > 0:
            parts.append(f"lrn{self.range_noise_std:.3f}")
        if self.planar_z_std >= 0:
            parts.append(f"plane{self.planar_z_std:.3f}")
        if self.lateral_scale != 1.0:
            parts.append(f"lat{self.lateral_scale:.2f}")
        return "_".join(parts) if parts else "clean_lidar"


def apply_degradation(
    v: np.ndarray,
    w: np.ndarray,
    cfg: DegradationConfig,
    t_elapsed: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply sensor degradation to velocity and angular-rate arrays.

    Parameters:
        v: Velocity vector (3,) in FLU frame [vf, vl, vu].
        w: Angular-rate vector (3,) in FLU frame [wf, wl, wu].
        cfg: Degradation parameters.
        t_elapsed: Elapsed time since sequence start (seconds), used for
            GPS-dropout gating.
        rng: Seeded NumPy random generator for reproducible noise.

    Returns:
        (v_deg, w_deg) — degraded copies; originals are not mutated.
    """
    v_out = v.astype(np.float64, copy=True)
    w_out = w.astype(np.float64, copy=True)

    if cfg.vel_noise_std > 0:
        v_out += rng.normal(0.0, cfg.vel_noise_std, size=v.shape)

    if cfg.gyro_bias > 0:
        w_out += cfg.gyro_bias

    if cfg.gps_dropout_interval > 0 and cfg.gps_dropout_duration > 0:
        phase = t_elapsed % cfg.gps_dropout_interval
        if phase < cfg.gps_dropout_duration:
            v_out[:] = 0.0

    return v_out, w_out


def apply_lidar_degradation(
    points: np.ndarray,
    cfg: LidarDegradationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply controlled LiDAR degradation to an ``(N, 3+)`` point cloud.

    The function is deterministic for a fixed ``rng`` state and never mutates
    the input array. Extra channels such as intensity are preserved.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("points must have shape (N, 3+) for LiDAR degradation")
    if not 0.0 <= cfg.random_dropout_ratio < 1.0:
        raise ValueError("random_dropout_ratio must be in [0, 1)")
    if cfg.range_noise_std < 0:
        raise ValueError("range_noise_std must be non-negative")
    if cfg.lateral_scale < 0:
        raise ValueError("lateral_scale must be non-negative")

    out = pts.copy()
    n_points = out.shape[0]
    if n_points == 0:
        return out

    if cfg.random_dropout_ratio > 0:
        keep = rng.random(n_points) >= cfg.random_dropout_ratio
        if not np.any(keep):
            keep[int(rng.integers(0, n_points))] = True
        out = out[keep].copy()

    if cfg.range_noise_std > 0 and out.shape[0] > 0:
        xyz = out[:, :3]
        norms = np.linalg.norm(xyz, axis=1)
        valid = norms > 1e-9
        radial = np.zeros_like(xyz)
        radial[valid] = xyz[valid] / norms[valid, None]
        out[:, :3] = xyz + radial * rng.normal(0.0, cfg.range_noise_std, size=(out.shape[0], 1))

    if cfg.planar_z_std >= 0 and out.shape[0] > 0:
        z0 = float(np.median(out[:, 2]))
        out[:, 2] = z0 + rng.normal(0.0, cfg.planar_z_std, size=out.shape[0])

    if cfg.lateral_scale != 1.0 and out.shape[0] > 0:
        y0 = float(np.median(out[:, 1]))
        out[:, 1] = y0 + (out[:, 1] - y0) * cfg.lateral_scale

    return out
