"""Extrinsics helpers for Velodyne ↔ camera (KITTI)."""

from __future__ import annotations

import numpy as np

from msloc.io.calib import KittiCalib

# Widely cited default from the KITTI calibration toolchain when sequence-specific
# ``Tr_velo_cam`` is absent from odometry-style ``calib.txt``.
DEFAULT_TR_VELO_CAM_34 = np.array(
    [
        [7.533745e-03, -9.999714e-01, -6.166020e-04, -4.069766e-03],
        [1.480249e-02, 7.280733e-04, -9.998902e-01, -7.631619e-02],
        [9.998621e-01, 7.523790e-03, 1.480755e-02, -2.717806e-01],
    ],
    dtype=np.float64,
)


def default_tr_velo_cam_kitti() -> np.ndarray:
    """Return ``(3, 4)`` extrinsic ``Tr_velo_cam`` (velodyne → camera)."""
    return DEFAULT_TR_VELO_CAM_34.copy()


def _top34_to_SE3(m34: np.ndarray) -> np.ndarray:
    if m34.shape != (3, 4):
        msg = f"Expected (3, 4), got {m34.shape}."
        raise ValueError(msg)
    out = np.eye(4, dtype=np.float64)
    out[:3, :4] = m34
    return out


def inv_SE3(T: np.ndarray) -> np.ndarray:
    """Invert a proper rigid transform ``(4, 4)``."""
    if T.shape != (4, 4):
        msg = f"Expected (4, 4), got {T.shape}."
        raise ValueError(msg)
    return np.linalg.inv(T)


def velo_to_cam_SE3(calib: KittiCalib | None, tr_velo_cam_34: np.ndarray | None = None) -> np.ndarray:
    """Homogeneous ``X_cam = T_vc @ X_velo`` with shape ``(4, 4)``."""
    if tr_velo_cam_34 is not None:
        m34 = np.asarray(tr_velo_cam_34, dtype=np.float64)
    elif calib is not None and "Tr_velo_cam" in calib.raw_lines:
        m34 = calib.raw_lines["Tr_velo_cam"].reshape(3, 4)
    else:
        m34 = default_tr_velo_cam_kitti()
    return _top34_to_SE3(m34)


def cam_to_velo_SE3(calib: KittiCalib | None, tr_velo_cam_34: np.ndarray | None = None) -> np.ndarray:
    """Inverse of :func:`velo_to_cam_SE3` (camera → velodyne)."""
    return inv_SE3(velo_to_cam_SE3(calib, tr_velo_cam_34))
