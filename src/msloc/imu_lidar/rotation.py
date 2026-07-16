"""Small NumPy rotation helpers used to keep core tests independent of SciPy."""

from __future__ import annotations

import numpy as np


def hat_so3(phi: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix for a 3-vector."""
    x, y, z = np.asarray(phi, dtype=np.float64).reshape(3)
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rotvec_to_matrix(phi: np.ndarray) -> np.ndarray:
    """Convert an axis-angle rotation vector to a rotation matrix."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(phi))
    K = hat_so3(phi)
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64) + K
    A = np.sin(theta) / theta
    B = (1.0 - np.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + A * K + B * (K @ K)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to an axis-angle rotation vector."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos_theta = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    vee = np.asarray(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    if theta < 1e-12:
        return 0.5 * vee
    if np.pi - theta < 1e-6:
        axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) * 0.5)
        axis[0] = np.copysign(axis[0], R[2, 1] - R[1, 2])
        axis[1] = np.copysign(axis[1], R[0, 2] - R[2, 0])
        axis[2] = np.copysign(axis[2], R[1, 0] - R[0, 1])
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            axis = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            axis = axis / norm
        return theta * axis
    return theta / (2.0 * np.sin(theta)) * vee


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a quaternion in ``[x, y, z, w]`` order to a rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
