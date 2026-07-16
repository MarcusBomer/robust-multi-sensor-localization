"""SE(3) Lie algebra utilities for EKF-based sensor fusion.

Implements exp/log maps for SE(3) and the adjoint representation,
following the conventions in Barfoot, "State Estimation for Robotics" (Ch.7).
"""
from __future__ import annotations

import numpy as np

from .rotation import hat_so3, matrix_to_rotvec, rotvec_to_matrix

def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Exponential map from so(3) to SO(3) using Rodrigues formula."""
    return rotvec_to_matrix(phi)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logarithm map from SO(3) to so(3)."""
    return matrix_to_rotvec(R)


def left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3), mapping tangent space perturbations to Lie algebra.

    J_l(φ) = sin(θ)/θ · I + (1 - sin(θ)/θ) · a·aᵀ + (1-cos(θ))/θ · [a]×
    where θ = ‖φ‖, a = φ/θ.
    """
    theta = float(np.linalg.norm(phi))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = phi / theta
    ct = np.cos(theta)
    st = np.sin(theta)
    return (st / theta) * np.eye(3) + (1.0 - st / theta) * np.outer(a, a) + ((1.0 - ct) / theta) * hat_so3(a)


def inv_left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Inverse of the left Jacobian of SO(3)."""
    theta = float(np.linalg.norm(phi))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = phi / theta
    half_theta = 0.5 * theta
    cot_half = 1.0 / np.tan(half_theta) if abs(np.tan(half_theta)) > 1e-12 else 0.0
    return (half_theta * cot_half) * np.eye(3) - 0.5 * theta * hat_so3(a) + (1.0 - half_theta * cot_half) * np.outer(a, a)


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """Exponential map from se(3) to SE(3).

    ξ = [ρ, φ] ∈ ℝ⁶ where ρ is translation part, φ is rotation part.
    Returns 4×4 homogeneous matrix.
    """
    rho = xi[:3]
    phi = xi[3:6]
    theta = float(np.linalg.norm(phi))

    if theta < 1e-12:
        R = np.eye(3, dtype=np.float64)
        t = rho.copy()
    else:
        R = exp_so3(phi)
        J = left_jacobian_so3(phi)
        t = J @ rho

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def log_se3(T: np.ndarray) -> np.ndarray:
    """Logarithm map from SE(3) to se(3).

    T ∈ ℝ⁴ˣ⁴ homogeneous matrix → ξ = [ρ, φ] ∈ ℝ⁶.
    """
    R = T[:3, :3]
    t = T[:3, 3]
    phi = log_so3(R)
    J_inv = inv_left_jacobian_so3(phi)
    rho = J_inv @ t
    return np.concatenate([rho, phi])


def adjoint_se3(T: np.ndarray) -> np.ndarray:
    """Adjoint representation of SE(3): 6×6 matrix.

    Ad_T(ξ) = [R, [t]×·R; 0, R] · ξ
    """
    R = T[:3, :3]
    t = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = R
    Ad[:3, 3:6] = hat_so3(t) @ R
    Ad[3:6, 3:6] = R
    return Ad


def compose_se3(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """Compose two SE(3) transformations: T1 ∘ T2."""
    return T1 @ T2


def inv_se3(T: np.ndarray) -> np.ndarray:
    """Invert an SE(3) transformation."""
    R = T[:3, :3]
    t = T[:3, 3]
    Tinv = np.eye(4, dtype=np.float64)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ t
    return Tinv


def from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4×4 SE(3) matrix from rotation and translation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T
