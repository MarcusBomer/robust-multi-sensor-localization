"""Error-state EKF on SE(3) for IMU + LiDAR ICP fusion.

State: T_WI ∈ SE(3), the world-from-IMU transformation.
Process: IMU preintegration gives predicted delta T_imu.
Measurement: ICP scan matching gives observed delta T_icp.

Innovation:  ξ = log(T_imu⁻¹ ∘ T_icp)  (difference between IMU and ICP deltas)
Correction:  T ← T ∘ exp(K·ξ)

Reference: Barfoot, "State Estimation for Robotics", Ch. 7.
"""
from __future__ import annotations

import numpy as np

from msloc.imu_lidar.se3_lie import (
    adjoint_se3, compose_se3, exp_se3, from_Rt, inv_se3, log_se3,
)


class SE3EKF:
    """EKF tracking a pose T ∈ SE(3) with 6×6 covariance in the Lie algebra.

    The state evolves via right-multiplied body-frame deltas:
        T_{k+1} = T_k ∘ T_delta

    Parameters
    ----------
    vel_std, gyro_std : IMU integration noise (per √Hz), used to build process Q.
    t_base, t_scale : Measurement translation noise: σ_t = t_base + t_scale × rmse.
    r_base, r_scale : Measurement rotation noise: σ_r = r_base + r_scale × rmse.
    """

    def __init__(self,
                 initial_pose: np.ndarray | None = None,
                 initial_cov: np.ndarray | None = None,
                 *,
                 vel_std: float = 0.1,
                 gyro_std: float = 0.005,
                 t_base: float = 0.3,
                 r_base: float = 0.05,
                 t_scale: float = 0.8,
                 r_scale: float = 0.15,
                 max_gain: float = 0.5,
                 ):
        self.T = (np.eye(4, dtype=np.float64) if initial_pose is None
                  else initial_pose.copy())
        self.Sigma = (np.eye(6, dtype=np.float64) * 1e-6
                      if initial_cov is None else initial_cov.copy())

        # Noise parameters
        self.vel_std = vel_std
        self.gyro_std = gyro_std
        self.t_base = t_base
        self.r_base = r_base
        self.t_scale = t_scale
        self.r_scale = r_scale
        self.max_gain = max_gain

        # Internal: last IMU delta stored during predict() for innovation in update()
        self._last_T_imu: np.ndarray | None = None

    # ------------------------------------------------------------------
    def predict(self, T_imu: np.ndarray, dt: float = 0.1, *, process_scale: float = 1.0) -> None:
        """Propagate state and covariance with IMU delta.

        T_{k+1|k} = T_{k|k} ∘ T_imu
        Σ = Ad_{T_imu⁻¹} · Σ · Ad_{T_imu⁻¹}ᵀ + Q(dt)
        """
        self._last_T_imu = T_imu.copy()

        T_inv = inv_se3(T_imu)
        Ad_inv = adjoint_se3(T_inv)

        self.T = compose_se3(self.T, T_imu)

        # Process noise Q: integrated velocity / gyro noise
        Q = np.zeros((6, 6), dtype=np.float64)
        Q[:3, :3] = np.eye(3) * (self.vel_std ** 2 * dt ** 2 * process_scale)
        Q[3:6, 3:6] = np.eye(3) * (self.gyro_std ** 2 * dt ** 2 * process_scale)

        self.Sigma = Ad_inv @ self.Sigma @ Ad_inv.T + Q

    # ------------------------------------------------------------------
    def update(self, T_icp: np.ndarray, icp_rmse: float = 0.0, *, measurement_scale: float = 1.0) -> None:
        """Correct state using ICP measurement delta.

        Innovation:  ξ = log(T_imu⁻¹ ∘ T_icp) ∈ ℝ⁶
        Measurement noise adapts to ICP RMSE AND IMU-ICP agreement.
        Kalman gain is clamped to max_gain to prevent over-trusting ICP
        (analogous to max_alpha in analytical fusion).
        """
        if self._last_T_imu is None:
            return

        # Innovation
        T_diff = compose_se3(inv_se3(self._last_T_imu), T_icp)
        xi = log_se3(T_diff)

        # Adaptive measurement noise from ICP RMSE
        sigma_t = self.t_base + self.t_scale * icp_rmse
        sigma_r = self.r_base + self.r_scale * icp_rmse

        # IMU-ICP agreement penalty: if they disagree a lot, inflate measurement noise
        t_imu = self._last_T_imu[:3, 3]
        t_icp = T_icp[:3, 3]
        ti_norm = float(np.linalg.norm(t_imu))
        disagreement = float(np.linalg.norm(t_icp - t_imu))
        max_disp = max(ti_norm, 0.01)
        agreement = 1.0 - np.clip(disagreement / max_disp, 0.0, 1.0)
        # Inflate noise when agreement is poor (1/agreement factor)
        inflation = 1.0 / max(agreement, 0.05)  # cap inflation at 20x
        sigma_t *= inflation
        sigma_r *= inflation

        R = np.diag([sigma_t**2] * 3 + [sigma_r**2] * 3).astype(np.float64)
        R *= float(measurement_scale)

        # Kalman gain
        H = np.eye(6, dtype=np.float64)
        S = H @ self.Sigma @ H.T + R
        K = self.Sigma @ H.T @ np.linalg.solve(S, np.eye(6)).T  # K = Σ Hᵀ S⁻¹

        # Clamp Kalman gain (per-element, analogous to max_alpha in analytical fusion)
        K = np.clip(K, -self.max_gain, self.max_gain)

        # Correction in tangent space
        delta = K @ xi

        # Apply to state (right-multiply)
        self.T = compose_se3(self.T, exp_se3(delta))

        # Joseph-form covariance update
        I_KH = np.eye(6) - K @ H
        self.Sigma = I_KH @ self.Sigma @ I_KH.T + K @ R @ K.T
        self.Sigma = I_KH @ self.Sigma @ I_KH.T + K @ R @ K.T

    # ------------------------------------------------------------------
    def get_pose(self) -> np.ndarray:
        return self.T.copy()

    def get_covariance(self) -> np.ndarray:
        return self.Sigma.copy()


def run_ekf_fusion(
    imu_deltas: list[tuple[np.ndarray, np.ndarray]],
    icp_deltas: list[tuple[np.ndarray, np.ndarray]],
    icp_rmse_list: list[float],
    dt_list: list[float],
    *,
    T_init: np.ndarray | None = None,
    **ekf_kw,
) -> tuple[list[np.ndarray], SE3EKF]:
    """Convenience: run EKF fusion over a full sequence.

    Returns
    -------
    poses : list of (4,4) SE(3) matrices in IMU frame, length = n_deltas + 1.
    ekf : Final EKF object (contains gains, covariances).
    """
    n = min(len(imu_deltas), len(icp_deltas), len(icp_rmse_list), len(dt_list))
    ekf = SE3EKF(initial_pose=T_init, **ekf_kw)
    poses = [ekf.get_pose()]

    for i in range(n):
        R_imu, t_imu = imu_deltas[i]
        R_icp, t_icp = icp_deltas[i]
        dt = dt_list[i]
        rmse = icp_rmse_list[i]

        T_imu = from_Rt(R_imu, t_imu)
        T_icp = from_Rt(R_icp, t_icp)

        ekf.predict(T_imu, dt=dt)
        ekf.update(T_icp, icp_rmse=rmse)

        poses.append(ekf.get_pose())

    return poses, ekf
