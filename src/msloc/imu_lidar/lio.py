"""Course-scale LiDAR–inertial odometry (scan-to-scan ICP + wheel-frame gyro integration)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.ekf import SE3EKF, from_Rt as _from_Rt
from msloc.imu_lidar.icp import icp_point_to_point, icp_point_to_plane
from msloc.imu_lidar.mlp import TinyFusionMLP, analytical_fusion_alpha, blend_SE3, default_fusion_mlp, fusion_features
from msloc.imu_lidar.oxts import OxtsPacket, load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib


def _SE3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _imu_delta_vel_frame(ox: OxtsPacket, dt: float, *,
                         degradation=None,
                         t_elapsed: float = 0.0,
                         rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Approximate relative motion in the vehicle (forward-left-up) frame."""
    if dt <= 1e-9:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    w = np.asarray([ox.wf, ox.wl, ox.wu], dtype=np.float64)
    v = np.asarray([ox.vf, ox.vl, ox.vu], dtype=np.float64)
    if degradation is not None:
        from msloc.imu_lidar.degradation import apply_degradation
        _rng = rng if rng is not None else np.random.default_rng(0)
        v, w = apply_degradation(v, w, degradation, t_elapsed, _rng)
    r_delta = rotvec_to_matrix(w * dt)
    t_delta = v * dt
    return r_delta, t_delta


def _adjoint(T_rel: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
    """Express relative transform T_rel from frame B in frame A.

    T_ab maps B → A.  Returns T_ab @ T_rel @ inv(T_ab).
    """
    return T_ab @ T_rel @ np.linalg.inv(T_ab)


def _sync_paths(sync_dir: Path) -> list[Path]:
    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    if not vdir.is_dir():
        msg = f"No velodyne_points/data or velodyne/data under {sync_dir}."
        raise FileNotFoundError(msg)
    bins = sorted(vdir.glob("*.bin"))
    if not bins:
        msg = f"No Velodyne `.bin` scans in {vdir}."
        raise FileNotFoundError(msg)
    return bins


# Default LiDAR-to-IMU extrinsics (Velodyne HDL-64E relative to OXTS RT3003).
# Translation in vehicle FLU frame (forward-left-up in metres).
_DEFAULT_IMU_TO_VELO_TX = 0.81
_DEFAULT_IMU_TO_VELO_TY = 0.32
_DEFAULT_IMU_TO_VELO_TZ = 1.73


def _load_T_imu_velo(cfg: dict[str, Any] | None) -> np.ndarray:
    """Build the 4×4 homogeneous matrix T_IV (IMU → Velodyne)."""
    sec = cfg.get("imu_lidar", {}) if cfg else {}
    tx = float(sec.get("imu_to_velo_tx", _DEFAULT_IMU_TO_VELO_TX))
    ty = float(sec.get("imu_to_velo_ty", _DEFAULT_IMU_TO_VELO_TY))
    tz = float(sec.get("imu_to_velo_tz", _DEFAULT_IMU_TO_VELO_TZ))
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = tx
    T[1, 3] = ty
    T[2, 3] = tz
    return T


def run_imu_lidar_odometry(
    *,
    sync_dir: Path,
    calib_path: Path,
    num_frames: int,
    cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
    fusion_mlp: TinyFusionMLP | None = None,
    use_mlp_fusion: bool = False,
    use_analytical_fusion: bool = False,
    use_ekf_fusion: bool = False,
    use_imu_only: bool = False,
    forward_torch: bool = False,
    use_pt2plane: bool = False,
) -> np.ndarray:
    """Estimate ``(N, 3, 4)`` KITTI poses (world from camera).

    Poses are tracked in the **IMU/vehicle frame** and converted to the
    KITTI camera frame at output time via the full extrinsics chain
    ``T_WC = T_WI @ T_VI @ T_CV``.
    """
    sec = cfg.get("imu_lidar") or {}
    max_pts = int(sec.get("max_points_per_cloud", 4096))
    icp_iters = int(sec.get("icp_iterations", 8))
    z_clip = float(sec.get("z_clip_m", 2.5))
    seed = int(sec.get("seed", 0))
    rmse_low = float(sec.get("analytical_rmse_low", 0.3))
    rmse_high = float(sec.get("analytical_rmse_high", 1.5))
    max_alpha = float(sec.get("fusion_max_alpha", 0.5))
    voxel_size = float(sec.get("voxel_size_m", 0.0))
    tr_override = sec.get("tr_velo_cam")
    tr_arr = np.asarray(tr_override, dtype=np.float64).reshape(3, 4) if tr_override is not None else None

    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib, tr_arr)    # Velodyne → Camera
    T_CV = np.linalg.inv(T_VC)               # Camera → Velodyne
    T_IV = _load_T_imu_velo(cfg)             # IMU → Velodyne
    T_VI = np.linalg.inv(T_IV)               # Velodyne → IMU

    bins = _sync_paths(Path(sync_dir))
    _, ox_packets = load_oxts_sequence(sync_dir)
    t_series = load_oxts_timestamps_seconds(sync_dir)

    cfg_cap = sec.get("max_frames")
    if cfg_cap is not None:
        num_frames = min(num_frames, int(cfg_cap))

    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], num_frames)
    if n_avail < 2:
        msg = f"Need ≥2 synchronized frames, got {n_avail}."
        raise ValueError(msg)

    # EKF noise parameters
    ekf_vel_std = float(sec.get("ekf_vel_std", 0.1))
    ekf_gyro_std = float(sec.get("ekf_gyro_std", 0.005))
    ekf_t_base = float(sec.get("ekf_t_base", 0.3))
    ekf_r_base = float(sec.get("ekf_r_base", 0.05))
    ekf_t_scale = float(sec.get("ekf_t_scale", 0.8))
    ekf_r_scale = float(sec.get("ekf_r_scale", 0.15))
    ekf_max_gain = float(sec.get("ekf_max_gain", 0.5))

    gen = rng if rng is not None else np.random.default_rng(seed)

    if use_mlp_fusion and fusion_mlp is None:
        fusion_mlp = default_fusion_mlp(seed=seed + 11, in_dim=6, hidden=int(sec.get("mlp_hidden", 16)))

    if use_ekf_fusion:
        ekf = SE3EKF(
            vel_std=ekf_vel_std, gyro_std=ekf_gyro_std,
            t_base=ekf_t_base, r_base=ekf_r_base,
            t_scale=ekf_t_scale, r_scale=ekf_r_scale,
            max_gain=ekf_max_gain,
        )

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if z_clip > 0:
            mask = np.abs(xyz[:, 2]) < z_clip
            xyz = xyz[mask]
        if voxel_size > 0:
            return voxel_downsample(xyz, voxel_size, rng=gen)
        return random_downsample(xyz, max_pts, rng=gen)

    # Track poses in IMU/vehicle frame
    T_WI_list: list[np.ndarray] = [np.eye(4, dtype=np.float64)]

    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        R_imu, t_imu = _imu_delta_vel_frame(ox0, dt)
        T_rel_imu = _SE3(R_imu, t_imu)  # IMU frame: IMU_{i+1} → IMU_i

        if not use_imu_only:
            src = scan_xyz(bins[i + 1])
            tgt = scan_xyz(bins[i])
            # Convert IMU delta to Velodyne frame for ICP initialization
            T_rel_velo_init = _adjoint(T_rel_imu, T_IV)
            if use_pt2plane:
                R_icp, t_icp, rmse = icp_point_to_plane(
                    src, tgt,
                    R_init=T_rel_velo_init[:3, :3],
                    t_init=T_rel_velo_init[:3, 3],
                    max_iterations=icp_iters,
                    normal_k=int(sec.get("icp_normal_k", 10)),
                )
            else:
                R_icp, t_icp, rmse = icp_point_to_point(
                    src, tgt,
                    R_init=T_rel_velo_init[:3, :3],
                    t_init=T_rel_velo_init[:3, 3],
                    max_iterations=icp_iters,
                )
            # Convert ICP result back to IMU frame
            T_rel_icp_velo = _SE3(R_icp, t_icp)
            T_rel_icp = _adjoint(T_rel_icp_velo, T_VI)
            R_icp_i = T_rel_icp[:3, :3]
            t_icp_i = T_rel_icp[:3, 3]

        if use_imu_only:
            R_use, t_use = R_imu, t_imu
        elif use_ekf_fusion:
            # EKF: predict with IMU, update with ICP
            ekf.predict(_from_Rt(R_imu, t_imu), dt=dt)
            ekf.update(_from_Rt(R_icp_i, t_icp_i), icp_rmse=rmse)
            T_WI_list.append(ekf.get_pose())
            continue  # pose already appended, skip the shared chaining below
        elif use_analytical_fusion:
            alpha = analytical_fusion_alpha(rmse, rmse_low=rmse_low, rmse_high=rmse_high,
                                             t_imu=t_imu, t_icp=t_icp_i)
            alpha = min(alpha, max_alpha)
            R_use, t_use = blend_SE3(R_imu=R_imu, t_imu=t_imu,
                                     R_icp=R_icp_i, t_icp=t_icp_i, alpha=alpha)
        elif use_mlp_fusion and fusion_mlp is not None:
            feats = fusion_features(
                t_imu=t_imu, t_icp=t_icp_i, icp_rmse=rmse,
                gyro_norm=float(np.linalg.norm([ox0.wf, ox0.wl, ox0.wu])),
                vel_norm=float(np.linalg.norm([ox0.vf, ox0.vl, ox0.vu])),
                dt=dt,
            )
            if forward_torch:
                alpha = fusion_mlp.forward_torch(feats)
            else:
                alpha = fusion_mlp.forward_numpy(feats)
            R_use, t_use = blend_SE3(R_imu=R_imu, t_imu=t_imu,
                                     R_icp=R_icp_i, t_icp=t_icp_i, alpha=alpha)
        else:
            R_use, t_use = R_icp_i, t_icp_i

        T_rel = _SE3(R_use, t_use)
        T_WI_list.append(T_WI_list[-1] @ T_rel)

    # Convert from IMU frame to KITTI camera frame:
    #   T_WC = T_WI @ T_IV @ T_CV   (World←IMU @ IMU←Velo @ Velo←Camera)
    #        = T_WI @ T_IV @ inv(T_VC)
    T_IC = T_IV @ T_CV  # Camera → IMU
    out = np.zeros((len(T_WI_list), 3, 4), dtype=np.float64)
    for i, T_WI in enumerate(T_WI_list):
        T_WC = T_WI @ T_IC
        out[i, :, :] = T_WC[:3, :4]
    return out
