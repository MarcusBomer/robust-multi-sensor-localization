"""Built-in trivial estimators for pipeline smoke tests."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import numpy as np

from msloc.estimator import SequencePaths
from msloc.imu_lidar.lio import run_imu_lidar_odometry
from msloc.io.poses import load_kitti_poses_txt, translation_vectors
from msloc.vo.stereo_vo import KittiStereoOrbVO


def identity_poses(n: int) -> np.ndarray:
    eye34 = np.zeros((n, 3, 4), dtype=np.float64)
    eye34[:, 0, 0] = 1.0
    eye34[:, 1, 1] = 1.0
    eye34[:, 2, 2] = 1.0
    return eye34


class IdentityBaseline:
    name = "identity"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        gt_path = paths.ground_truth
        if gt_path is None or not gt_path.is_file():
            msg = "Identity baseline needs ground_truth in SequencePaths to match length."
            raise FileNotFoundError(msg)
        n = load_kitti_poses_txt(gt_path).shape[0]
        return identity_poses(n)


class ConstantVelocityFromGTBaseline:
    name = "constant_velocity_gt"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        from msloc.io.timestamps import load_kitti_times

        if paths.ground_truth is None or not paths.ground_truth.is_file():
            msg = "constant_velocity_gt requires ground_truth."
            raise FileNotFoundError(msg)
        gt = load_kitti_poses_txt(paths.ground_truth)
        times = load_kitti_times(paths.times)
        if gt.shape[0] != times.shape[0]:
            msg = f"GT ({gt.shape[0]}) and times ({times.shape[0]}) length mismatch."
            raise ValueError(msg)
        t0, t1 = times[0], times[1]
        dt = float(t1 - t0) if abs(t1 - t0) > 1e-9 else 1.0
        p = translation_vectors(gt)
        v = (p[1] - p[0]) / dt
        p0 = p[0]
        out = np.zeros_like(gt)
        r0 = gt[0, :, :3]
        for i in range(gt.shape[0]):
            out[i, :, :3] = r0
            out[i, :, 3] = p0 + v * float(times[i] - times[0])
        return out


class StereoVisualOdometryZeroStub:
    """Loads the first stereo pair (if globs resolve) then returns a zero-motion trajectory."""

    name = "stereo_zero"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        if not paths.ground_truth or not paths.ground_truth.is_file():
            msg = "stereo_zero needs ground_truth for trajectory length."
            raise FileNotFoundError(msg)
        n = load_kitti_poses_txt(paths.ground_truth).shape[0]
        root = paths.data_root
        left_glob = cfg.get("sequence", {}).get("image_left_glob")
        right_glob = cfg.get("sequence", {}).get("image_right_glob")
        if left_glob and right_glob:
            left = sorted(glob.glob(str(root / left_glob)))
            right = sorted(glob.glob(str(root / right_glob)))
            if len(left) >= 2 and len(right) >= 2:
                _ = Path(left[0]).read_bytes()[:16]
                _ = Path(right[0]).read_bytes()[:16]
            elif len(left) == 0 or len(right) == 0:
                # Allow smoke tests without image payloads in the workspace.
                return identity_poses(n)
            else:
                msg = f"Expected at least 2 stereo frames via globs, got L={len(left)} R={len(right)}."
                raise FileNotFoundError(msg)
        return identity_poses(n)


class ImuLidarIcpBaseline:
    """Scan-to-scan Velodyne ICP with gyro/velocity motion priors (course-scale LIO)."""

    name = "imu_lidar_icp"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        if paths.ground_truth is None or not paths.ground_truth.is_file():
            msg = "imu_lidar_icp requires ground_truth for trajectory length."
            raise FileNotFoundError(msg)
        if paths.raw_sync_dir is None or not paths.raw_sync_dir.is_dir():
            msg = "imu_lidar_icp requires raw_data.sync_dir with oxts + velodyne_points."
            raise FileNotFoundError(msg)
        n_gt = load_kitti_poses_txt(paths.ground_truth).shape[0]
        return run_imu_lidar_odometry(
            sync_dir=paths.raw_sync_dir,
            calib_path=paths.calib,
            num_frames=n_gt,
            cfg=cfg,
            use_mlp_fusion=False,
        )


class ImuLidarMlpFusionBaseline:
    """Same backbone as ``imu_lidar_icp`` but blends IMU vs ICP increments using a tiny MLP.

    Set ``imu_lidar.mlp_weights_path`` in the YAML config to load trained weights,
    otherwise falls back to deterministic random weights.
    """

    name = "imu_lidar_mlp"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        if paths.ground_truth is None or not paths.ground_truth.is_file():
            msg = "imu_lidar_mlp requires ground_truth for trajectory length."
            raise FileNotFoundError(msg)
        if paths.raw_sync_dir is None or not paths.raw_sync_dir.is_dir():
            msg = "imu_lidar_mlp requires raw_data.sync_dir with oxts + velodyne_points."
            raise FileNotFoundError(msg)
        sec = cfg.get("imu_lidar") or {}
        forward_torch = bool(sec.get("forward_torch", False))
        fusion_mlp = None
        weights_path = sec.get("mlp_weights_path")
        if weights_path:
            from msloc.imu_lidar.train_fusion import load_mlp_npz
            from msloc.config import resolve_path

            fusion_mlp = load_mlp_npz(resolve_path(paths.data_root, str(weights_path)))
        n_gt = load_kitti_poses_txt(paths.ground_truth).shape[0]
        return run_imu_lidar_odometry(
            sync_dir=paths.raw_sync_dir,
            calib_path=paths.calib,
            num_frames=n_gt,
            cfg=cfg,
            use_mlp_fusion=True,
            forward_torch=forward_torch,
            fusion_mlp=fusion_mlp,
        )


class ImuLidarAnalyticalFusionBaseline:
    """Same backbone as ``imu_lidar_icp`` but blends IMU/ICP via ICP quality heuristic."""

    name = "imu_lidar_analytical"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        if paths.ground_truth is None or not paths.ground_truth.is_file():
            msg = "imu_lidar_analytical requires ground_truth for trajectory length."
            raise FileNotFoundError(msg)
        if paths.raw_sync_dir is None or not paths.raw_sync_dir.is_dir():
            msg = "imu_lidar_analytical requires raw_data.sync_dir with oxts + velodyne_points."
            raise FileNotFoundError(msg)
        n_gt = load_kitti_poses_txt(paths.ground_truth).shape[0]
        return run_imu_lidar_odometry(
            sync_dir=paths.raw_sync_dir,
            calib_path=paths.calib,
            num_frames=n_gt,
            cfg=cfg,
            use_analytical_fusion=True,
        )


class ImuOnlyBaseline:
    """IMU dead-reckoning only (gyro + velocity integration, no LiDAR correction)."""

    name = "imu_only"

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        if paths.ground_truth is None or not paths.ground_truth.is_file():
            msg = "imu_only requires ground_truth for trajectory length."
            raise FileNotFoundError(msg)
        if paths.raw_sync_dir is None or not paths.raw_sync_dir.is_dir():
            msg = "imu_only requires raw_data.sync_dir with oxts + velodyne_points."
            raise FileNotFoundError(msg)
        n_gt = load_kitti_poses_txt(paths.ground_truth).shape[0]
        return run_imu_lidar_odometry(
            sync_dir=paths.raw_sync_dir,
            calib_path=paths.calib,
            num_frames=n_gt,
            cfg=cfg,
            use_imu_only=True,
        )


BASELINES = {
    IdentityBaseline.name: IdentityBaseline(),
    ConstantVelocityFromGTBaseline.name: ConstantVelocityFromGTBaseline(),
    StereoVisualOdometryZeroStub.name: StereoVisualOdometryZeroStub(),
    ImuOnlyBaseline.name: ImuOnlyBaseline(),
    ImuLidarIcpBaseline.name: ImuLidarIcpBaseline(),
    ImuLidarMlpFusionBaseline.name: ImuLidarMlpFusionBaseline(),
    "stereo_vo_orb": KittiStereoOrbVO("stereo_vo_orb", use_yolo_mask=False),
    "stereo_vo_orb_yolo": KittiStereoOrbVO("stereo_vo_orb_yolo", use_yolo_mask=True),
    ImuLidarAnalyticalFusionBaseline.name: ImuLidarAnalyticalFusionBaseline(),
}
