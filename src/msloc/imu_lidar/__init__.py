"""KITTI-oriented IMU + Velodyne helpers and lightweight LIO-style odometry."""

from __future__ import annotations

from msloc.imu_lidar.downsample import random_downsample
from msloc.imu_lidar.oxts import OxtsPacket, load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.transforms import default_tr_velo_cam_kitti, velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin

__all__ = [
    "OxtsPacket",
    "default_tr_velo_cam_kitti",
    "icp_point_to_point",
    "load_oxts_sequence",
    "load_oxts_timestamps_seconds",
    "load_velodyne_bin",
    "random_downsample",
    "run_imu_lidar_odometry",
    "velo_to_cam_SE3",
]


def __getattr__(name: str):
    """Load heavy ICP/LIO helpers lazily so metadata tools stay lightweight."""
    if name == "icp_point_to_point":
        from msloc.imu_lidar.icp import icp_point_to_point

        return icp_point_to_point
    if name == "run_imu_lidar_odometry":
        from msloc.imu_lidar.lio import run_imu_lidar_odometry

        return run_imu_lidar_odometry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
