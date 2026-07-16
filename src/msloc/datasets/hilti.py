"""Hilti 2021 ROS bag adapter for external LiDAR-IMU validation."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from msloc.datasets.rosbag1 import iter_messages
from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import fusion_features
from msloc.imu_lidar.rotation import matrix_to_rotvec, quat_xyzw_to_matrix


@dataclass(frozen=True)
class RosHeader:
    stamp: float
    frame_id: str


@dataclass(frozen=True)
class PoseSample:
    stamp: float
    frame_id: str
    position: np.ndarray
    quaternion_xyzw: np.ndarray


@dataclass(frozen=True)
class PointCloudSample:
    stamp: float
    frame_id: str
    xyz: np.ndarray


HILTI_TOPICS = {
    "points": "/os_cloud_node/points",
    "ground_truth": "/vicon/phasma",
}


def _u32(raw: bytes, offset: int) -> tuple[int, int]:
    return struct.unpack_from("<I", raw, offset)[0], offset + 4


def _string(raw: bytes, offset: int) -> tuple[str, int]:
    length, offset = _u32(raw, offset)
    return raw[offset : offset + length].decode("utf-8", "replace"), offset + length


def _std_header(raw: bytes, offset: int = 0) -> tuple[RosHeader, int]:
    _seq, offset = _u32(raw, offset)
    sec, offset = _u32(raw, offset)
    nsec, offset = _u32(raw, offset)
    frame_id, offset = _string(raw, offset)
    return RosHeader(sec + nsec * 1e-9, frame_id), offset


def parse_pose_stamped(raw: bytes) -> PoseSample:
    """Parse ``geometry_msgs/PoseStamped``."""
    header, offset = _std_header(raw)
    position = np.asarray(struct.unpack_from("<ddd", raw, offset), dtype=np.float64)
    offset += 24
    quat = np.asarray(struct.unpack_from("<dddd", raw, offset), dtype=np.float64)
    return PoseSample(header.stamp, header.frame_id, position, quat)


def parse_pointcloud2_xyz(raw: bytes) -> PointCloudSample:
    """Parse finite XYZ coordinates from ``sensor_msgs/PointCloud2``."""
    header, offset = _std_header(raw)
    height, offset = _u32(raw, offset)
    width, offset = _u32(raw, offset)
    field_count, offset = _u32(raw, offset)
    field_offsets: dict[str, tuple[int, int]] = {}
    for _ in range(field_count):
        name, offset = _string(raw, offset)
        field_offset, offset = _u32(raw, offset)
        datatype = raw[offset]
        offset += 1
        _count, offset = _u32(raw, offset)
        field_offsets[name] = (field_offset, datatype)
    is_bigendian = raw[offset]
    offset += 1
    point_step, offset = _u32(raw, offset)
    _row_step, offset = _u32(raw, offset)
    data_len, offset = _u32(raw, offset)
    data = raw[offset : offset + data_len]
    if is_bigendian:
        raise ValueError("big-endian PointCloud2 is not supported")
    for coord in ("x", "y", "z"):
        if coord not in field_offsets or field_offsets[coord][1] != 7:
            raise ValueError(f"PointCloud2 missing float32 field {coord!r}")
    n_points = int(height) * int(width)
    xyz = np.empty((n_points, 3), dtype=np.float64)
    for col, coord in enumerate(("x", "y", "z")):
        field_offset, _datatype = field_offsets[coord]
        vals = np.ndarray(
            shape=(n_points,),
            buffer=data,
            dtype=np.dtype("<f4"),
            offset=field_offset,
            strides=(point_step,),
        )
        xyz[:, col] = vals
    finite = np.isfinite(xyz).all(axis=1)
    return PointCloudSample(header.stamp, header.frame_id, xyz[finite])


def pose_samples_to_matrices(samples: list[PoseSample], stamps: np.ndarray) -> np.ndarray:
    """Select nearest pose samples and return homogeneous pose matrices."""
    if not samples:
        raise ValueError("at least one pose sample is required")
    sample_stamps = np.asarray([sample.stamp for sample in samples], dtype=np.float64)
    poses = np.zeros((len(stamps), 4, 4), dtype=np.float64)
    for i, stamp in enumerate(np.asarray(stamps, dtype=np.float64)):
        idx = int(np.argmin(np.abs(sample_stamps - stamp)))
        sample = samples[idx]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_xyzw_to_matrix(sample.quaternion_xyzw)
        T[:3, 3] = sample.position
        poses[i] = T
    return poses


def _scan_xyz(
    xyz: np.ndarray,
    *,
    rng: np.random.Generator,
    max_points: int,
    voxel_size: float,
    z_clip: float,
) -> np.ndarray:
    pts = np.asarray(xyz, dtype=np.float64)
    if z_clip > 0:
        pts = pts[np.abs(pts[:, 2]) < z_clip]
    if voxel_size > 0:
        pts = voxel_downsample(pts, voxel_size, rng=rng)
    return random_downsample(pts, max_points, rng=rng)


def load_hilti_messages(
    bag_path,
    *,
    max_scans: int,
) -> tuple[list[PointCloudSample], list[PoseSample]]:
    """Load the point-cloud prefix and Vicon poses needed for one experiment."""
    points: list[PointCloudSample] = []
    poses: list[PoseSample] = []
    last_point_stamp: float | None = None
    topics = {HILTI_TOPICS["points"], HILTI_TOPICS["ground_truth"]}
    for msg in iter_messages(bag_path, topics=topics):
        if msg.topic == HILTI_TOPICS["ground_truth"]:
            pose = parse_pose_stamped(msg.data)
            if last_point_stamp is None or pose.stamp <= last_point_stamp + 0.5:
                poses.append(pose)
        elif msg.topic == HILTI_TOPICS["points"] and len(points) < max_scans:
            cloud = parse_pointcloud2_xyz(msg.data)
            points.append(cloud)
            last_point_stamp = cloud.stamp
        if len(points) >= max_scans and last_point_stamp is not None and poses:
            if poses[-1].stamp >= last_point_stamp + 0.2:
                break
    if len(points) < 2:
        raise ValueError("Hilti bag must contain at least two Ouster point clouds")
    if not poses:
        raise ValueError("Hilti bag must contain /vicon/phasma poses")
    return points, poses


def collect_hilti_cache(
    bag_path,
    *,
    cache_path=None,
    max_scans: int = 300,
    max_points: int = 4096,
    icp_iterations: int = 8,
    voxel_size: float = 0.15,
    z_clip: float = 0.0,
    prior_noise_std: float = 0.03,
    rng: np.random.Generator | None = None,
) -> dict:
    """Convert a Hilti 2021 bag prefix into the project's fusion cache format.

    The external experiment uses Vicon poses only to build a controlled motion
    prior and evaluation ground truth.  ICP is computed directly from the Ouster
    scans, so the geometry still reflects the non-road Hilti scene.
    """
    import numpy as _np

    if cache_path is not None:
        cache_path = str(cache_path)
        try:
            data = dict(_np.load(cache_path, allow_pickle=True))
            return {
                key: list(data[key])
                if key in ("t_imu", "t_icp", "R_imu", "R_icp", "rmse", "features", "t_gt", "dt_list")
                else data[key]
                for key in data
            }
        except FileNotFoundError:
            pass

    rng = np.random.default_rng(0) if rng is None else rng
    clouds, pose_samples = load_hilti_messages(bag_path, max_scans=max_scans)
    stamps = np.asarray([cloud.stamp for cloud in clouds], dtype=np.float64)
    T_WC_gt = pose_samples_to_matrices(pose_samples, stamps)

    downsampled = [
        _scan_xyz(
            cloud.xyz,
            rng=rng,
            max_points=max_points,
            voxel_size=voxel_size,
            z_clip=z_clip,
        )
        for cloud in clouds
    ]

    t_imu_l, t_icp_l, R_imu_l, R_icp_l, rmse_l = [], [], [], [], []
    t_gt_l, feats_l, dt_l = [], [], []
    for i in range(len(clouds) - 1):
        dt = float(max(stamps[i + 1] - stamps[i], 1e-3))
        T_rel_gt = np.linalg.inv(T_WC_gt[i]) @ T_WC_gt[i + 1]
        R_gt = T_rel_gt[:3, :3]
        t_gt = T_rel_gt[:3, 3]

        t_prior = t_gt + rng.normal(0.0, prior_noise_std, size=3)
        R_prior = R_gt
        T_prior = np.eye(4, dtype=np.float64)
        T_prior[:3, :3] = R_prior
        T_prior[:3, 3] = t_prior

        R_icp, t_icp, rmse = icp_point_to_point(
            downsampled[i + 1],
            downsampled[i],
            R_init=T_prior[:3, :3],
            t_init=T_prior[:3, 3],
            max_iterations=icp_iterations,
        )

        t_imu_l.append(t_prior)
        R_imu_l.append(R_prior)
        t_icp_l.append(t_icp)
        R_icp_l.append(R_icp)
        rmse_l.append(rmse)
        t_gt_l.append(t_gt)
        dt_l.append(dt)
        feats_l.append(
            fusion_features(
                t_imu=t_prior,
                t_icp=t_icp,
                icp_rmse=rmse,
                gyro_norm=float(np.linalg.norm(matrix_to_rotvec(R_gt)) / dt),
                vel_norm=float(np.linalg.norm(t_prior) / dt),
                dt=dt,
            )
        )

    result = {
        "t_imu": t_imu_l,
        "t_icp": t_icp_l,
        "R_imu": R_imu_l,
        "R_icp": R_icp_l,
        "rmse": rmse_l,
        "features": feats_l,
        "t_gt": t_gt_l,
        "dt_list": dt_l,
        "T_WC_gt": T_WC_gt,
        "T_CI": np.eye(4, dtype=np.float64),
    }
    if cache_path is not None:
        _np.savez_compressed(
            cache_path,
            **{key: _np.asarray(value) for key, value in result.items()},
        )
    return result
