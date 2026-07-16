"""Synthetic checks for IMU/LiDAR helpers (no large dataset downloads)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from msloc.imu_lidar.downsample import random_downsample
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import TinyFusionMLP, blend_SE3, fusion_features
from msloc.imu_lidar.oxts import (
    OxtsPacket,
    load_oxts_sequence,
    load_oxts_timestamps_seconds,
    parse_oxts_line,
)
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.scene_profile import scene_profile_for_record, summarize_oxts_quality
from msloc.imu_lidar.transforms import cam_to_velo_SE3, velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import KittiCalib


def test_parse_oxts_line_roundtrip_vector():
    line = (
        "48.98523696217 8.3936414564418 116.37242889404 "
        "0.022628 0.011195 -0.5572466732051 "
        "-0.45609813628994 0.71242591484512 0.84588310092869 "
        "0.0078489391285286 0.0024038480421228 0.12150972368532 "
        "0.26284352916272 9.8417666353834 0.23199817034246 "
        "0.036875519523753 9.8432256014384 "
        "-0.0066745766194328 0.00087782430383907 0.052728450971027 "
        "-0.006082922521773 -0.00033083789306674 0.052805626786301 "
        "extra tokens ignored"
    )
    pkt = parse_oxts_line(line)
    assert isinstance(pkt, OxtsPacket)
    assert np.isclose(pkt.lat, 48.98523696217)


def test_parse_oxts_line_keeps_quality_fields():
    line = (
        "48.98254523586602 8.39036610004500 116.38214111328000 "
        "0.042203 0.022275 1.03959632679490 "
        "5.91181523139241 3.74403859294320 6.98390467761731 "
        "0.18333130383767 0.15356837236718 1.18885125806239 "
        "0.75031638425215 13.01972102311150 1.31792569712924 "
        "0.31758112691796 13.02640423573430 "
        "0.17625848913349 0.19206552946943 0.02318471760338 "
        "0.17653084596196 0.19117402913689 0.02936293384653 "
        "0.07707788269017 0.01627882059610 4.0 8.0 -1.0 -1.0 -1.0"
    )
    pkt = parse_oxts_line(line)
    assert np.isclose(pkt.pos_accuracy, 0.07707788269017)
    assert np.isclose(pkt.vel_accuracy, 0.01627882059610)
    assert pkt.navstat == 4
    assert pkt.numsats == 8


def test_oxts_loaders_can_stop_at_frame_limit(tmp_path: Path):
    sync = tmp_path / "sync"
    data_dir = sync / "oxts" / "data"
    data_dir.mkdir(parents=True)
    line = " ".join(str(float(i)) for i in range(23))
    for i in range(4):
        (data_dir / f"{i:010d}.txt").write_text(f"{line}\n", encoding="utf-8")
    (sync / "oxts" / "timestamps.txt").write_text(
        "\n".join(
            [
                "2011-09-30 12:40:25.000000000",
                "2011-09-30 12:40:25.100000000",
                "2011-09-30 12:40:25.200000000",
                "2011-09-30 12:40:25.300000000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    paths, packets = load_oxts_sequence(sync, limit=2)
    t_series = load_oxts_timestamps_seconds(sync, limit=2)

    assert [p.name for p in paths] == ["0000000000.txt", "0000000001.txt"]
    assert len(packets) == 2
    assert np.allclose(t_series, [0.0, 0.1])


def test_oxts_quality_summary_flags_navigation_degradation():
    nominal = [
        OxtsPacket(*(0.0 for _ in range(23)), pos_accuracy=0.2, vel_accuracy=0.03, numsats=9),
        OxtsPacket(*(0.0 for _ in range(23)), pos_accuracy=0.3, vel_accuracy=0.04, numsats=8),
    ]
    degraded = [
        OxtsPacket(*(0.0 for _ in range(23)), pos_accuracy=2.0, vel_accuracy=0.30, numsats=4),
        OxtsPacket(*(0.0 for _ in range(23)), pos_accuracy=2.5, vel_accuracy=0.35, numsats=3),
    ]

    assert summarize_oxts_quality(nominal).navigation_quality_label == "nominal"
    assert summarize_oxts_quality(degraded).navigation_quality_label == "degraded"


def test_scene_profile_for_record_00_is_not_labeled_highway():
    profile = scene_profile_for_record("00")
    assert "urban" in profile.road_context.lower()
    assert "highway" not in profile.road_context.lower()


def test_scene_profiles_cover_expanded_kitti_records():
    profiles = {seq: scene_profile_for_record(seq) for seq in ["01", "02", "04"]}

    assert "highway" in profiles["01"].road_context.lower()
    assert "long" in profiles["02"].degradation_role.lower()
    assert "short" in profiles["04"].road_context.lower()


def test_velodyne_roundtrip_bin(tmp_path: Path):
    xyzr = np.array([[1.0, 2.0, -0.5, 0.1], [-3.0, 0.0, 1.25, 0.9]], dtype=np.float32)
    path = tmp_path / "000123.bin"
    xyzr.tofile(path)
    back = load_velodyne_bin(path)
    assert back.shape == (2, 4)
    assert np.allclose(back, xyzr)


def test_random_downsample_reduces():
    pts = np.random.default_rng(1).normal(size=(2000, 3))
    sub = random_downsample(pts, 250, rng=np.random.default_rng(3))
    assert sub.shape == (250, 3)


def test_icp_recovers_known_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(scale=2.0, size=(800, 3))
    r_true = rotvec_to_matrix(np.array([0.05, -0.08, 0.15]))
    t_true = np.array([0.35, -0.22, 0.44])
    tgt = np.einsum("ij,nj->ni", r_true, src, optimize=False) + t_true
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r_hat, t_hat, rmse = icp_point_to_point(src, tgt, max_iterations=18)
    assert rmse < 0.05
    assert np.allclose(r_hat, r_true, atol=1e-2, rtol=1e-2)
    assert np.allclose(t_hat, t_true, atol=5e-2)


def test_velo_cam_roundtrip_without_tr_matrix():
    calib = KittiCalib(
        P0=np.eye(3, 4),
        P1=np.eye(3, 4),
        P2=np.eye(3, 4),
        P3=np.eye(3, 4),
        raw_lines={},
    )
    H_vc = velo_to_cam_SE3(calib)
    H_cv = cam_to_velo_SE3(calib)
    assert H_vc.shape == (4, 4)
    assert np.allclose(H_vc @ H_cv, np.eye(4), atol=1e-9)


def test_fusion_mlp_forward_bounded():
    mlp = TinyFusionMLP(
        w1=np.ones((4, 6)),
        b1=np.zeros(4),
        w2=np.ones((1, 4)),
        b2=0.0,
    )
    x = np.zeros(6)
    y = mlp.forward_numpy(x)
    assert 0.0 < y < 1.0


def test_blend_se3_endpoints():
    R_imu = np.eye(3)
    t_imu = np.array([1.0, 0.0, 0.0])
    R_icp = rotvec_to_matrix(np.array([0.0, 0.0, 0.2]))
    t_icp = np.array([0.0, 1.0, 0.0])
    Ra, ta = blend_SE3(R_imu=R_imu, t_imu=t_imu, R_icp=R_icp, t_icp=t_icp, alpha=0.0)
    assert np.allclose(Ra, R_imu)
    assert np.allclose(ta, t_imu)
    Rb, tb = blend_SE3(R_imu=R_imu, t_imu=t_imu, R_icp=R_icp, t_icp=t_icp, alpha=1.0)
    assert np.allclose(Rb, R_icp)
    assert np.allclose(tb, t_icp)


def test_fusion_features_shapes():
    feats = fusion_features(
        t_imu=np.array([0.1, 0.0, 0.0]),
        t_icp=np.array([0.05, 0.02, 0.0]),
        icp_rmse=0.07,
        gyro_norm=0.01,
        vel_norm=8.0,
        dt=0.1,
    )
    assert feats.shape == (6,)


def test_imu_lidar_odometry_smoke(tmp_path: Path):
    from msloc.imu_lidar.lio import run_imu_lidar_odometry

    sync = tmp_path / "sync"
    (sync / "oxts" / "data").mkdir(parents=True)
    (sync / "velodyne_points" / "data").mkdir(parents=True)

    lines_ts = [
        "2011-09-30 12:40:25.000000000",
        "2011-09-30 12:40:25.100000000",
        "2011-09-30 12:40:25.200000000",
    ]
    (sync / "oxts" / "timestamps.txt").write_text("\n".join(lines_ts) + "\n", encoding="utf-8")

    ox_tpl = (
        "48.9 8.4 116.3 0.0 0.0 0.0 "
        "0.0 0.0 {vf:.12f} 0.0 0.0 "
        "0.0 0.0 0.0 0.0 0.0 0.0 "
        "0.0 0.0 {wz:.12f} 0.0 0.0 0.0"
    )

    for i in range(3):
        vf = 10.0 + 0.01 * i
        wz = 0.02 * i
        (sync / "oxts" / "data" / f"{i:010d}.txt").write_text(
            ox_tpl.format(vf=vf, wz=wz) + "\n",
            encoding="utf-8",
        )

    rng = np.random.default_rng(4)
    for i in range(3):
        cube = rng.uniform(-2.0, 2.0, size=(600, 4)).astype(np.float32)
        cube[:, 3] = 0.5
        cube.tofile(sync / "velodyne_points" / "data" / f"{i:010d}.bin")

    calib_txt = tmp_path / "calib.txt"
    calib_txt.write_text(
        "\n".join(
            [
                "P0: 1 0 0 0 0 1 0 0 0 0 1 0",
                "P1: 1 0 0 0 0 1 0 0 0 0 1 0",
                "P2: 1 0 0 0 0 1 0 0 0 0 1 0",
                "P3: 1 0 0 0 0 1 0 0 0 0 1 0",
                "Tr_velo_cam: 1 0 0 0  0 1 0 0  0 0 1 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = {
        "imu_lidar": {
            "max_points_per_cloud": 250,
            "icp_iterations": 6,
            "z_clip_m": 0.0,
            "seed": 2,
            "max_frames": 3,
        }
    }

    poses_icp = run_imu_lidar_odometry(
        sync_dir=sync,
        calib_path=calib_txt,
        num_frames=3,
        cfg=cfg,
        rng=np.random.default_rng(9),
        use_mlp_fusion=False,
    )
    poses_mlp = run_imu_lidar_odometry(
        sync_dir=sync,
        calib_path=calib_txt,
        num_frames=3,
        cfg=cfg,
        rng=np.random.default_rng(9),
        use_mlp_fusion=True,
    )

    assert poses_icp.shape == (3, 3, 4)
    assert poses_mlp.shape == (3, 3, 4)
    assert np.all(np.isfinite(poses_icp))
    assert np.all(np.isfinite(poses_mlp))
