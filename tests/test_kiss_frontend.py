import numpy as np

from msloc.evaluation import chain_poses
from msloc.imu_lidar.kiss_frontend import cache_has_kiss_quality
from msloc.imu_lidar.kiss_frontend import extract_kiss_quality
from msloc.imu_lidar.kiss_frontend import kiss_quality_route_kwargs
from msloc.imu_lidar.kiss_frontend import poses34_to_relative_deltas
from msloc.imu_lidar.kiss_frontend import replace_lidar_branch_with_kiss


def _pose(x: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = x
    return T[:3, :4]


def test_poses34_to_relative_deltas_recovers_translations():
    deltas = poses34_to_relative_deltas(np.stack([_pose(0.0), _pose(1.5), _pose(2.0)]))

    assert len(deltas) == 2
    assert np.allclose(deltas[0][1], np.array([1.5, 0.0, 0.0]))
    assert np.allclose(deltas[1][1], np.array([0.5, 0.0, 0.0]))


def test_replace_lidar_branch_with_kiss_updates_features_and_rmse_proxy():
    cache = {
        "t_imu": [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
        "R_imu": [np.eye(3), np.eye(3)],
        "t_icp": [np.zeros(3), np.zeros(3)],
        "R_icp": [np.eye(3), np.eye(3)],
        "rmse": [9.0, 9.0],
        "features": [np.zeros(6), np.zeros(6)],
        "dt_list": [1.0, 1.0],
        "T_WC_gt": np.zeros((3, 4, 4)),
    }

    out = replace_lidar_branch_with_kiss(
        cache,
        np.stack([_pose(0.0), _pose(0.5), _pose(2.0)]),
    )

    assert len(out["t_icp"]) == 2
    assert np.allclose(out["t_icp"][0], np.array([0.5, 0.0, 0.0]))
    assert np.allclose(out["t_icp"][1], np.array([1.5, 0.0, 0.0]))
    assert np.allclose(out["rmse"], np.array([0.5, 0.5]))
    assert out["features"][1][1] == 1.5


def test_replace_lidar_branch_camera_frame_reproduces_kiss_pose_chain():
    T_WC_gt = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    T_WC_gt[1, 0, 3] = 2.0
    cache = {
        "t_imu": [np.array([1.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "t_icp": [np.zeros(3)],
        "R_icp": [np.eye(3)],
        "rmse": [0.0],
        "features": [np.zeros(6)],
        "dt_list": [1.0],
        "t_gt": [np.array([1.0, 0.0, 0.0])],
        "T_CI": np.eye(4),
        "T_WC_gt": T_WC_gt,
    }

    out = replace_lidar_branch_with_kiss(
        cache,
        np.stack([_pose(0.0), _pose(2.0)]),
        output_camera_frame=True,
    )
    chained = chain_poses(list(zip(out["R_icp"], out["t_icp"])), out["T_CI"])

    assert out["cache_frame"] == "camera"
    assert np.allclose(out["T_CI"], np.eye(4))
    assert np.allclose(chained[-1, :3, 3], np.array([2.0, 0.0, 0.0]))
    assert np.allclose(out["t_gt"][0], np.array([2.0, 0.0, 0.0]))


def test_extract_kiss_quality_prefers_native_registration_rmse():
    quality = extract_kiss_quality(
        {
            "poses": np.zeros((3, 3, 4)),
            "registration_rmse": np.array([0.2, 0.3]),
            "fitness": np.array([0.9, 0.8]),
        },
        n=2,
    )

    assert quality.rmse_source == "registration_rmse"
    assert np.allclose(quality.rmse, np.array([0.2, 0.3]))
    assert "fitness" in quality.metrics


def test_kiss_quality_route_kwargs_extracts_frame_native_metrics():
    cache = {
        "kiss_quality_fitness": np.array([0.9, 0.1]),
        "kiss_quality_inlier_ratio": np.array([0.8, 0.2]),
        "kiss_quality_condition_number": np.array([20.0, 1_000.0]),
        "kiss_quality_covariance_trace": np.array([0.02, 0.7]),
    }

    kwargs = kiss_quality_route_kwargs(cache, 1)

    assert kwargs == {
        "lidar_fitness": 0.1,
        "lidar_inlier_ratio": 0.2,
        "lidar_condition_number": 1_000.0,
        "lidar_covariance_trace": 0.7,
    }


def test_cache_has_kiss_quality_detects_numeric_quality_channels():
    assert cache_has_kiss_quality({"kiss_quality_fitness": np.array([0.9])})
    assert not cache_has_kiss_quality({"kiss_quality_source": "registration_rmse"})
    assert not cache_has_kiss_quality({"features": [np.zeros(6)]})


def test_replace_lidar_branch_uses_native_kiss_quality_when_available():
    cache = {
        "t_imu": [np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
        "R_imu": [np.eye(3), np.eye(3)],
        "t_icp": [np.zeros(3), np.zeros(3)],
        "R_icp": [np.eye(3), np.eye(3)],
        "rmse": [9.0, 9.0],
        "features": [np.zeros(6), np.zeros(6)],
        "dt_list": [1.0, 1.0],
        "T_WC_gt": np.zeros((3, 4, 4)),
    }

    out = replace_lidar_branch_with_kiss(
        cache,
        np.stack([_pose(0.0), _pose(0.5), _pose(2.0)]),
        kiss_quality={"registration_rmse": np.array([0.2, 0.3]), "fitness": np.array([0.9, 0.8])},
    )

    assert out["rmse_semantics"] == "kiss_native_registration_rmse"
    assert out["kiss_quality_source"] == "registration_rmse"
    assert np.allclose(out["rmse"], np.array([0.2, 0.3]))
    assert np.allclose(out["kiss_quality_fitness"], np.array([0.9, 0.8]))
