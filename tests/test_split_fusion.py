import numpy as np

from msloc.imu_lidar.mlp import blend_SE3_split
from msloc.imu_lidar.robust_training import routed_da_ogf_deltas
from msloc.imu_lidar.rotation import rotvec_to_matrix


class _ConstantMLP:
    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def forward_numpy(self, _x):
        return self.alpha


class _AlwaysOOD:
    threshold = 1.0

    def score(self, _x):
        return 2.0


def test_blend_se3_split_independently_weights_translation_and_rotation():
    R_nav = np.eye(3)
    t_nav = np.array([0.0, 0.0, 0.0])
    R_lidar = rotvec_to_matrix(np.array([0.0, 0.0, 0.4]))
    t_lidar = np.array([10.0, 0.0, 0.0])

    R_t_only, t_t_only = blend_SE3_split(
        R_imu=R_nav,
        t_imu=t_nav,
        R_icp=R_lidar,
        t_icp=t_lidar,
        alpha_translation=0.25,
        alpha_rotation=0.0,
    )
    assert np.allclose(t_t_only, np.array([2.5, 0.0, 0.0]))
    assert np.allclose(R_t_only, R_nav)

    R_r_only, t_r_only = blend_SE3_split(
        R_imu=R_nav,
        t_imu=t_nav,
        R_icp=R_lidar,
        t_icp=t_lidar,
        alpha_translation=0.0,
        alpha_rotation=1.0,
    )
    assert np.allclose(t_r_only, t_nav)
    assert np.allclose(R_r_only, R_lidar)


def test_routed_da_ogf_uses_split_weights_for_gyro_bias_guard():
    dt = 0.1
    cache = {
        "features": [np.array([0.40, 0.42, 0.2, 0.0, 0.40, dt])],
        "rmse": [0.2],
        "t_imu": [np.zeros(3)],
        "t_icp": [np.array([4.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "R_icp": [rotvec_to_matrix(np.array([0.0, 0.0, 0.05 * dt]))],
        "dt_list": [dt],
    }

    deltas_without_state, _summary_without_state = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=0.0),
        ood=_AlwaysOOD(),
        route_kwargs={
            "split_alpha": True,
            "gyro_bias_state": False,
            "gyro_bias_window": 1,
            "gyro_bias_threshold": 10.0,
            "gyro_bias_state_threshold": 0.005,
        },
    )

    deltas, summary = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=0.0),
        ood=None,
        route_kwargs={
            "split_alpha": True,
            "gyro_bias_state": False,
            "gyro_bias_window": 1,
            "gyro_bias_threshold": 0.02,
            "gyro_bias_translation_alpha": 0.25,
        },
    )

    assert summary["route_counts"]["gyro_bias_guard"] == 1
    assert np.allclose(deltas[0][1], np.array([1.0, 0.0, 0.0]))
    assert np.allclose(deltas[0][0], cache["R_icp"][0])


def test_routed_da_ogf_does_not_apply_gyro_state_outside_gyro_guard():
    dt = 0.1
    cache = {
        "features": [np.array([26.0, 26.2, 0.0, 0.45, 26.0, dt])],
        "rmse": [0.0],
        "t_imu": [np.zeros(3)],
        "t_icp": [np.zeros(3)],
        "R_imu": [np.eye(3)],
        "R_icp": [rotvec_to_matrix(np.array([0.0, 0.0, 0.10]))],
        "dt_list": [dt],
    }

    deltas_without_state, _summary_without_state = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=0.0),
        ood=_AlwaysOOD(),
        route_kwargs={
            "split_alpha": True,
            "gyro_bias_state": False,
            "gyro_bias_window": 1,
            "gyro_bias_threshold": 10.0,
            "gyro_bias_state_threshold": 0.005,
        },
    )

    deltas, summary = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=0.0),
        ood=_AlwaysOOD(),
        route_kwargs={
            "split_alpha": True,
            "gyro_bias_state": True,
            "gyro_bias_window": 1,
            "gyro_bias_threshold": 10.0,
            "gyro_bias_state_threshold": 0.005,
        },
    )

    assert summary["route_counts"]["analytical_fallback"] == 1
    assert "mean_gyro_bias_state_rad_s" not in summary
    assert np.allclose(deltas[0][0], deltas_without_state[0][0])
