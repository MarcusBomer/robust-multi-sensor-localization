import numpy as np

from msloc.imu_lidar.robust_training import collect_balanced_training_samples
from msloc.imu_lidar.robust_training import guarded_mlp_deltas
from msloc.imu_lidar.robust_training import routed_da_ogf_deltas
from msloc.imu_lidar.ood import MahalanobisOOD


def _cache(offset: float, n: int = 6):
    t_imu = [np.array([offset + i, 0.0, 0.0]) for i in range(n)]
    t_icp = [np.array([offset + i + 1.0, 0.0, 0.0]) for i in range(n)]
    t_gt = [np.array([offset + i + 0.25, 0.0, 0.0]) for i in range(n)]
    features = [np.full(6, offset + i, dtype=np.float64) for i in range(n)]
    return {"t_imu": t_imu, "t_icp": t_icp, "t_gt": t_gt, "features": features}


def test_collect_balanced_training_samples_caps_each_condition():
    caches = {
        "clean": _cache(0.0, n=8),
        "gyro_bias": _cache(100.0, n=8),
    }

    X, y, labels = collect_balanced_training_samples(
        caches,
        max_samples_per_condition=3,
        return_labels=True,
    )

    assert X.shape == (6, 6)
    assert y.shape == (6,)
    assert labels.tolist() == ["clean"] * 3 + ["gyro_bias"] * 3
    assert np.allclose(y, 0.25)


class _ConstantMLP:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def forward_numpy(self, _x):
        return self.alpha


def test_guarded_mlp_deltas_routes_ood_frames_to_analytical():
    cache = {
        "features": [np.array([0.0]), np.array([10.0])],
        "rmse": [0.0, 100.0],
        "t_imu": [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
        "t_icp": [np.array([1.0, 0.0, 0.0]), np.array([9.0, 0.0, 0.0])],
        "R_imu": [np.eye(3), np.eye(3)],
        "R_icp": [np.eye(3), np.eye(3)],
    }
    detector = MahalanobisOOD.fit(np.array([[0.0], [0.1], [-0.1]]), quantile=0.95)

    deltas, fallback_rate = guarded_mlp_deltas(cache, _ConstantMLP(), detector)

    assert fallback_rate == 0.5
    assert np.allclose(deltas[0][1], np.array([1.0, 0.0, 0.0]))
    assert np.allclose(deltas[1][1], np.array([1.0, 0.0, 0.0]))


def test_guarded_mlp_deltas_can_bypass_known_degradation():
    cache = {
        "features": [np.array([10.0])],
        "rmse": [100.0],
        "t_imu": [np.array([1.0, 0.0, 0.0])],
        "t_icp": [np.array([9.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "R_icp": [np.eye(3)],
    }
    detector = MahalanobisOOD.fit(np.array([[0.0], [0.1], [-0.1]]), quantile=0.95)

    deltas, fallback_rate = guarded_mlp_deltas(
        cache,
        _ConstantMLP(),
        detector,
        bypass_ood=lambda feature: feature[0] > 5.0,
    )

    assert fallback_rate == 0.0
    assert np.allclose(deltas[0][1], np.array([9.0, 0.0, 0.0]))


def test_routed_da_ogf_uses_robust_branch_across_navigation_dropout_episode():
    cache = {
        "features": [
            np.array([0.01, 0.40, 0.2, 0.0, 0.01, 0.1]),
            np.array([0.40, 0.42, 0.2, 0.0, 0.40, 0.1]),
        ],
        "rmse": [0.2, 0.2],
        "t_imu": [np.zeros(3), np.zeros(3)],
        "t_icp": [np.ones(3), np.ones(3)],
        "R_imu": [np.eye(3), np.eye(3)],
        "R_icp": [np.eye(3), np.eye(3)],
    }
    deltas, summary = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=1.0),
        ood=None,
        route_kwargs={"prefer_geometry_on_ood": False},
    )

    assert summary["route_counts"]["robust_mlp"] == 2
    assert np.allclose(deltas[0][1], np.ones(3))
    assert np.allclose(deltas[1][1], np.ones(3))


def test_routed_da_ogf_minimal_intervention_passes_through_low_risk_kiss():
    cache = {
        "features": [np.array([0.40, 0.42, 0.2, 0.0, 0.40, 0.1])],
        "rmse": [0.2],
        "t_imu": [np.zeros(3)],
        "t_icp": [np.array([3.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "R_icp": [np.eye(3)],
    }

    deltas, summary = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=0.0),
        ood=None,
        route_kwargs={"minimal_intervention": True},
    )

    assert summary["route_counts"]["kiss_passthrough"] == 1
    assert summary["minimal_intervention_rate"] == 1.0
    assert summary["fallback_rate"] == 0.0
    assert np.allclose(deltas[0][1], np.array([3.0, 0.0, 0.0]))


def test_routed_da_ogf_uses_native_kiss_quality_to_block_bad_passthrough():
    cache = {
        "features": [np.array([0.40, 0.42, 0.2, 0.0, 0.40, 0.1])],
        "rmse": [0.2],
        "kiss_quality_fitness": np.array([0.1]),
        "t_imu": [np.zeros(3)],
        "t_icp": [np.array([3.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "R_icp": [np.eye(3)],
    }

    deltas, summary = routed_da_ogf_deltas(
        cache,
        clean_mlp=_ConstantMLP(alpha=0.0),
        robust_mlp=_ConstantMLP(alpha=0.0),
        ood=None,
        route_kwargs={"minimal_intervention": True, "fitness_low": 0.3},
    )

    assert summary["route_counts"]["navigation_guard"] == 1
    assert summary["minimal_intervention_rate"] == 0.0
    assert summary["kiss_quality_available_rate"] == 1.0
    assert not np.allclose(deltas[0][1], np.array([3.0, 0.0, 0.0]))
