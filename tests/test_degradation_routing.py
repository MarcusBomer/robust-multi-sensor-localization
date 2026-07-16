import numpy as np

from msloc.imu_lidar.degradation_routing import FusionStrategy
from msloc.imu_lidar.degradation_routing import route_da_ogf


def test_route_da_ogf_routes_navigation_dropout_to_robust_mlp():
    decision = route_da_ogf(np.array([0.01, 0.35, 0.4, 0.0, 0.01, 0.1]))

    assert decision.strategy == FusionStrategy.ROBUST_MLP
    assert decision.use_mlp
    assert decision.degradation.value == "navigation_dropout"


def test_route_da_ogf_routes_lidar_geometry_degradation_to_navigation_guard():
    decision = route_da_ogf(np.array([0.4, 0.5, 3.0, 0.02, 0.4, 0.1]))

    assert decision.strategy == FusionStrategy.NAVIGATION_GUARD
    assert not decision.use_mlp
    assert decision.degradation.value == "lidar_geometry_degraded"


def test_route_da_ogf_routes_navigation_dynamic_to_lidar_when_geometry_is_usable():
    decision = route_da_ogf(np.array([26.0, 26.2, 0.2, 0.45, 26.0, 0.1]))

    assert decision.strategy == FusionStrategy.GEOMETRY_GUARD
    assert not decision.use_mlp
    assert decision.degradation.value == "navigation_dynamic"


def test_route_da_ogf_routes_dynamic_ood_to_interpretable_fallback():
    decision = route_da_ogf(
        np.array([26.0, 26.2, 0.2, 0.45, 26.0, 0.1]),
        ood_score=100.0,
        ood_threshold=9.0,
    )

    assert decision.strategy == FusionStrategy.ANALYTICAL_FALLBACK
    assert not decision.use_mlp
    assert decision.degradation.value == "unknown_ood"


def test_route_da_ogf_routes_persistent_gyro_bias_to_bias_guard():
    decision = route_da_ogf(
        np.array([0.6, 0.62, 0.2, 0.08, 0.6, 0.1]),
        gyro_bias_score=0.06,
        gyro_bias_threshold=0.02,
    )

    assert decision.strategy == FusionStrategy.GYRO_BIAS_GUARD
    assert not decision.use_mlp
    assert decision.degradation.value == "gyro_bias"


def test_route_da_ogf_routes_ood_to_guarded_fallback_when_no_known_degradation():
    feature = np.array([0.4, 0.5, 0.2, 0.02, 0.4, 0.1])

    decision = route_da_ogf(feature, ood_score=100.0, ood_threshold=9.0)

    assert decision.strategy == FusionStrategy.ANALYTICAL_FALLBACK
    assert not decision.use_mlp
    assert decision.degradation.value == "unknown_ood"


def test_route_da_ogf_uses_mlp_for_nominal_in_distribution_features():
    feature = np.array([0.4, 0.5, 0.2, 0.02, 0.4, 0.1])

    decision = route_da_ogf(feature, ood_score=2.0, ood_threshold=9.0)

    assert decision.strategy == FusionStrategy.CLEAN_MLP
    assert decision.use_mlp
    assert decision.degradation.value == "in_distribution"


def test_route_da_ogf_minimal_intervention_preserves_low_risk_kiss():
    feature = np.array([0.4, 0.42, 0.2, 0.0, 0.4, 0.1])

    decision = route_da_ogf(
        feature,
        ood_score=2.0,
        ood_threshold=9.0,
        minimal_intervention=True,
    )

    assert decision.strategy == FusionStrategy.KISS_PASSTHROUGH
    assert not decision.use_mlp
    assert decision.degradation.value == "in_distribution"


def test_route_da_ogf_blocks_passthrough_when_native_kiss_quality_is_poor():
    feature = np.array([0.4, 0.42, 0.2, 0.0, 0.4, 0.1])

    decision = route_da_ogf(
        feature,
        minimal_intervention=True,
        lidar_fitness=0.1,
        fitness_low=0.3,
    )

    assert decision.strategy == FusionStrategy.NAVIGATION_GUARD
    assert not decision.use_mlp
    assert decision.degradation.value == "lidar_geometry_degraded"


def test_route_da_ogf_preserves_kiss_when_native_quality_is_good():
    feature = np.array([0.4, 0.42, 0.2, 0.0, 0.4, 0.1])

    decision = route_da_ogf(
        feature,
        minimal_intervention=True,
        lidar_fitness=0.9,
        lidar_inlier_ratio=0.8,
        fitness_low=0.3,
        inlier_ratio_low=0.3,
    )

    assert decision.strategy == FusionStrategy.KISS_PASSTHROUGH
    assert not decision.use_mlp
    assert decision.degradation.value == "in_distribution"


def test_route_da_ogf_minimal_intervention_keeps_mlp_when_speeds_disagree():
    feature = np.array([0.4, 1.10, 0.2, 0.0, 0.4, 0.1])

    decision = route_da_ogf(
        feature,
        ood_score=2.0,
        ood_threshold=9.0,
        minimal_intervention=True,
    )

    assert decision.strategy == FusionStrategy.CLEAN_MLP
    assert decision.use_mlp
    assert decision.degradation.value == "in_distribution"
