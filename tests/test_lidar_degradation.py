import numpy as np

from msloc.imu_lidar.degradation import LidarDegradationConfig
from msloc.imu_lidar.degradation import apply_lidar_degradation


def test_lidar_dropout_is_reproducible_and_reduces_points():
    points = np.arange(60, dtype=np.float64).reshape(20, 3)
    cfg = LidarDegradationConfig(random_dropout_ratio=0.5)

    out_a = apply_lidar_degradation(points, cfg, np.random.default_rng(7))
    out_b = apply_lidar_degradation(points, cfg, np.random.default_rng(7))

    assert 0 < out_a.shape[0] < points.shape[0]
    assert np.allclose(out_a, out_b)


def test_lidar_planarization_reduces_vertical_spread():
    rng = np.random.default_rng(9)
    points = rng.normal(size=(100, 3))
    cfg = LidarDegradationConfig(planar_z_std=0.0)

    out = apply_lidar_degradation(points, cfg, np.random.default_rng(9))

    assert np.std(out[:, 2]) < 1e-12
    assert np.allclose(out[:, :2], points[:, :2])
