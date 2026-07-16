import numpy as np
import warnings

from msloc.imu_lidar.mlp import train_fusion_mlp


def test_train_fusion_mlp_learns_simple_alpha_trend_without_scipy():
    X = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0.1, 0.8, 0.2, 0.9], dtype=np.float64)

    mlp = train_fusion_mlp(X, y, hidden=8, seed=3, epochs=600, lr=0.03, verbose=False)
    pred = np.asarray([mlp.forward_numpy(row) for row in X])

    assert float(np.mean((pred - y) ** 2)) < 0.08


def test_train_fusion_mlp_clips_extreme_features_without_runtime_warnings():
    X = np.asarray(
        [
            [1e308, 0.0, 0.0],
            [0.0, 1e308, 0.0],
            [1e308, 1e308, 0.0],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0.2, 0.8, 0.5], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mlp = train_fusion_mlp(X, y, hidden=4, seed=1, epochs=5, lr=0.01, verbose=False)
        pred = np.asarray([mlp.forward_numpy(row) for row in X])

    assert np.all(np.isfinite(pred))
