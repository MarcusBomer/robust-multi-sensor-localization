import numpy as np

from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.metrics.alignment import apply_sim3, umeyama_sim3
from msloc.metrics.ate import ate_rmse


def test_umeyama_recovers_known_similarity():
    rng = np.random.default_rng(0)
    n = 50
    r_true = rotvec_to_matrix(rng.normal(size=3))
    t_true = rng.normal(scale=5.0, size=3)
    s_true = float(rng.uniform(0.7, 1.3))
    src = rng.normal(scale=10.0, size=(n, 3))
    dst = apply_sim3(src, s_true, r_true, t_true)

    s_hat, r_hat, t_hat = umeyama_sim3(src, dst, with_scale=True)
    recon = apply_sim3(src, s_hat, r_hat, t_hat)
    assert np.allclose(recon, dst, atol=1e-6, rtol=1e-6)
    assert np.isclose(s_hat, s_true, rtol=1e-4, atol=1e-4)
    rmse, _info = ate_rmse(src, dst, with_scale=True)
    assert rmse < 1e-6


def test_ate_rmse_near_zero_for_identical_tracks():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.float64)
    rmse, info = ate_rmse(xyz, xyz.copy(), with_scale=True)
    assert rmse < 1e-9
    assert np.isclose(info["alignment_scale"], 1.0, rtol=0, atol=1e-6)
