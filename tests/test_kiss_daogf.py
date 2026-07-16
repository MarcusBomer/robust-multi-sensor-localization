import numpy as np

from msloc.imu_lidar.kiss_daogf import KISS_LIDAR_LABEL
from msloc.imu_lidar.kiss_daogf import cache_uses_kiss
from msloc.imu_lidar.kiss_daogf import ensure_kiss_cache
from msloc.imu_lidar.kiss_daogf import primary_method_names
from msloc.imu_lidar.kiss_daogf import prepare_kiss_cache
from msloc.imu_lidar.kiss_daogf import safe_cache_token
from msloc.imu_lidar.degradation import DegradationConfig
from msloc.imu_lidar.rotation import rotvec_to_matrix
from scripts import run_kiss_daogf_evaluation as kiss_eval
from scripts.run_kiss_daogf_evaluation import _collect_route_decisions
from scripts.run_kiss_daogf_evaluation import _main_table_text
from scripts.run_kiss_daogf_evaluation import _metric_summary_table_text


class _NoOOD:
    threshold = 1.0

    def score(self, _feature):
        return 0.0


def _pose(x: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = x
    return T[:3, :4]


def test_primary_method_names_do_not_expose_legacy_icp_only():
    names = primary_method_names()

    assert KISS_LIDAR_LABEL in names
    assert all("ICP Only" not in name for name in names)


def test_cache_uses_kiss_accepts_numpy_scalar_metadata():
    cache = {"lidar_frontend": np.asarray("kiss_icp", dtype=object)}

    assert cache_uses_kiss(cache)


def test_safe_cache_token_removes_path_separators_and_latex_noise():
    token = safe_cache_token(r"$\sigma=0.01$ m/s")

    assert "/" not in token
    assert "\\" not in token
    assert token == "sigma_0.01_m_s"


def test_ensure_kiss_cache_rejects_legacy_frontend():
    cache = {"lidar_frontend": "scan_to_scan_icp"}

    try:
        ensure_kiss_cache(cache)
    except ValueError as exc:
        assert "KISS-ICP" in str(exc)
    else:
        raise AssertionError("legacy ICP cache should not be accepted")


def test_prepare_kiss_cache_replaces_legacy_lidar_branch():
    base = {
        "t_imu": [np.array([1.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "t_icp": [np.zeros(3)],
        "R_icp": [np.eye(3)],
        "rmse": [9.0],
        "features": [np.zeros(6)],
        "dt_list": [1.0],
        "T_CI": np.eye(4),
    }

    out = prepare_kiss_cache(base, np.stack([_pose(0.0), _pose(2.0)]))

    assert cache_uses_kiss(out)
    assert np.allclose(out["t_icp"][0], np.array([2.0, 0.0, 0.0]))


def test_collect_kiss_degraded_upgrades_stale_quality_cache_without_rebuilding(monkeypatch, tmp_path):
    cfg = DegradationConfig()
    seq = "XX"
    monkeypatch.setitem(kiss_eval.MAX_FRAMES_MAP[kiss_eval.PROTOCOL], seq, 2)
    monkeypatch.setattr(kiss_eval, "KISS_DAOGF_DEGRAD_DIR", tmp_path)
    cache_path = tmp_path / (
        f"kiss_daogf_{seq}_n2_{safe_cache_token('Clean')}_{safe_cache_token(repr(cfg))}.npz"
    )
    stale_cache = {
        "t_imu": [np.array([1.0, 0.0, 0.0])],
        "R_imu": [np.eye(3)],
        "t_icp": [np.zeros(3)],
        "R_icp": [np.eye(3)],
        "rmse": [9.0],
        "features": [np.zeros(6)],
        "dt_list": [1.0],
        "t_gt": [np.array([2.0, 0.0, 0.0])],
        "T_CI": np.eye(4),
        "T_WC_gt": np.repeat(np.eye(4)[None, :, :], 2, axis=0),
        "cache_frame": np.asarray(kiss_eval.EXPECTED_KISS_CACHE_FRAME, dtype=object),
        "lidar_frontend": np.asarray("kiss_icp", dtype=object),
    }
    kiss_eval._save_cache(cache_path, stale_cache)

    def fail_if_rebuilt(*_args, **_kwargs):
        raise AssertionError("stale cache should be upgraded without rebuilding raw OXTS scaffold")

    monkeypatch.setattr(kiss_eval, "_collect_navigation_scaffold", fail_if_rebuilt)
    monkeypatch.setattr(kiss_eval, "_kiss_poses", lambda _seq: np.stack([_pose(0.0), _pose(2.0)]))
    monkeypatch.setattr(
        kiss_eval,
        "_kiss_quality",
        lambda _seq: {"registration_rmse": np.array([0.2]), "fitness": np.array([0.9])},
    )

    upgraded = kiss_eval.collect_kiss_degraded(
        seq,
        "Clean",
        cfg,
        np.random.default_rng(0),
        np.random.default_rng(1),
    )

    assert np.allclose(upgraded["rmse"], np.array([0.2]))
    assert np.allclose(upgraded["kiss_quality_fitness"], np.array([0.9]))
    assert cache_uses_kiss(upgraded)


def test_collect_route_decisions_counts_gyro_bias_guard_as_fallback():
    dt = 0.1
    cache = {
        "features": [np.array([0.4, 0.42, 0.2, 0.0, 0.4, dt])],
        "R_imu": [np.eye(3)],
        "R_icp": [rotvec_to_matrix(np.array([0.0, 0.0, 0.05 * dt]))],
        "dt_list": [dt],
    }

    decisions = _collect_route_decisions(cache, _NoOOD(), degradation_truth="gyro_bias")

    assert decisions[0]["degradation"] == "gyro_bias"
    assert decisions[0]["strategy"] == "gyro_bias_guard"
    assert decisions[0]["decision"] == "fallback"


def test_main_table_text_includes_mean_column():
    results = {
        "clean": {
            "00": {"OXTS/IMU Only": {"ate_sim3": 1.0}, KISS_LIDAR_LABEL: {"ate_sim3": 0.4}},
            "05": {"OXTS/IMU Only": {"ate_sim3": 2.0}, KISS_LIDAR_LABEL: {"ate_sim3": 0.6}},
        }
    }

    table = _main_table_text(results, methods=["OXTS/IMU Only", KISS_LIDAR_LABEL], sequences=["00", "05"])

    assert "\\textbf{Mean}" in table
    assert "OXTS/IMU Only & 1.00 & 2.00 & 1.50" in table
    assert "KISS-ICP LiDAR & 0.40 & 0.60 & 0.50" in table


def test_metric_summary_table_text_reports_se3_rpe_and_scale():
    results = {
        "clean": {
            "00": {
                KISS_LIDAR_LABEL: {
                    "ate_sim3": 0.4,
                    "ate_se3": 0.5,
                    "rpe_t": 1.2,
                    "rpe_r": 0.8,
                    "sim3_scale": 0.99,
                }
            },
            "05": {
                KISS_LIDAR_LABEL: {
                    "ate_sim3": 0.6,
                    "ate_se3": 0.7,
                    "rpe_t": 1.4,
                    "rpe_r": 1.0,
                    "sim3_scale": 1.01,
                }
            },
        }
    }

    table = _metric_summary_table_text(results, methods=[KISS_LIDAR_LABEL], sequences=["00", "05"])

    assert "ATE(SE3)" in table
    assert "RPE_t" in table
    assert "RPE_r" in table
    assert "Scale" in table
    assert "KISS-ICP LiDAR & 0.50 & 0.60 & 1.30 & 0.90 & 1.000" in table
