from pathlib import Path

import numpy as np

from msloc.imu_lidar.oxts import OxtsPacket
from msloc.kitti_protocol import (
    DEFAULT_EVAL_SEQS,
    KITTI_SEQUENCE_SPECS,
    config_paths,
    ground_truth_paths,
    loo_splits,
    max_frames_for_protocol,
)


def test_default_protocol_includes_new_dataset_sequences():
    assert DEFAULT_EVAL_SEQS == ("00", "01", "02", "04", "05", "06", "07")

    for seq in DEFAULT_EVAL_SEQS:
        spec = KITTI_SEQUENCE_SPECS[seq]
        assert spec.raw_sync_dir.endswith("_sync")
        assert spec.ground_truth == f"ground truth/{seq}.txt"
        assert spec.config_name == f"kitti_{seq}_imu_lidar.yaml"


def test_protocol_frame_caps_cover_short_and_long_sequences():
    short = max_frames_for_protocol("short")
    full = max_frames_for_protocol("full")

    assert short["00"] == 500
    assert short["04"] == 500
    assert full["00"] == 2000
    assert full["02"] == 2000
    assert full["04"] == 271


def test_protocol_helpers_return_paths_and_leave_one_record_out_splits():
    cfgs = config_paths(Path("/repo"))
    gts = ground_truth_paths()
    splits = loo_splits(DEFAULT_EVAL_SEQS)

    assert cfgs["01"] == Path("/repo/configs/kitti_01_imu_lidar.yaml")
    assert gts["02"] == "ground truth/02.txt"
    assert ("LOO-04", ["00", "01", "02", "05", "06", "07"], ["04"]) in splits
    assert len(splits) == len(DEFAULT_EVAL_SEQS)


def test_scene_profile_script_uses_expanded_dataset_protocol():
    from scripts import summarize_scene_profiles

    records = summarize_scene_profiles.RAW_RECORDS

    assert [seq for seq, _path in records] == list(DEFAULT_EVAL_SEQS)
    assert all("dataset" in str(path) for _seq, path in records)


def test_kiss_icp_baseline_caps_frames_to_ground_truth_length():
    from scripts.run_kiss_icp_baseline import _effective_frame_count

    assert _effective_frame_count(num_bins=279, num_gt=271, max_frames=500) == 271
    assert _effective_frame_count(num_bins=1170, num_gt=1101, max_frames=500) == 500


def test_navigation_scaffold_builds_cache_without_lidar_icp():
    from scripts.run_kiss_daogf_evaluation import _navigation_scaffold_from_oxts

    fields = [0.0 for _ in range(23)]
    fields[8] = 2.0  # vf
    packets = [OxtsPacket(*fields), OxtsPacket(*fields)]
    times = np.array([0.0, 0.5])
    gt = np.zeros((2, 3, 4), dtype=np.float64)
    gt[:, :3, :3] = np.eye(3)
    gt[1, 0, 3] = 1.0

    cache = _navigation_scaffold_from_oxts(
        packets,
        times,
        gt,
        T_CI=np.eye(4),
        degradation=None,
        degrad_rng=np.random.default_rng(0),
    )

    assert len(cache["t_imu"]) == 1
    assert np.allclose(cache["t_imu"][0], [1.0, 0.0, 0.0])
    assert np.allclose(cache["t_icp"][0], cache["t_imu"][0])
    assert np.allclose(cache["t_gt"][0], [1.0, 0.0, 0.0])
    assert cache["features"][0].shape == (6,)


def test_kiss_daogf_main_table_resizes_expanded_protocol():
    from scripts.run_kiss_daogf_evaluation import DEFAULT_TABLE_METHODS, _main_table_text

    results = {
        "clean": {
            seq: {
                method: {"ate_sim3": 1.0}
                for method in DEFAULT_TABLE_METHODS
            }
            for seq in DEFAULT_EVAL_SEQS
        }
    }

    table = _main_table_text(results, sequences=DEFAULT_EVAL_SEQS)

    assert r"\resizebox{\textwidth}{!}{%" in table
    assert r"\textbf{00}" in table
    assert "highway / sparse-structure stress" not in table


def test_kiss_lidar_degradation_cache_path_uses_protocol_sequences():
    from msloc.imu_lidar.degradation import LidarDegradationConfig
    from scripts.run_kiss_lidar_degradation_evaluation import _cache_path

    path = _cache_path("04", "Dropout 30\\%", LidarDegradationConfig(random_dropout_ratio=0.30))

    assert "kiss_daogf_lidar_04_n500" in path.name


def test_seed_stability_table_uses_dynamic_protocol_width(tmp_path, monkeypatch):
    from scripts import run_kiss_daogf_statistical_stability as stability

    monkeypatch.setattr(stability, "TABLE_DIR", tmp_path)
    summary = {}
    for method in [
        stability.KISS_CLEAN_MLP_LABEL,
        stability.KISS_ROBUST_MLP_LABEL,
        stability.KISS_DAOGF_LABEL,
    ]:
        summary[method] = {
            seq: {"mean": 1.0, "std": 0.1}
            for seq in stability.ALL_SEQS
        }
        summary[method]["overall"] = {"mean": 1.0, "std": 0.1}

    path = stability._write_table(summary)

    assert r"\begin{tabular}{@{}l" + "c" * (len(stability.ALL_SEQS) + 1) + r"@{}}" in path.read_text()
