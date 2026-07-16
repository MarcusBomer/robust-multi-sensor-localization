import json
from pathlib import Path

import numpy as np
import pytest

from msloc.io.poses import save_kitti_poses_txt
from msloc.reporting.external_baselines import ExternalBaselineInput
from msloc.reporting.external_baselines import evaluate_external_baseline
from msloc.reporting.external_baselines import load_external_poses
from msloc.reporting.external_baselines import write_external_baseline_results


def _poses(xs: list[float]) -> np.ndarray:
    poses = np.zeros((len(xs), 3, 4), dtype=np.float64)
    poses[:, :3, :3] = np.eye(3)
    for i, x in enumerate(xs):
        poses[i, 0, 3] = x
    return poses


def test_load_external_poses_supports_kitti_and_tum_files(tmp_path: Path):
    kitti_path = tmp_path / "pred_kitti.txt"
    save_kitti_poses_txt(kitti_path, _poses([0.0, 1.0, 2.0]))

    tum_path = tmp_path / "pred_tum.txt"
    tum_path.write_text(
        "\n".join(
            [
                "0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0",
                "0.1 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
                "0.2 2.0 0.0 0.0 0.0 0.0 0.0 1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert load_external_poses(kitti_path, fmt="kitti").shape == (3, 3, 4)
    tum = load_external_poses(tum_path, fmt="tum")
    assert tum.shape == (3, 3, 4)
    assert np.allclose(tum[:, 0, 3], [0.0, 1.0, 2.0])


def test_evaluate_external_baseline_aggregates_sequence_metrics(tmp_path: Path):
    gt00 = tmp_path / "00_gt.txt"
    gt01 = tmp_path / "01_gt.txt"
    pred00 = tmp_path / "00_fastlio.txt"
    pred01 = tmp_path / "01_fastlio.txt"
    save_kitti_poses_txt(gt00, _poses([0.0, 1.0, 2.0, 3.0]))
    save_kitti_poses_txt(gt01, _poses([0.0, 1.0, 2.0, 3.0]))
    save_kitti_poses_txt(pred00, _poses([0.0, 1.0, 2.0, 3.0]))
    save_kitti_poses_txt(pred01, _poses([0.0, 1.1, 1.8, 3.2]))

    result = evaluate_external_baseline(
        ExternalBaselineInput(
            method="FAST-LIO2",
            protocol="short",
            pose_paths={"00": pred00, "01": pred01},
            ground_truth_paths={"00": gt00, "01": gt01},
            frame_caps={"00": 500, "01": 500},
            pose_format="kitti",
            notes="unit-test import",
        )
    )

    assert result["method"] == "FAST-LIO2"
    assert result["status"] == "reported"
    assert set(result["per_sequence"]) == {"00", "01"}
    assert result["per_sequence"]["00"]["ate_sim3"] < 1e-9
    assert result["mean_ate_sim3"] > 0.0
    assert result["worst_sequence"] == "01"
    assert result["notes"] == "unit-test import"


def test_write_external_baseline_results_reads_manifest_and_writes_json(tmp_path: Path):
    gt = tmp_path / "00_gt.txt"
    pred = tmp_path / "00_lio_sam.txt"
    manifest = tmp_path / "manifest.json"
    out = tmp_path / "strong_baselines_short.json"
    save_kitti_poses_txt(gt, _poses([0.0, 1.0, 2.0]))
    save_kitti_poses_txt(pred, _poses([0.0, 1.0, 2.0]))
    manifest.write_text(
        json.dumps(
            {
                "protocol": "short",
                "baselines": [
                    {
                        "method": "LIO-SAM",
                        "pose_format": "kitti",
                        "notes": "exported from ROS bag",
                        "sequences": {"00": str(pred)},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = write_external_baseline_results(
        manifest,
        out,
        ground_truth_paths={"00": gt},
        frame_caps={"00": 500},
    )

    assert out.exists()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == payload
    assert saved["baselines"][0]["method"] == "LIO-SAM"
    assert saved["baselines"][0]["mean_ate_sim3"] < 1e-9


def test_import_external_baseline_cli_writes_protocol_output(tmp_path: Path):
    from scripts.import_external_baseline_results import main

    gt_root = tmp_path / "repo_like"
    gt_dir = gt_root / "ground truth"
    gt_dir.mkdir(parents=True)
    pred = tmp_path / "00_fastlio.txt"
    manifest = tmp_path / "manifest.json"
    out = tmp_path / "strong_baselines_short.json"
    save_kitti_poses_txt(gt_dir / "00.txt", _poses([0.0, 1.0, 2.0]))
    save_kitti_poses_txt(pred, _poses([0.0, 1.0, 2.0]))
    manifest.write_text(
        json.dumps(
            {
                "protocol": "short",
                "baselines": [
                    {
                        "method": "FAST-LIO2",
                        "pose_format": "kitti",
                        "sequences": {"00": str(pred)},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert main(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(out),
            "--ground-truth-root",
            str(gt_root),
        ]
    ) == 0

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["baselines"][0]["method"] == "FAST-LIO2"
    assert saved["baselines"][0]["per_sequence"]["00"]["frames"] == 3


def test_evaluate_external_baseline_requires_pose_for_every_ground_truth_sequence(tmp_path: Path):
    gt00 = tmp_path / "00_gt.txt"
    gt01 = tmp_path / "01_gt.txt"
    pred00 = tmp_path / "00_pred.txt"
    save_kitti_poses_txt(gt00, _poses([0.0, 1.0]))
    save_kitti_poses_txt(gt01, _poses([0.0, 1.0]))
    save_kitti_poses_txt(pred00, _poses([0.0, 1.0]))

    with pytest.raises(ValueError, match="missing external pose path"):
        evaluate_external_baseline(
            ExternalBaselineInput(
                method="FAST-LIO2",
                protocol="short",
                pose_paths={"00": pred00},
                ground_truth_paths={"00": gt00, "01": gt01},
                frame_caps={"00": 500, "01": 500},
            )
        )
