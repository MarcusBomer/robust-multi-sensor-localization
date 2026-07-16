#!/usr/bin/env python3
"""External non-road validation on a Hilti 2021 ROS bag.

The Hilti bag is used as a difficult indoor/non-road geometry stress case.  To
keep the experiment scoped to the current LiDAR-IMU fusion framework, the motion
prior is a controlled Vicon-derived prior with small translation noise; ICP is
computed from the Ouster scans in the bag, and the MLP/OOD models are trained on
KITTI only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROTOCOL", "short")
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "outputs" / ".mplconfig"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.datasets.hilti import collect_hilti_cache
from msloc.evaluation import chain_poses, compute_metrics
from msloc.imu_lidar.degradation import DegradationConfig
from msloc.imu_lidar.mlp import blend_SE3
from msloc.imu_lidar.robust_training import guarded_mlp_deltas

from run_degradation_experiments import ALL_SEQS, OUT_DIR, TABLE_DIR
from run_degradation_experiments import collect_degraded, evaluate_fusion
from run_robust_training_evaluation import AUGMENTATION_GRID
from run_robust_training_evaluation import _train_clean_model, _train_robust_model


HILTI_BAG = REPO / "uzh_tracking_area_run2.bag"
HILTI_CACHE_DIR = OUT_DIR / "cache" / "hilti"
HILTI_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _train_kitti_external_models(max_samples_per_condition: int):
    rng = np.random.default_rng(0)
    degrad_rng = np.random.default_rng(42)
    clean_caches = {
        seq: collect_degraded(seq, rng, DegradationConfig(), degrad_rng) for seq in ALL_SEQS
    }
    augmentation_caches = {}
    for seq in ALL_SEQS:
        for label, cfg in AUGMENTATION_GRID:
            augmentation_caches[(seq, label)] = collect_degraded(seq, rng, cfg, degrad_rng)
    _clean_mlp, clean_ood = _train_clean_model(ALL_SEQS, clean_caches)
    robust_mlp, _robust_ood = _train_robust_model(
        ALL_SEQS,
        augmentation_caches,
        max_samples_per_condition=max_samples_per_condition,
    )
    return robust_mlp, clean_ood


def _evaluate_guarded(cache: dict, mlp, ood) -> dict:
    deltas, fallback_rate = guarded_mlp_deltas(cache, mlp, ood)
    poses = chain_poses(deltas, cache["T_CI"])
    metrics = compute_metrics(poses, cache["T_WC_gt"])
    metrics["fallback_rate"] = fallback_rate
    return metrics


def _evaluate_geometry_guarded(cache: dict, mlp, ood) -> dict:
    deltas = []
    fallback_count = 0
    for i, feature in enumerate(cache["features"]):
        if ood.is_ood(feature):
            R, t = cache["R_icp"][i], cache["t_icp"][i]
            fallback_count += 1
        else:
            alpha = mlp.forward_numpy(feature)
            R, t = blend_SE3(
                R_imu=cache["R_imu"][i],
                t_imu=cache["t_imu"][i],
                R_icp=cache["R_icp"][i],
                t_icp=cache["t_icp"][i],
                alpha=alpha,
            )
        deltas.append((R, t))
    poses = chain_poses(deltas, cache["T_CI"])
    metrics = compute_metrics(poses, cache["T_WC_gt"])
    metrics["fallback_rate"] = fallback_count / max(len(cache["features"]), 1)
    return metrics


def _evaluate_mlp(cache: dict, mlp) -> dict:
    deltas = []
    for i, feature in enumerate(cache["features"]):
        alpha = mlp.forward_numpy(feature)
        R, t = blend_SE3(
            R_imu=cache["R_imu"][i],
            t_imu=cache["t_imu"][i],
            R_icp=cache["R_icp"][i],
            t_icp=cache["t_icp"][i],
            alpha=alpha,
        )
        deltas.append((R, t))
    return compute_metrics(chain_poses(deltas, cache["T_CI"]), cache["T_WC_gt"])


def _write_table(results: dict) -> Path:
    row = results["metrics"]
    fallback = 100.0 * row["DA-OGF"]["fallback_rate"]
    geo_fallback = 100.0 * row["DA-OGF-Geo"]["fallback_rate"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Hilti 2021困难非道路场景外部验证。数值为300帧前缀上的ATE(SE3，无尺度对齐)；"
        r"MLP/OOD模型仅由KITTI训练得到。}",
        r"\label{tab:hilti_external}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Frames} & \textbf{Prior} & "
        r"\textbf{ICP} & \textbf{Analytical} & \textbf{EKF} & "
        r"\textbf{Robust MLP} & \textbf{DA-OGF} & \textbf{DA-OGF-Geo} \\",
        r"\midrule",
        f"  Hilti UZH Tracking Area Run2 & {results['frames']} & "
        f"{row['Motion Prior']['ate_se3']:.2f} & {row['ICP Only']['ate_se3']:.2f} & "
        f"{row['Analytical']['ate_se3']:.2f} & {row['EKF']['ate_se3']:.2f} & "
        f"{row['KITTI Robust MLP']['ate_se3']:.2f} & "
        f"{row['DA-OGF']['ate_se3']:.2f} ({fallback:.0f}\\%) & "
        f"{row['DA-OGF-Geo']['ate_se3']:.2f} ({geo_fallback:.0f}\\%) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
    ]
    path = TABLE_DIR / "table_hilti_external.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    max_scans = int(os.environ.get("HILTI_MAX_SCANS", "300"))
    max_points = int(os.environ.get("HILTI_MAX_POINTS", "2048"))
    icp_iterations = int(os.environ.get("HILTI_ICP_ITERATIONS", "6"))
    prior_noise_std = float(os.environ.get("HILTI_PRIOR_NOISE_STD", "0.05"))
    max_samples = int(os.environ.get("ROBUST_MAX_SAMPLES_PER_CONDITION", "300"))
    rng = np.random.default_rng(7)

    cache_path = HILTI_CACHE_DIR / (
        f"uzh_tracking_area_run2_n{max_scans}_p{max_points}_"
        f"it{icp_iterations}_noise{prior_noise_std:.3f}.npz"
    )
    cache = collect_hilti_cache(
        HILTI_BAG,
        cache_path=cache_path,
        max_scans=max_scans,
        max_points=max_points,
        icp_iterations=icp_iterations,
        prior_noise_std=prior_noise_std,
        rng=rng,
    )
    robust_mlp, clean_ood = _train_kitti_external_models(max_samples)
    metrics = {
        "Motion Prior": compute_metrics(evaluate_fusion(cache, "IMU Only"), cache["T_WC_gt"]),
        "ICP Only": compute_metrics(evaluate_fusion(cache, "ICP Only"), cache["T_WC_gt"]),
        "Analytical": compute_metrics(evaluate_fusion(cache, "Analytical"), cache["T_WC_gt"]),
        "EKF": compute_metrics(evaluate_fusion(cache, "EKF"), cache["T_WC_gt"]),
        "KITTI Robust MLP": _evaluate_mlp(cache, robust_mlp),
        "DA-OGF": _evaluate_guarded(cache, robust_mlp, clean_ood),
        "DA-OGF-Geo": _evaluate_geometry_guarded(cache, robust_mlp, clean_ood),
    }
    results = {
        "bag": str(HILTI_BAG),
        "frames": int(len(cache["T_WC_gt"])),
        "deltas": int(len(cache["t_imu"])),
        "max_points": max_points,
        "icp_iterations": icp_iterations,
        "prior_noise_std_m": prior_noise_std,
        "mean_icp_rmse": float(np.mean(cache["rmse"])),
        "metrics": metrics,
    }
    table_path = _write_table(results)
    out_json = OUT_DIR / "hilti_external_results_short.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    print(json.dumps(_jsonable(results), indent=2))
    print(f"Saved -> {out_json}")
    print(f"Saved -> {table_path}")


if __name__ == "__main__":
    main()
