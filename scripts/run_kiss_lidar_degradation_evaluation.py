#!/usr/bin/env python3
"""Controlled LiDAR degradation evaluation on the KISS-ICP mainline.

Unlike the OXTS degradation tables, this script modifies the point clouds before
KISS-ICP registration.  The degraded KISS poses are then fed through the same
DA-OGF fusion head, so the table directly tests rain/fog sparsity, range noise,
large-plane collapse, and corridor-like lateral-parallax loss under the journal
mainline frontend.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROTOCOL", "short")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.imu_lidar.degradation import DegradationConfig, LidarDegradationConfig
from msloc.imu_lidar.kiss_daogf import (
    KISS_CLEAN_MLP_LABEL,
    KISS_DAOGF_LABEL,
    KISS_LIDAR_LABEL,
    KISS_ROBUST_MLP_LABEL,
    prepare_kiss_cache,
    safe_cache_token,
)

from run_degradation_experiments import ALL_SEQS, LOO_SPLITS, MAX_FRAMES_MAP
from run_kiss_daogf_evaluation import (
    ACTIVE_AUGMENTATION_GRID,
    KISS_DAOGF_DEGRAD_DIR,
    OUT_DIR,
    PROTOCOL,
    TABLE_DIR,
    _collect_route_decisions,
    _eval_daogf,
    _eval_kiss_lidar,
    _eval_mlp,
    _jsonable,
    _save_cache,
    _train_clean_model,
    _train_robust_model,
    collect_kiss_degraded,
)
from run_kiss_icp_baseline import run_kiss_icp_sequence


DEFAULT_LIDAR_DEGRADATION_GRID = [
    ("Clean", LidarDegradationConfig()),
    ("Dropout 30\\%", LidarDegradationConfig(random_dropout_ratio=0.30)),
    ("Dropout 60\\%", LidarDegradationConfig(random_dropout_ratio=0.60)),
    ("Range noise 0.05 m", LidarDegradationConfig(range_noise_std=0.05)),
    ("Planar z 0.02 m", LidarDegradationConfig(planar_z_std=0.02)),
]
OPTIONAL_LIDAR_DEGRADATION_GRID = [
    ("Corridor lateral 0.25", LidarDegradationConfig(lateral_scale=0.25)),
]


def _active_lidar_degradation_grid() -> list[tuple[str, LidarDegradationConfig]]:
    grid = list(DEFAULT_LIDAR_DEGRADATION_GRID)
    if os.environ.get("KISS_LIDAR_INCLUDE_CORRIDOR", "0") == "1":
        grid.extend(OPTIONAL_LIDAR_DEGRADATION_GRID)
    return grid


def _cache_path(seq: str, label: str, cfg: LidarDegradationConfig) -> Path:
    n = MAX_FRAMES_MAP[PROTOCOL][seq]
    token = safe_cache_token(f"{label}_{repr(cfg)}")
    path = KISS_DAOGF_DEGRAD_DIR / "lidar"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"kiss_daogf_lidar_{seq}_n{n}_{token}.npz"


def _lidar_degraded_cache(
    seq: str,
    label: str,
    cfg: LidarDegradationConfig,
    base_cache: dict,
) -> dict:
    if repr(cfg) == "clean_lidar":
        return base_cache
    path = _cache_path(seq, label, cfg)
    if path.exists():
        data = dict(np.load(path, allow_pickle=True))
        list_keys = {"t_imu", "t_icp", "R_imu", "R_icp", "rmse", "features", "t_gt", "dt_list"}
        cache = {key: list(value) if key in list_keys else value for key, value in data.items()}
        frame = np.asarray(cache.get("cache_frame", ""))
        if frame.shape == () and str(frame.item()) == "camera":
            return cache

    poses = run_kiss_icp_sequence(seq, lidar_degradation=cfg)["poses"]
    cache = prepare_kiss_cache(base_cache, poses, output_camera_frame=True)
    cache["lidar_degradation"] = repr(cfg)
    _save_cache(path, cache)
    return cache


def _write_table(results: dict) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Controlled LiDAR degradation on the KISS-ICP mainline. Point clouds are degraded before KISS-ICP registration; values are mean ATE(Sim3) over the configured road records.}",
        r"\label{tab:kiss_lidar_degradation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{LiDAR condition} & \textbf{KISS-ICP} & \textbf{Clean MLP} & \textbf{Robust MLP} & \textbf{DA-OGF} & \textbf{DA fallback \%} \\",
        r"\midrule",
    ]
    summary = []
    for label, _cfg in results["_condition_grid"]:
        vals = {method: [] for method in [KISS_LIDAR_LABEL, KISS_CLEAN_MLP_LABEL, KISS_ROBUST_MLP_LABEL, KISS_DAOGF_LABEL]}
        fallback = []
        for seq in ALL_SEQS:
            metrics = results["by_condition"][label][seq]
            for method in vals:
                vals[method].append(metrics[method]["ate_sim3"])
            fallback.append(metrics[KISS_DAOGF_LABEL].get("fallback_rate", 0.0))
        row = {
            "condition": label,
            **{method: float(np.mean(v)) for method, v in vals.items()},
            "fallback_pct": 100.0 * float(np.mean(fallback)),
        }
        summary.append(row)
        lines.append(
            f"  {label} & {row[KISS_LIDAR_LABEL]:.2f} & {row[KISS_CLEAN_MLP_LABEL]:.2f} & "
            f"{row[KISS_ROBUST_MLP_LABEL]:.2f} & {row[KISS_DAOGF_LABEL]:.2f} & "
            f"{row['fallback_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_kiss_lidar_degradation.tex"
    path.write_text("\n".join(lines) + "\n")
    results["summary"] = summary
    return path


def _write_route_table(results: dict) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{DA-OGF route distribution under controlled LiDAR degradation. Values are frame percentages after KISS-ICP point-cloud degradation.}",
        r"\label{tab:kiss_lidar_degradation_routes}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{LiDAR condition} & \textbf{Clean MLP \%} & \textbf{Geometry guard \%} & \textbf{Gyro-bias guard \%} & \textbf{Navigation guard \%} & \textbf{Analytical \%} \\",
        r"\midrule",
    ]
    for label, _cfg in results["_condition_grid"]:
        counts = {
            "clean_mlp": 0,
            "geometry_guard": 0,
            "gyro_bias_guard": 0,
            "navigation_guard": 0,
            "analytical_fallback": 0,
        }
        total = 0
        for seq in ALL_SEQS:
            for _level, decisions in results["route_decisions"][label][seq].items():
                for item in decisions:
                    counts[item["strategy"]] = counts.get(item["strategy"], 0) + 1
                    total += 1
        total = max(total, 1)
        lines.append(
            f"  {label} & "
            f"{100.0 * counts.get('clean_mlp', 0) / total:.1f} & "
            f"{100.0 * counts.get('geometry_guard', 0) / total:.1f} & "
            f"{100.0 * counts.get('gyro_bias_guard', 0) / total:.1f} & "
            f"{100.0 * counts.get('navigation_guard', 0) / total:.1f} & "
            f"{100.0 * counts.get('analytical_fallback', 0) / total:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path = TABLE_DIR / "table_kiss_lidar_degradation_routes.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    rng = np.random.default_rng(0)
    degrad_rng = np.random.default_rng(42)

    clean_caches = {
        seq: collect_kiss_degraded(seq, "Clean", DegradationConfig(), rng, degrad_rng)
        for seq in ALL_SEQS
    }
    augmentation_caches = {}
    for seq in ALL_SEQS:
        for label, cfg in ACTIVE_AUGMENTATION_GRID:
            augmentation_caches[(seq, label)] = collect_kiss_degraded(seq, label, cfg, rng, degrad_rng)

    fold_models = {}
    for fold_name, train_seqs, test_seqs in LOO_SPLITS:
        clean_mlp, _clean_ood = _train_clean_model(train_seqs, clean_caches)
        robust_mlp, robust_ood = _train_robust_model(train_seqs, augmentation_caches)
        for seq in test_seqs:
            fold_models[seq] = {
                "fold": fold_name,
                "clean_mlp": clean_mlp,
                "robust_mlp": robust_mlp,
                "robust_ood": robust_ood,
            }

    condition_grid = _active_lidar_degradation_grid()
    results = {
        "description": "Controlled LiDAR degradation evaluated on degraded KISS-ICP poses.",
        "protocol": PROTOCOL,
        "conditions": [{"label": label, "config": repr(cfg)} for label, cfg in condition_grid],
        "_condition_grid": condition_grid,
        "optional_conditions": [label for label, _cfg in OPTIONAL_LIDAR_DEGRADATION_GRID],
        "by_condition": {},
        "route_decisions": {},
    }
    for label, cfg in condition_grid:
        results["by_condition"][label] = {}
        results["route_decisions"][label] = {}
        for seq in ALL_SEQS:
            cache = _lidar_degraded_cache(seq, label, cfg, clean_caches[seq])
            models = fold_models[seq]
            daogf = _eval_daogf(cache, models["clean_mlp"], models["robust_mlp"], models["robust_ood"])
            results["by_condition"][label][seq] = {
                KISS_LIDAR_LABEL: _eval_kiss_lidar(cache),
                KISS_CLEAN_MLP_LABEL: _eval_mlp(cache, models["clean_mlp"]),
                KISS_ROBUST_MLP_LABEL: _eval_mlp(cache, models["robust_mlp"]),
                KISS_DAOGF_LABEL: daogf,
            }
            results["route_decisions"][label][seq] = {
                "frames": _collect_route_decisions(cache, models["robust_ood"])
            }
            print(
                f"{label}/seq{seq}: "
                f"KISS={results['by_condition'][label][seq][KISS_LIDAR_LABEL]['ate_sim3']:.3f}m, "
                f"DA-OGF={daogf['ate_sim3']:.3f}m"
            )

    table_path = _write_table(results)
    route_table_path = _write_route_table(results)
    out_json = OUT_DIR / f"kiss_lidar_degradation_results_{PROTOCOL}.json"
    results.pop("_condition_grid", None)
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    print(f"Saved -> {out_json}")
    print(f"Saved -> {table_path}")
    print(f"Saved -> {route_table_path}")


if __name__ == "__main__":
    main()
