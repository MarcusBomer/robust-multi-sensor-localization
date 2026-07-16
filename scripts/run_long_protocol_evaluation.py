#!/usr/bin/env python3
"""Generate long-protocol method tables from cached unified features."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ["PROTOCOL"] = "full"
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "outputs" / ".mplconfig"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.imu_lidar.mlp import collect_training_samples, train_fusion_mlp
from msloc.imu_lidar.ood import MahalanobisOOD

from run_unified_evaluation import (  # noqa: E402
    ALL_SEQS,
    LOO_SPLITS,
    MAX_FRAMES_MAP,
    OUT_DIR,
    TABLE_DIR,
    collect_sequence,
    evaluate_methods,
)


EKF_CFG = {
    "vel_std": 0.1,
    "gyro_std": 0.005,
    "t_base": 0.3,
    "r_base": 0.05,
    "t_scale": 0.8,
    "r_scale": 0.15,
    "max_gain": 0.5,
}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _write_main_table(results: dict[str, dict]) -> Path:
    caption = (
        "Long-protocol LiDAR-IMU fusion results. "
        "Seq 00/05 use the first 2000 frames; Seq 06/07 use full 1101-frame sequences. "
        "ATE(Sim3) is reported in metres. MLP and OOD fallback use fixed 4-fold LOO."
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{tab:long_main_results}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Seq 00} & \textbf{Seq 05} & \textbf{Seq 06} & \textbf{Seq 07} \\",
        r"\midrule",
    ]
    for method in ["IMU Only", "ICP Only", "Analytical", "EKF", "MLP (cross)", "MLP-OOD fallback"]:
        vals = [f"{results[seq][method]['ate_sim3']:.2f}" for seq in ALL_SEQS]
        lines.append(f"  {method} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path = TABLE_DIR / "table_main_results.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_metrics_table(results: dict[str, dict]) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Long-protocol comprehensive metrics: ATE(Sim3), ATE(SE3 no-scale), and KITTI RPE.}",
        r"\label{tab:long_full_metrics}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"\textbf{Seq} & \textbf{Method} & \textbf{ATE$_{\text{Sim3}}$ (m)} & \textbf{ATE$_{\text{SE3}}$ (m)} & \textbf{RPE\textsubscript{t} (\%)} & \textbf{RPE\textsubscript{r} (°/100m)} \\",
        r"\midrule",
    ]
    for seq in ALL_SEQS:
        for method in ["IMU Only", "ICP Only", "Analytical", "EKF", "MLP (cross)", "MLP-OOD fallback"]:
            m = results[seq][method]
            lines.append(
                f"  {seq} & {method} & {m['ate_sim3']:.2f} & {m['ate_se3']:.2f} & "
                f"{m['rpe_t']:.2f} & {m['rpe_r']:.3f} \\\\"
            )
        lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path = TABLE_DIR / "table_full_metrics.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    rng = np.random.default_rng(42)
    caches = {seq: collect_sequence(seq, rng, use_pt2plane=False) for seq in ALL_SEQS}
    results: dict[str, dict] = {seq: {} for seq in ALL_SEQS}

    base_methods = {
        "IMU Only": {},
        "ICP Only": {},
        "Analytical": {"rmse_low": 0.3, "rmse_high": 1.5, "max_alpha": 0.5},
        "EKF": {"ekf_cfg": EKF_CFG},
    }
    for seq in ALL_SEQS:
        T_IC = np.linalg.inv(caches[seq]["T_CI"])
        results[seq].update(evaluate_methods(caches[seq], base_methods, T_IC))

    for split_name, train_seqs, test_seqs in LOO_SPLITS:
        X_rows, y_rows = [], []
        for seq in train_seqs:
            cache = caches[seq]
            X, y = collect_training_samples(
                cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"],
            )
            X_rows.append(X)
            y_rows.append(y)
        X_train = np.concatenate(X_rows)
        y_train = np.concatenate(y_rows)
        mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
        ood = MahalanobisOOD.fit(X_train, quantile=0.95)

        for test_seq in test_seqs:
            cache = caches[test_seq]
            T_IC = np.linalg.inv(cache["T_CI"])
            methods = {
                "MLP (cross)": {"mlp": mlp},
                "MLP-OOD fallback": {
                    "mlp": mlp,
                    "ood": ood,
                    "rmse_low": 0.3,
                    "rmse_high": 1.5,
                    "max_alpha": 0.5,
                },
            }
            results[test_seq].update(evaluate_methods(cache, methods, T_IC))
            print(
                f"{split_name}/{test_seq} n={MAX_FRAMES_MAP['full'][test_seq]}: "
                f"MLP={results[test_seq]['MLP (cross)']['ate_sim3']:.3f}m, "
                f"OOD={results[test_seq]['MLP-OOD fallback']['ate_sim3']:.3f}m"
            )

    out_json = OUT_DIR / "long_protocol_results_full.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    main_table = _write_main_table(results)
    metrics_table = _write_metrics_table(results)
    print(f"Saved -> {out_json}")
    print(f"Saved -> {main_table}")
    print(f"Saved -> {metrics_table}")


if __name__ == "__main__":
    main()
