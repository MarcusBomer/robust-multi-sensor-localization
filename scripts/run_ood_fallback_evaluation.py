#!/usr/bin/env python3
"""Evaluate OOD-aware MLP fallback using cached unified-protocol features."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "outputs" / ".mplconfig"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.imu_lidar.mlp import analytical_fusion_alpha, collect_training_samples, train_fusion_mlp
from msloc.imu_lidar.ood import MahalanobisOOD

from run_unified_evaluation import (  # noqa: E402
    ALL_SEQS,
    LOO_SPLITS,
    OUT_DIR,
    PROTOCOL,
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
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _write_table(results: dict[str, dict]) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{OOD-aware fallback fusion under fixed leave-one-record-out. "
        r"ATE(Sim3) is reported in metres; fallback rate is the percentage of frames "
        r"where the Mahalanobis OOD detector selected Analytical fusion instead of MLP.}",
        r"\label{tab:ood_fallback}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Test seq} & \textbf{Analytical} & \textbf{EKF} & \textbf{MLP (LOO)} & \textbf{OOD fallback} & \textbf{Fallback \%} \\",
        r"\midrule",
    ]
    for seq in ALL_SEQS:
        rseq = results[seq]
        fallback_rate = 100.0 * rseq["MLP-OOD fallback"]["fallback_rate"]
        lines.append(
            f"  {seq} & "
            f"{rseq['Analytical']['ate_sim3']:.2f} & "
            f"{rseq['EKF']['ate_sim3']:.2f} & "
            f"{rseq['MLP (cross)']['ate_sim3']:.2f} & "
            f"{rseq['MLP-OOD fallback']['ate_sim3']:.2f} & "
            f"{fallback_rate:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    table_path = TABLE_DIR / "table_ood_fallback.tex"
    table_path.write_text("\n".join(lines) + "\n")
    return table_path


def _write_seq06_diagnostic(cache: dict, mlp, ood: MahalanobisOOD) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features = np.asarray(cache["features"], dtype=np.float64)
    scores = ood.score_many(features)
    fallback = scores > ood.threshold

    alpha_mlp = np.asarray([mlp.forward_numpy(x) for x in features], dtype=np.float64)
    alpha_ana = np.asarray([
        min(
            analytical_fusion_alpha(
                cache["rmse"][i],
                rmse_low=0.3,
                rmse_high=1.5,
                t_imu=cache["t_imu"][i],
                t_icp=cache["t_icp"][i],
            ),
            0.5,
        )
        for i in range(len(features))
    ])
    alpha_used = np.where(fallback, alpha_ana, alpha_mlp)
    frame = np.arange(len(features))

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    axes[0].plot(frame, scores, color="#3366AA", linewidth=1.1, label="OOD score")
    axes[0].axhline(ood.threshold, color="#CC3311", linestyle="--", linewidth=1.0, label="95% train threshold")
    axes[0].fill_between(frame, 0, scores, where=fallback, color="#CC3311", alpha=0.18, label="fallback frames")
    axes[0].set_ylabel("Mahalanobis $d^2$")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(frame, alpha_mlp, color="#228833", linewidth=1.0, label="MLP alpha")
    axes[1].plot(frame, alpha_used, color="#AA3377", linewidth=1.0, label="used alpha")
    axes[1].scatter(frame[fallback], alpha_used[fallback], s=8, color="#CC3311", alpha=0.65, label="fallback")
    axes[1].set_xlabel("Frame index")
    axes[1].set_ylabel("Fusion weight alpha")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Distribution-shift stress record OOD-aware fallback diagnostics", fontsize=12)
    fig.tight_layout()
    fig_dir = OUT_DIR / "figures" / PROTOCOL
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "fig_ood_seq06.pdf"
    fig.savefig(fig_path, bbox_inches="tight", dpi=150)
    fig.savefig(fig_path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    return fig_path


def main() -> None:
    rng = np.random.default_rng(42)
    caches = {seq: collect_sequence(seq, rng, use_pt2plane=False) for seq in ALL_SEQS}

    all_results: dict[str, dict] = {}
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
            methods = {
                "Analytical": {"rmse_low": 0.3, "rmse_high": 1.5, "max_alpha": 0.5},
                "EKF": {"ekf_cfg": EKF_CFG},
                "MLP (cross)": {"mlp": mlp},
                "MLP-OOD fallback": {
                    "mlp": mlp,
                    "ood": ood,
                    "rmse_low": 0.3,
                    "rmse_high": 1.5,
                    "max_alpha": 0.5,
                },
            }
            T_IC = np.linalg.inv(cache["T_CI"])
            metrics = evaluate_methods(cache, methods, T_IC)
            all_results[test_seq] = metrics
            print(
                f"{split_name}/{test_seq}: "
                f"MLP={metrics['MLP (cross)']['ate_sim3']:.3f}m, "
                f"OOD={metrics['MLP-OOD fallback']['ate_sim3']:.3f}m, "
                f"fallback={100.0 * metrics['MLP-OOD fallback']['fallback_rate']:.1f}%"
            )
            if test_seq == "06":
                fig_path = _write_seq06_diagnostic(cache, mlp, ood)
                print(f"Saved -> {fig_path}")

    out_json = OUT_DIR / f"ood_fallback_results_{PROTOCOL}.json"
    out_json.write_text(json.dumps(_jsonable(all_results), indent=2))
    table_path = _write_table(all_results)
    print(f"Saved -> {out_json}")
    print(f"Saved -> {table_path}")


if __name__ == "__main__":
    main()
