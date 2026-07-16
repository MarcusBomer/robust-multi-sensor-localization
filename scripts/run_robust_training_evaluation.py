#!/usr/bin/env python3
"""Evaluate degradation-aware training for the MLP fusion head.

The protocol is fixed leave-one-sequence-out.  The clean-only MLP trains on
clean samples from the three training sequences.  The robust MLP trains on the
same sequences plus three representative degradation conditions:
velocity noise sigma=0.05 m/s, gyro bias b=0.05 rad/s, and GPS dropout 30s/10s.
No samples from the held-out test sequence are used for training.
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

from msloc.evaluation import chain_poses, compute_metrics
from msloc.imu_lidar.degradation import DegradationConfig
from msloc.imu_lidar.mlp import collect_training_samples, train_fusion_mlp
from msloc.imu_lidar.navigation_fault import run_adaptive_kf, run_fault_aware_ekf
from msloc.imu_lidar.navigation_fault import summarize_detection_quality
from msloc.imu_lidar.degradation_routing import route_da_ogf
from msloc.imu_lidar.ood import MahalanobisOOD
from msloc.imu_lidar.robust_training import (
    collect_balanced_training_samples,
    guarded_mlp_deltas,
    is_velocity_dropout_signature,
    summarize_ablation_results,
)

from run_degradation_experiments import (  # noqa: E402
    ALL_SEQS,
    DEGRAD_GRIDS,
    FIG_DIR,
    LOO_SPLITS,
    OUT_DIR,
    TABLE_DIR,
    collect_degraded,
    evaluate_fusion,
)


AUGMENTATION_GRID = [
    ("Clean", DegradationConfig()),
    ("vel_noise_0.05", DegradationConfig(vel_noise_std=0.05)),
    ("gyro_bias_0.05", DegradationConfig(gyro_bias=0.05)),
    ("gps_dropout_30s10s", DegradationConfig(gps_dropout_interval=30.0, gps_dropout_duration=10.0)),
]

DA_OGF_ABLATION_SCENARIOS = {
    "Clean": [("Velocity Noise", "Clean")],
    "Velocity noise": [
        ("Velocity Noise", r"$\sigma=0.01$ m/s"),
        ("Velocity Noise", r"$\sigma=0.05$ m/s"),
        ("Velocity Noise", r"$\sigma=0.10$ m/s"),
    ],
    "Gyro bias": [
        ("Gyro Bias", "b=0.01 rad/s"),
        ("Gyro Bias", "b=0.05 rad/s"),
        ("Gyro Bias", "b=0.10 rad/s"),
    ],
    "GPS/OXTS dropout": [
        ("GPS Dropout", "30s/5s"),
        ("GPS Dropout", "30s/10s"),
        ("GPS Dropout", "30s/20s"),
    ],
    "All degraded": [
        ("Velocity Noise", r"$\sigma=0.01$ m/s"),
        ("Velocity Noise", r"$\sigma=0.05$ m/s"),
        ("Velocity Noise", r"$\sigma=0.10$ m/s"),
        ("Gyro Bias", "b=0.01 rad/s"),
        ("Gyro Bias", "b=0.05 rad/s"),
        ("Gyro Bias", "b=0.10 rad/s"),
        ("GPS Dropout", "30s/5s"),
        ("GPS Dropout", "30s/10s"),
        ("GPS Dropout", "30s/20s"),
    ],
}

DA_OGF_ABLATION_METHODS = [
    "clean_mlp",
    "clean_ood",
    "robust_mlp",
    "robust_ood_naive",
    "da_ogf",
]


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


def _train_clean_model(train_seqs: list[str], clean_caches: dict[str, dict]):
    X_rows, y_rows = [], []
    for seq in train_seqs:
        cache = clean_caches[seq]
        X, y = collect_training_samples(cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"])
        X_rows.append(X)
        y_rows.append(y)
    X_train = np.concatenate(X_rows)
    y_train = np.concatenate(y_rows)
    mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
    ood = MahalanobisOOD.fit(X_train, quantile=0.95)
    return mlp, ood


def _train_robust_model(
    train_seqs: list[str],
    all_caches: dict[tuple[str, str], dict],
    *,
    max_samples_per_condition: int,
):
    condition_caches = {}
    for seq in train_seqs:
        for label, _cfg in AUGMENTATION_GRID:
            condition_caches[f"{seq}:{label}"] = all_caches[(seq, label)]
    X_train, y_train = collect_balanced_training_samples(
        condition_caches,
        max_samples_per_condition=max_samples_per_condition,
    )
    mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
    ood = MahalanobisOOD.fit(X_train, quantile=0.95)
    return mlp, ood


def _evaluate_model(cache: dict, mlp) -> dict:
    poses = evaluate_fusion(cache, "MLP", mlp=mlp)
    return compute_metrics(poses, cache["T_WC_gt"])


def _evaluate_navigation_baseline(cache: dict, method: str) -> dict:
    if method == "fault_aware_ekf":
        poses, diagnostics = run_fault_aware_ekf(cache)
    elif method == "adaptive_kf":
        poses, diagnostics = run_adaptive_kf(cache)
    else:
        raise ValueError(f"unknown navigation baseline: {method}")
    metrics = compute_metrics(poses, cache["T_WC_gt"])
    metrics.update(diagnostics)
    return metrics


def _evaluate_guarded_model(
    cache: dict,
    mlp,
    ood: MahalanobisOOD,
    *,
    bypass_ood=None,
) -> dict:
    deltas, fallback_rate = guarded_mlp_deltas(
        cache,
        mlp,
        ood,
        bypass_ood=bypass_ood,
    )
    poses = chain_poses(deltas, cache["T_CI"])
    metrics = compute_metrics(poses, cache["T_WC_gt"])
    metrics["fallback_rate"] = fallback_rate
    return metrics


def _collect_da_ogf_decisions(cache: dict, ood: MahalanobisOOD) -> list[dict[str, str]]:
    decisions = []
    for feature in cache["features"]:
        routed = route_da_ogf(feature, ood_detector=ood)
        known_dropout = is_velocity_dropout_signature(feature)
        if known_dropout:
            decision = "known_dropout"
        elif ood.is_ood(np.asarray(feature, dtype=np.float64)):
            decision = "fallback"
        else:
            decision = "mlp"
        decisions.append(
            {
                "truth": "dropout" if known_dropout else "clean",
                "decision": decision,
                "degradation": routed.degradation.value,
                "strategy": routed.strategy.value,
            }
        )
    return decisions


def _condition_mean(results: dict, group: str, level: str, method: str) -> float:
    vals = [
        results["by_condition"][group][level][seq][method]["ate_sim3"]
        for seq in ALL_SEQS
    ]
    return float(np.mean(vals))


def _write_table(results: dict) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Degradation-aware OOD-guarded fusion under fixed LOO. "
        r"Values are mean ATE(Sim3) over the configured KITTI records. Clean-only trains only "
        r"on clean samples; Robust trains on clean plus representative degraded samples; "
        r"DA-OGF combines Robust MLP with Mahalanobis OOD fallback to Analytical fusion, "
        r"while routing known velocity-dropout signatures to the robust branch. "
        r"Negative $\Delta$ indicates improvement over clean-only MLP.}",
        r"\label{tab:robust_training}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Degradation} & \textbf{Level} & \textbf{Clean-only MLP} & \textbf{Robust MLP} & \textbf{DA-OGF} & \textbf{$\Delta_{\text{DA}}$ \%} & \textbf{Fallback \%} \\",
        r"\midrule",
    ]
    for group, grid in DEGRAD_GRIDS.items():
        for level, _cfg in grid:
            clean = _condition_mean(results, group, level, "clean_mlp")
            robust = _condition_mean(results, group, level, "robust_mlp")
            guarded = _condition_mean(results, group, level, "da_ogf")
            fallback = 100.0 * float(np.mean([
                results["by_condition"][group][level][seq]["da_ogf"]["fallback_rate"]
                for seq in ALL_SEQS
            ]))
            delta = (guarded - clean) / clean * 100.0 if clean > 0 else 0.0
            lines.append(
                f"  {group} & {level} & {clean:.2f} & {robust:.2f} & "
                f"{guarded:.2f} & {delta:+.1f} & {fallback:.1f} \\\\"
            )
        lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_robust_training.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_ablation_table(results: dict) -> Path:
    rows = summarize_ablation_results(
        results,
        scenario_groups=DA_OGF_ABLATION_SCENARIOS,
        methods=DA_OGF_ABLATION_METHODS,
        sequences=ALL_SEQS,
        fallback_method="da_ogf",
    )
    labels = {
        "clean_mlp": "Clean MLP",
        "clean_ood": "Clean+OOD",
        "robust_mlp": "Robust MLP",
        "robust_ood_naive": "Robust+OOD",
        "da_ogf": "DA-OGF",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption[DA-OGF component ablation]{DA-OGF component ablation under fixed LOO. "
        r"Values are mean ATE(Sim3); DA fallback is the fraction routed to analytical fusion "
        r"after applying the known-dropout bypass.}",
        r"\label{tab:da_ogf_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Clean MLP} & \textbf{Clean+OOD} & "
        r"\textbf{Robust MLP} & \textbf{Robust+OOD} & \textbf{DA-OGF} & "
        r"\textbf{$\Delta_{\text{DA}}$ \%} & \textbf{DA fallback \%} \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"  {row['scenario']} & "
            f"{row['clean_mlp']:.2f} & {row['clean_ood']:.2f} & "
            f"{row['robust_mlp']:.2f} & {row['robust_ood_naive']:.2f} & "
            f"{row['da_ogf']:.2f} & {row['delta_vs_clean_pct']:+.1f} & "
            f"{row['fallback_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_da_ogf_ablation.tex"
    path.write_text("\n".join(lines) + "\n")
    results["ablation_summary"] = [
        {
            **{"scenario": row["scenario"]},
            **{labels.get(method, method): row[method] for method in DA_OGF_ABLATION_METHODS},
            "delta_vs_clean_pct": row["delta_vs_clean_pct"],
            "fallback_pct": row["fallback_pct"],
        }
        for row in rows
    ]
    return path


def _scenario_mean(results: dict, refs: list[tuple[str, str]], method: str) -> float:
    vals = [
        results["by_condition"][group][level][seq][method]["ate_sim3"]
        for group, level in refs
        for seq in ALL_SEQS
    ]
    return float(np.mean(vals))


def _write_navigation_fault_table(results: dict) -> Path:
    scenarios = {
        "Clean": [("Velocity Noise", "Clean")],
        "Velocity noise": DA_OGF_ABLATION_SCENARIOS["Velocity noise"],
        "Gyro bias": DA_OGF_ABLATION_SCENARIOS["Gyro bias"],
        "GPS/OXTS dropout": DA_OGF_ABLATION_SCENARIOS["GPS/OXTS dropout"],
        "All degraded": DA_OGF_ABLATION_SCENARIOS["All degraded"],
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Navigation fault-tolerant baselines versus DA-OGF under fixed LOO. "
        r"Values are mean ATE(Sim3) over the configured KITTI records and the listed degradation levels.}",
        r"\label{tab:navigation_fault_baselines}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{EKF} & \textbf{Fault-aware EKF} & "
        r"\textbf{Adaptive KF} & \textbf{Robust MLP} & \textbf{DA-OGF} \\",
        r"\midrule",
    ]
    rows = []
    for scenario, refs in scenarios.items():
        row = {
            "scenario": scenario,
            "ekf": _scenario_mean(results, refs, "ekf"),
            "fault_aware_ekf": _scenario_mean(results, refs, "fault_aware_ekf"),
            "adaptive_kf": _scenario_mean(results, refs, "adaptive_kf"),
            "robust_mlp": _scenario_mean(results, refs, "robust_mlp"),
            "da_ogf": _scenario_mean(results, refs, "da_ogf"),
        }
        rows.append(row)
        lines.append(
            f"  {scenario} & {row['ekf']:.2f} & {row['fault_aware_ekf']:.2f} & "
            f"{row['adaptive_kf']:.2f} & {row['robust_mlp']:.2f} & {row['da_ogf']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_navigation_fault_baselines.tex"
    path.write_text("\n".join(lines) + "\n")
    results["navigation_fault_summary"] = rows
    return path


def _write_detection_quality_table(results: dict) -> Path:
    rows = summarize_detection_quality(results["detection_decisions"])
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption[DA-OGF门控检测质量]{DA-OGF gate detection quality under fixed LOO. "
        r"Known-dropout recall is the fraction of GPS/OXTS velocity-dropout frames routed "
        r"to the robust branch; fallback-on-known-dropout is the corresponding misrouting "
        r"rate to analytical fallback.}",
        r"\label{tab:detection_quality}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Frames} & \textbf{Known-dropout recall \%} & "
        r"\textbf{Fallback on known dropout \%} & \textbf{False fallback \%} & "
        r"\textbf{Overall fallback \%} \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"  {row['scenario']} & {row['frames']:.0f} & "
            f"{row['known_dropout_recall_pct']:.1f} & "
            f"{row['fallback_on_known_dropout_pct']:.1f} & "
            f"{row['false_fallback_pct']:.1f} & {row['fallback_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_detection_quality.tex"
    path.write_text("\n".join(lines) + "\n")
    results["detection_quality_summary"] = rows
    return path


def _write_figure(results: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(DEGRAD_GRIDS.keys())
    fig, axes = plt.subplots(1, len(groups), figsize=(12, 3.8), sharey=False)
    if len(groups) == 1:
        axes = [axes]

    for ax, group in zip(axes, groups):
        labels = [label for label, _cfg in DEGRAD_GRIDS[group]]
        x = np.arange(len(labels))
        clean_vals = [_condition_mean(results, group, label, "clean_mlp") for label in labels]
        robust_vals = [_condition_mean(results, group, label, "robust_mlp") for label in labels]
        guarded_vals = [_condition_mean(results, group, label, "da_ogf") for label in labels]
        ax.plot(x, clean_vals, marker="o", linewidth=1.6, label="Clean-only MLP", color="#228833")
        ax.plot(x, robust_vals, marker="s", linewidth=1.6, label="Robust MLP", color="#AA3377")
        ax.plot(x, guarded_vals, marker="^", linewidth=1.6, label="DA-OGF", color="#0072B2")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_title(group)
        ax.set_ylabel("Mean ATE(Sim3) [m]")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Effect of Degradation-aware OOD-Guarded Fusion", fontsize=12)
    fig.tight_layout()
    path = FIG_DIR / "fig_robust_training.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    max_samples_per_condition = int(os.environ.get("ROBUST_MAX_SAMPLES_PER_CONDITION", "300"))
    rng = np.random.default_rng(0)
    degrad_rng = np.random.default_rng(42)

    clean_caches = {
        seq: collect_degraded(seq, rng, DegradationConfig(), degrad_rng) for seq in ALL_SEQS
    }
    augmentation_caches = {}
    for seq in ALL_SEQS:
        for label, cfg in AUGMENTATION_GRID:
            augmentation_caches[(seq, label)] = collect_degraded(seq, rng, cfg, degrad_rng)

    fold_models = {}
    for fold_name, train_seqs, test_seqs in LOO_SPLITS:
        clean_mlp, clean_ood = _train_clean_model(train_seqs, clean_caches)
        robust_mlp, robust_ood = _train_robust_model(
            train_seqs,
            augmentation_caches,
            max_samples_per_condition=max_samples_per_condition,
        )
        for seq in test_seqs:
            fold_models[seq] = {
                "fold": fold_name,
                "clean_mlp": clean_mlp,
                "robust_mlp": robust_mlp,
                "robust_ood": robust_ood,
                "clean_ood": clean_ood,
            }
        print(f"{fold_name}: trained clean MLP, robust MLP, and robust OOD guard")

    results: dict = {
        "augmentation_grid": [label for label, _cfg in AUGMENTATION_GRID],
        "max_samples_per_condition": max_samples_per_condition,
        "by_condition": {},
        "detection_decisions": {},
    }

    for group, grid in DEGRAD_GRIDS.items():
        results["by_condition"][group] = {}
        results["detection_decisions"][group] = {}
        print(f"\n{group}")
        for level, cfg in grid:
            results["by_condition"][group][level] = {}
            results["detection_decisions"][group][level] = {}
            clean_vals, robust_vals, guarded_vals = [], [], []
            for seq in ALL_SEQS:
                cache = collect_degraded(seq, rng, cfg, degrad_rng)
                models = fold_models[seq]
                ekf_metrics = compute_metrics(evaluate_fusion(cache, "EKF"), cache["T_WC_gt"])
                fault_aware_metrics = _evaluate_navigation_baseline(cache, "fault_aware_ekf")
                adaptive_kf_metrics = _evaluate_navigation_baseline(cache, "adaptive_kf")
                clean_metrics = _evaluate_model(cache, models["clean_mlp"])
                robust_metrics = _evaluate_model(cache, models["robust_mlp"])
                clean_ood_metrics = _evaluate_guarded_model(
                    cache,
                    models["clean_mlp"],
                    models["clean_ood"],
                )
                robust_ood_naive_metrics = _evaluate_guarded_model(
                    cache,
                    models["robust_mlp"],
                    models["clean_ood"],
                )
                guarded_metrics = _evaluate_guarded_model(
                    cache,
                    models["robust_mlp"],
                    models["clean_ood"],
                    bypass_ood=is_velocity_dropout_signature,
                )
                results["by_condition"][group][level][seq] = {
                    "fold": models["fold"],
                    "ekf": ekf_metrics,
                    "fault_aware_ekf": fault_aware_metrics,
                    "adaptive_kf": adaptive_kf_metrics,
                    "clean_mlp": clean_metrics,
                    "clean_ood": clean_ood_metrics,
                    "robust_mlp": robust_metrics,
                    "robust_ood_naive": robust_ood_naive_metrics,
                    "da_ogf": guarded_metrics,
                }
                results["detection_decisions"][group][level][seq] = _collect_da_ogf_decisions(
                    cache,
                    models["clean_ood"],
                )
                clean_vals.append(clean_metrics["ate_sim3"])
                robust_vals.append(robust_metrics["ate_sim3"])
                guarded_vals.append(guarded_metrics["ate_sim3"])
            print(
                f"  {level}: clean={np.mean(clean_vals):.3f}m, "
                f"robust={np.mean(robust_vals):.3f}m, "
                f"DA-OGF={np.mean(guarded_vals):.3f}m"
            )

    table_path = _write_table(results)
    ablation_table_path = _write_ablation_table(results)
    navigation_table_path = _write_navigation_fault_table(results)
    detection_table_path = _write_detection_quality_table(results)
    fig_path = _write_figure(results)
    out_json = OUT_DIR / "robust_training_results_short.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    print(f"\nSaved -> {out_json}")
    print(f"Saved -> {table_path}")
    print(f"Saved -> {ablation_table_path}")
    print(f"Saved -> {navigation_table_path}")
    print(f"Saved -> {detection_table_path}")
    print(f"Saved -> {fig_path}")


if __name__ == "__main__":
    main()
