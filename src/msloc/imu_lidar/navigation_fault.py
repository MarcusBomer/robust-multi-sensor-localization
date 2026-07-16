"""Navigation fault-aware fusion baselines for LiDAR-IMU/OXTS experiments."""

from __future__ import annotations

from collections import defaultdict
from enum import Enum
from typing import Iterable, Mapping

import numpy as np

from msloc.evaluation import chain_poses
from msloc.imu_lidar.ekf import SE3EKF, from_Rt
from msloc.imu_lidar.robust_training import is_velocity_dropout_signature


class FaultMode(str, Enum):
    NOMINAL = "nominal"
    IMU_DROPOUT = "imu_dropout"
    ICP_FAULT = "icp_fault"


def _disagreement_ratio(feature: np.ndarray) -> float:
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    if x.shape[0] < 2:
        return 0.0
    imu_speed = max(float(x[0]), 1e-3)
    icp_speed = float(x[1])
    return abs(icp_speed - imu_speed) / max(imu_speed, 0.05)


def classify_fault_mode(
    feature: np.ndarray,
    *,
    icp_rmse: float,
    rmse_fault: float = 1.8,
    disagreement_fault: float = 3.0,
) -> FaultMode:
    """Classify one frame for navigation-style FDIR baselines."""
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    if is_velocity_dropout_signature(x):
        return FaultMode.IMU_DROPOUT
    if float(icp_rmse) >= rmse_fault or _disagreement_ratio(x) >= disagreement_fault:
        return FaultMode.ICP_FAULT
    return FaultMode.NOMINAL


def measurement_noise_scale(
    feature: np.ndarray,
    *,
    icp_rmse: float,
    min_scale: float = 0.15,
    max_scale: float = 30.0,
) -> float:
    """Continuous adaptive-KF measurement scale for the ICP update covariance."""
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    if is_velocity_dropout_signature(x):
        return min_scale
    rmse_term = max(0.0, float(icp_rmse) - 0.3) / 1.2
    disagreement_term = max(0.0, _disagreement_ratio(x) - 1.0)
    return float(np.clip(1.0 + rmse_term + disagreement_term, 1.0, max_scale))


def process_noise_scale(feature: np.ndarray, *, max_scale: float = 25.0) -> float:
    """Continuous adaptive-KF process scale for OXTS/IMU dropout frames."""
    x = np.asarray(feature, dtype=np.float64).reshape(-1)
    if is_velocity_dropout_signature(x):
        return max_scale
    return 1.0


def run_fault_aware_ekf(cache: Mapping[str, object]) -> tuple[np.ndarray, dict[str, float]]:
    """Run a rule-based FDIR EKF baseline.

    Known OXTS velocity dropout frames are treated as process faults and strongly
    corrected by LiDAR. Suspected ICP faults skip the ICP update.
    """
    ekf = SE3EKF()
    poses = [np.eye(4) @ cache["T_CI"]]
    counts = defaultdict(int)

    for i, feature in enumerate(cache["features"]):
        mode = classify_fault_mode(feature, icp_rmse=float(cache["rmse"][i]))
        counts[mode.value] += 1
        ekf.predict(
            from_Rt(cache["R_imu"][i], cache["t_imu"][i]),
            dt=float(cache["dt_list"][i]),
        )
        if mode == FaultMode.IMU_DROPOUT:
            ekf.update(
                from_Rt(cache["R_icp"][i], cache["t_icp"][i]),
                icp_rmse=float(cache["rmse"][i]),
                measurement_scale=0.1,
            )
        elif mode == FaultMode.NOMINAL:
            ekf.update(
                from_Rt(cache["R_icp"][i], cache["t_icp"][i]),
                icp_rmse=float(cache["rmse"][i]),
            )
        poses.append(ekf.get_pose() @ cache["T_CI"])

    out = np.zeros((len(poses), 3, 4), dtype=np.float64)
    for i, T in enumerate(poses):
        out[i] = T[:3, :4]
    n = max(len(cache["features"]), 1)
    diagnostics = {
        "imu_dropout_rate": counts[FaultMode.IMU_DROPOUT.value] / n,
        "icp_fault_rate": counts[FaultMode.ICP_FAULT.value] / n,
        "nominal_rate": counts[FaultMode.NOMINAL.value] / n,
    }
    return out, diagnostics


def run_adaptive_kf(cache: Mapping[str, object]) -> tuple[np.ndarray, dict[str, float]]:
    """Run a continuous adaptive-KF baseline with dynamic Q/R scaling."""
    ekf = SE3EKF()
    poses = [np.eye(4) @ cache["T_CI"]]
    q_scales = []
    r_scales = []

    for i, feature in enumerate(cache["features"]):
        q_scale = process_noise_scale(feature)
        r_scale = measurement_noise_scale(feature, icp_rmse=float(cache["rmse"][i]))
        q_scales.append(q_scale)
        r_scales.append(r_scale)
        ekf.predict(
            from_Rt(cache["R_imu"][i], cache["t_imu"][i]),
            dt=float(cache["dt_list"][i]),
            process_scale=q_scale,
        )
        ekf.update(
            from_Rt(cache["R_icp"][i], cache["t_icp"][i]),
            icp_rmse=float(cache["rmse"][i]),
            measurement_scale=r_scale,
        )
        poses.append(ekf.get_pose() @ cache["T_CI"])

    out = np.zeros((len(poses), 3, 4), dtype=np.float64)
    for i, T in enumerate(poses):
        out[i] = T[:3, :4]
    diagnostics = {
        "mean_process_scale": float(np.mean(q_scales)) if q_scales else 1.0,
        "mean_measurement_scale": float(np.mean(r_scales)) if r_scales else 1.0,
    }
    return out, diagnostics


def _flatten_decisions(node: object) -> Iterable[Mapping[str, str]]:
    if isinstance(node, Mapping):
        if "truth" in node and ("decision" in node or "degradation" in node):
            yield node
            return
        for child in node.values():
            yield from _flatten_decisions(child)
    elif isinstance(node, list):
        for child in node:
            yield from _flatten_decisions(child)


def summarize_detection_quality(decisions: Mapping[str, object]) -> list[dict[str, float | str]]:
    """Summarize known-dropout recall and false fallback rates."""
    rows: list[dict[str, float | str]] = []
    for scenario, scenario_decisions in decisions.items():
        items = list(_flatten_decisions(scenario_decisions))
        n = max(len(items), 1)
        dropout_items = [item for item in items if item["truth"] == "dropout"]
        clean_items = [item for item in items if item["truth"] == "clean"]
        dropout_n = max(len(dropout_items), 1)
        clean_n = max(len(clean_items), 1)
        rows.append(
            {
                "scenario": scenario,
                "frames": float(len(items)),
                "known_dropout_recall_pct": 100.0
                * sum(item["decision"] == "known_dropout" for item in dropout_items)
                / dropout_n,
                "fallback_on_known_dropout_pct": 100.0
                * sum(item["decision"] == "fallback" for item in dropout_items)
                / dropout_n,
                "false_fallback_pct": 100.0
                * sum(item["decision"] == "fallback" for item in clean_items)
                / clean_n,
                "fallback_pct": 100.0
                * sum(item["decision"] == "fallback" for item in items)
                / n,
            }
        )
    return rows


def _truth_label(item: Mapping[str, str]) -> str:
    truth = str(item.get("degradation_truth", item.get("truth", "clean")))
    if truth == "dropout":
        return "navigation_dropout"
    return truth


def _predicted_label(item: Mapping[str, str]) -> str:
    pred = str(item.get("degradation", item.get("decision", "in_distribution")))
    if pred == "in_distribution":
        return "clean"
    if pred == "dropout":
        return "navigation_dropout"
    return pred


def _binary_auc(scores: list[float], labels: list[int]) -> float | None:
    positives = [score for score, label in zip(scores, labels) if label == 1]
    negatives = [score for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return 100.0 * wins / (len(positives) * len(negatives))


def summarize_detection_classification_quality(
    decisions: Mapping[str, object],
    *,
    labels: list[str] | None = None,
) -> dict[str, object]:
    """Return precision/recall/F1, confusion counts, and OOD AUROC.

    The legacy detection table focuses on GPS/OXTS dropout recall.  This
    companion summary treats DA-OGF routing as a multi-class degradation
    detector so the paper can report detection quality beyond fallback rate.
    """
    items = list(_flatten_decisions(decisions))
    if labels is None:
        label_set = {"clean"}
        for item in items:
            label_set.add(_truth_label(item))
            label_set.add(_predicted_label(item))
        labels = sorted(label_set)
    else:
        labels = list(labels)

    confusion: dict[str, dict[str, int]] = {
        label: {pred: 0 for pred in labels} for label in labels
    }

    def ensure_label(label: str) -> None:
        if label not in labels:
            for row in confusion.values():
                row[label] = 0
            labels.append(label)
        if label not in confusion:
            confusion[label] = {pred: 0 for pred in labels}
        else:
            for pred in labels:
                confusion[label].setdefault(pred, 0)

    for item in items:
        truth = _truth_label(item)
        pred = _predicted_label(item)
        ensure_label(truth)
        ensure_label(pred)
        confusion[truth][pred] += 1

    binary_rows: list[dict[str, float | str]] = []
    for label in labels:
        tp = sum(1 for item in items if _truth_label(item) == label and _predicted_label(item) == label)
        fp = sum(1 for item in items if _truth_label(item) != label and _predicted_label(item) == label)
        fn = sum(1 for item in items if _truth_label(item) == label and _predicted_label(item) != label)
        support = tp + fn
        precision = 100.0 * tp / max(tp + fp, 1)
        recall = 100.0 * tp / max(support, 1)
        f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
        binary_rows.append(
            {
                "label": label,
                "support": float(support),
                "precision_pct": float(precision),
                "recall_pct": float(recall),
                "f1_pct": float(f1),
            }
        )

    ood_scores: list[float] = []
    ood_labels: list[int] = []
    for item in items:
        if "ood_score" in item and item["ood_score"] is not None:
            ood_scores.append(float(item["ood_score"]))
            ood_labels.append(1 if _truth_label(item) == "unknown_ood" else 0)
    ood_auc = _binary_auc(ood_scores, ood_labels) if ood_scores else None

    return {
        "frames": float(len(items)),
        "labels": labels,
        "binary": binary_rows,
        "confusion_matrix": confusion,
        "ood_auroc_pct": ood_auc,
    }
