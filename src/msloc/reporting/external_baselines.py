"""External strong-baseline reporting helpers.

The project does not vendor FAST-LIO2 or LIO-SAM. This module defines a small
schema for importing their independently run results without fabricating values.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from msloc.evaluation import compute_metrics
from msloc.io.poses import load_kitti_poses_txt


DEFAULT_STRONG_BASELINES = (
    ("FAST-LIO2", "tight LiDAR-inertial odometry reference"),
    ("LIO-SAM", "factor-graph LiDAR-inertial odometry reference"),
    ("Robust factor graph / adaptive KF", "navigation-fault tolerant state-estimation reference"),
)


@dataclass(frozen=True)
class ExternalBaselineInput:
    """Inputs needed to evaluate one independently run strong baseline."""

    method: str
    protocol: str
    pose_paths: Mapping[str, str | Path]
    ground_truth_paths: Mapping[str, str | Path]
    frame_caps: Mapping[str, int]
    pose_format: str = "auto"
    notes: str = ""


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("TUM quaternion must have non-zero norm")
    qx, qy, qz, qw = (q / norm).tolist()
    return np.asarray(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _load_tum_poses(path: str | Path) -> np.ndarray:
    rows: list[np.ndarray] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.replace(",", " ").split()
        if len(parts) != 8:
            raise ValueError(f"TUM line {line_no}: expected 8 fields, got {len(parts)}")
        _stamp, tx, ty, tz, qx, qy, qz, qw = (float(part) for part in parts)
        pose = np.zeros((3, 4), dtype=np.float64)
        pose[:3, :3] = _quat_to_rot(qx, qy, qz, qw)
        pose[:3, 3] = [tx, ty, tz]
        rows.append(pose)
    if not rows:
        raise ValueError(f"No TUM poses found in {path}")
    return np.stack(rows, axis=0)


def load_external_poses(path: str | Path, *, fmt: str = "auto") -> np.ndarray:
    """Load external baseline poses as KITTI-style ``(N, 3, 4)`` matrices."""
    if fmt not in {"auto", "kitti", "tum"}:
        raise ValueError(f"unknown external pose format: {fmt}")
    path = Path(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        raise ValueError(f"No pose lines found in {path}")
    if fmt == "auto":
        token_count = len(lines[0].replace(",", " ").split())
        if token_count == 12:
            fmt = "kitti"
        elif token_count == 8:
            fmt = "tum"
        else:
            raise ValueError(f"Cannot autodetect external pose format with {token_count} fields")
    if fmt == "kitti":
        return load_kitti_poses_txt(path)
    return _load_tum_poses(path)


def _sanitize_metric(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _sanitize_metric(val) for key, val in value.items()}
    return value


def _trim_poses(pred: np.ndarray, gt: np.ndarray, frame_cap: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(pred.shape[0], gt.shape[0], int(frame_cap))
    if n <= 1:
        raise ValueError("external baseline evaluation needs at least two poses")
    return pred[:n], gt[:n]


def evaluate_external_baseline(spec: ExternalBaselineInput) -> dict[str, object]:
    """Evaluate one imported baseline under the same metric path as DA-OGF."""
    per_sequence: dict[str, dict[str, object]] = {}
    ate_values: list[float] = []
    for seq in sorted(spec.ground_truth_paths):
        pose_path = spec.pose_paths.get(seq)
        if pose_path is None:
            raise ValueError(f"missing external pose path for sequence {seq}")
        frame_cap = spec.frame_caps.get(seq)
        if frame_cap is None:
            raise ValueError(f"missing frame cap for sequence {seq}")
        pred = load_external_poses(pose_path, fmt=spec.pose_format)
        gt = load_kitti_poses_txt(spec.ground_truth_paths[seq])
        pred_eval, gt_eval = _trim_poses(pred, gt, frame_cap)
        metrics = {key: _sanitize_metric(value) for key, value in compute_metrics(pred_eval, gt_eval).items()}
        per_sequence[seq] = {
            **metrics,
            "frames": int(pred_eval.shape[0]),
            "pose_path": str(pose_path),
        }
        ate_values.append(float(metrics["ate_sim3"]))
    worst_idx = int(np.argmax(ate_values))
    sequences = sorted(spec.ground_truth_paths)
    return {
        "method": spec.method,
        "protocol": spec.protocol,
        "status": "reported",
        "mean_ate_sim3": float(np.mean(ate_values)),
        "worst_ate_sim3": float(np.max(ate_values)),
        "worst_sequence": sequences[worst_idx],
        "pose_format": spec.pose_format,
        "notes": spec.notes,
        "per_sequence": per_sequence,
    }


def write_external_baseline_results(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    ground_truth_paths: Mapping[str, str | Path],
    frame_caps: Mapping[str, int],
) -> dict[str, object]:
    """Evaluate a manifest of external trajectories and write strong-baseline JSON."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    protocol = str(manifest.get("protocol", "short"))
    baselines = []
    for row in manifest.get("baselines", []):
        baselines.append(
            evaluate_external_baseline(
                ExternalBaselineInput(
                    method=str(row["method"]),
                    protocol=str(row.get("protocol", protocol)),
                    pose_paths={str(seq): Path(path) for seq, path in row.get("sequences", {}).items()},
                    ground_truth_paths=ground_truth_paths,
                    frame_caps=frame_caps,
                    pose_format=str(row.get("pose_format", "auto")),
                    notes=str(row.get("notes", "")),
                )
            )
        )
    payload = {
        "protocol": protocol,
        "metric": "ATE(Sim3)/m",
        "alignment": "Umeyama Sim(3), same evaluated frame range as KISS-DAOGF",
        "baselines": baselines,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def baseline_status_rows(path: str | Path | None, *, protocol: str = "short") -> list[dict[str, object]]:
    """Return external baseline rows, marking missing results as pending."""
    if path is None or not Path(path).exists():
        return [
            {
                "method": method,
                "protocol": protocol,
                "status": "pending",
                "mean_ate_sim3": None,
                "worst_ate_sim3": None,
                "notes": note,
            }
            for method, note in DEFAULT_STRONG_BASELINES
        ]
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for row in payload.get("baselines", []):
        rows.append(
            {
                "method": str(row["method"]),
                "protocol": str(row.get("protocol", payload.get("protocol", protocol))),
                "status": str(row.get("status", "reported")),
                "mean_ate_sim3": row.get("mean_ate_sim3"),
                "worst_ate_sim3": row.get("worst_ate_sim3"),
                "notes": str(row.get("notes", "")),
            }
        )
    return rows


def render_external_baseline_table(rows: Sequence[Mapping[str, object]]) -> str:
    """Render an IEEE supplement table for strong external baselines."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Strong external-baseline protocol. Missing values are marked pending and must be filled only after independently running the corresponding method under the same sequence, alignment, and metric protocol.}",
        r"\label{tab:external_strong_baselines}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llllll@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Protocol} & \textbf{Status} & \textbf{Mean ATE(Sim3)} & \textbf{Worst ATE(Sim3)} & \textbf{Notes} \\",
        r"\midrule",
    ]
    for row in rows:
        mean = row.get("mean_ate_sim3")
        worst = row.get("worst_ate_sim3")
        mean_text = "--" if mean is None else f"{float(mean):.2f}"
        worst_text = "--" if worst is None else f"{float(worst):.2f}"
        lines.append(
            f"  {row['method']} & {row['protocol']} & {row['status']} & {mean_text} & {worst_text} & {row.get('notes', '')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"
