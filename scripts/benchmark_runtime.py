#!/usr/bin/env python3
"""Runtime/accuracy Pareto analysis for the localization methods.

The reported runtime is inference-time only: one-off MLP training and offline
evaluation metrics are excluded.  For LiDAR-IMU methods, the measured pipeline
time is the sampled point-to-point ICP frontend plus each method's fusion/update
overhead on cached deltas.  KISS-ICP is measured separately with its own
scan-to-map frontend when the package is available.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROTOCOL", "short")
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "outputs" / ".mplconfig"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.benchmarking import mark_pareto_front
from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.evaluation import chain_poses
from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.ekf import SE3EKF, from_Rt
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import (
    analytical_fusion_alpha,
    blend_SE3,
    collect_training_samples,
    train_fusion_mlp,
)
from msloc.imu_lidar.ood import MahalanobisOOD
from msloc.imu_lidar.oxts import load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib

from run_unified_evaluation import (  # noqa: E402
    ALL_SEQS,
    CONFIGS,
    LOO_SPLITS,
    OUT_DIR,
    TABLE_DIR,
    _adjoint,
    _load_T_imu_velo,
    collect_sequence,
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
    if isinstance(obj, bool):
        return obj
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


def _time_call(fn, *, repeats: int = 5) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def _time_cached_method(cache: dict, method: str, *, mlp=None, ood=None, repeats: int = 5) -> float:
    n = len(cache["t_imu"])
    T_IC = np.linalg.inv(cache["T_CI"])

    def run_once() -> None:
        if method == "IMU Only":
            chain_poses(list(zip(cache["R_imu"], cache["t_imu"])), T_IC)
            return
        if method == "ICP Only":
            chain_poses(list(zip(cache["R_icp"], cache["t_icp"])), T_IC)
            return
        if method == "Analytical":
            deltas = []
            for i in range(n):
                alpha = analytical_fusion_alpha(
                    cache["rmse"][i],
                    rmse_low=0.3,
                    rmse_high=1.5,
                    t_imu=cache["t_imu"][i],
                    t_icp=cache["t_icp"][i],
                )
                R, t = blend_SE3(
                    R_imu=cache["R_imu"][i],
                    t_imu=cache["t_imu"][i],
                    R_icp=cache["R_icp"][i],
                    t_icp=cache["t_icp"][i],
                    alpha=min(alpha, 0.5),
                )
                deltas.append((R, t))
            chain_poses(deltas, T_IC)
            return
        if method == "EKF":
            ekf = SE3EKF(**EKF_CFG)
            poses = [np.eye(4) @ T_IC]
            for i in range(n):
                ekf.predict(from_Rt(cache["R_imu"][i], cache["t_imu"][i]), dt=cache["dt_list"][i])
                ekf.update(from_Rt(cache["R_icp"][i], cache["t_icp"][i]), icp_rmse=cache["rmse"][i])
                poses.append(ekf.get_pose() @ T_IC)
            return
        if method == "MLP (LOO)":
            deltas = []
            for i in range(n):
                alpha = mlp.forward_numpy(cache["features"][i])
                deltas.append(
                    blend_SE3(
                        R_imu=cache["R_imu"][i],
                        t_imu=cache["t_imu"][i],
                        R_icp=cache["R_icp"][i],
                        t_icp=cache["t_icp"][i],
                        alpha=alpha,
                    )
                )
            chain_poses(deltas, T_IC)
            return
        if method == "MLP-OOD fallback":
            deltas = []
            for i in range(n):
                if ood.is_ood(cache["features"][i]):
                    alpha = analytical_fusion_alpha(
                        cache["rmse"][i],
                        rmse_low=0.3,
                        rmse_high=1.5,
                        t_imu=cache["t_imu"][i],
                        t_icp=cache["t_icp"][i],
                    )
                    alpha = min(alpha, 0.5)
                else:
                    alpha = mlp.forward_numpy(cache["features"][i])
                deltas.append(
                    blend_SE3(
                        R_imu=cache["R_imu"][i],
                        t_imu=cache["t_imu"][i],
                        R_icp=cache["R_icp"][i],
                        t_icp=cache["t_icp"][i],
                        alpha=alpha,
                    )
                )
            chain_poses(deltas, T_IC)
            return
        raise ValueError(f"unknown method: {method}")

    elapsed = _time_call(run_once, repeats=repeats)
    return 1000.0 * elapsed / max(n, 1)


def _load_accuracy_rows() -> dict[str, dict[str, float]]:
    unified = json.loads((OUT_DIR / "unified_results_short.json").read_text())
    ood_path = OUT_DIR / "ood_fallback_results_short.json"
    ood_results = json.loads(ood_path.read_text()) if ood_path.exists() else {}
    kiss_path = OUT_DIR / "kiss_icp_results_short.json"
    kiss_results = json.loads(kiss_path.read_text()) if kiss_path.exists() else {}

    per_seq: dict[str, dict[str, float]] = {}
    for method in ["IMU Only", "ICP Only", "Analytical", "EKF"]:
        per_seq[method] = {
            seq: float(unified["in_domain"][seq][method]["ate_sim3"]) for seq in ALL_SEQS
        }

    per_seq["MLP (LOO)"] = {}
    for key, metrics in unified["loo"].items():
        seq = key.split("/")[-1]
        per_seq["MLP (LOO)"][seq] = float(metrics["MLP (cross)"]["ate_sim3"])

    if ood_results:
        per_seq["MLP-OOD fallback"] = {
            seq: float(ood_results[seq]["MLP-OOD fallback"]["ate_sim3"]) for seq in ALL_SEQS
        }

    if kiss_results:
        per_seq["KISS-ICP"] = {
            seq: float(kiss_results["sequences"][seq]["ate_sim3"]) for seq in ALL_SEQS
        }
    return per_seq


def _train_loo_models(caches: dict[str, dict]) -> dict[str, tuple[object, MahalanobisOOD]]:
    models = {}
    for _split_name, train_seqs, test_seqs in LOO_SPLITS:
        X_rows, y_rows = [], []
        for seq in train_seqs:
            cache = caches[seq]
            X, y = collect_training_samples(cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"])
            X_rows.append(X)
            y_rows.append(y)
        X_train = np.concatenate(X_rows)
        y_train = np.concatenate(y_rows)
        mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
        ood = MahalanobisOOD.fit(X_train, quantile=0.95)
        for seq in test_seqs:
            models[seq] = (mlp, ood)
    return models


def _estimate_icp_frontend_ms(seq_id: str, sample_frames: int) -> float:
    rng = np.random.default_rng(123)
    cfg = load_yaml_config(CONFIGS[seq_id])
    data_root = resolve_data_root(cfg, CONFIGS[seq_id])
    seq_cfg = cfg.get("sequence", {})
    calib_path = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))

    sec = cfg.get("imu_lidar") or {}
    max_pts = int(sec.get("max_points_per_cloud", 4096))
    icp_iters = int(sec.get("icp_iterations", 8))
    z_clip = float(sec.get("z_clip_m", 2.5))
    voxel_size = float(sec.get("voxel_size_m", 0.0))

    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib)
    T_CV = np.linalg.inv(T_VC)
    T_IV = _load_T_imu_velo(cfg)
    T_VI = np.linalg.inv(T_IV)
    T_IC = T_IV @ T_CV
    _ = np.linalg.inv(T_IC)

    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))
    _, ox_packets = load_oxts_sequence(sync_dir)
    t_series = load_oxts_timestamps_seconds(sync_dir)
    n = min(sample_frames, len(bins), len(ox_packets), t_series.shape[0])

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if z_clip > 0:
            xyz = xyz[np.abs(xyz[:, 2]) < z_clip]
        if voxel_size > 0:
            return voxel_downsample(xyz, voxel_size, rng=rng)
        return random_downsample(xyz, max_pts, rng=rng)

    scans = [scan_xyz(path) for path in bins[:n]]
    start = time.perf_counter()
    for i in range(n - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        w = np.asarray([ox0.wf, ox0.wl, ox0.wu], dtype=np.float64)
        v = np.asarray([ox0.vf, ox0.vl, ox0.vu], dtype=np.float64)
        R_imu = rotvec_to_matrix(w * max(dt, 1e-9))
        t_imu = v * dt
        T_rel_imu_init = np.eye(4)
        T_rel_imu_init[:3, :3] = R_imu
        T_rel_imu_init[:3, 3] = t_imu
        T_rel_velo_init = _adjoint(T_rel_imu_init, T_IV)
        icp_point_to_point(
            scans[i + 1],
            scans[i],
            R_init=T_rel_velo_init[:3, :3],
            t_init=T_rel_velo_init[:3, 3],
            max_iterations=icp_iters,
        )
    elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / max(n - 1, 1)


def _estimate_kiss_ms(seq_id: str, sample_frames: int) -> float | None:
    try:
        from kiss_icp.config import load_config as kiss_load_config
        from kiss_icp.kiss_icp import KissICP
        from kiss_icp.pybind import kiss_icp_pybind
    except Exception:
        return None

    cfg = load_yaml_config(CONFIGS[seq_id])
    data_root = resolve_data_root(cfg, CONFIGS[seq_id])
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))[:sample_frames]
    if not bins:
        return None

    correct_scan = lambda pts: np.asarray(
        kiss_icp_pybind._correct_kitti_scan(kiss_icp_pybind._Vector3dVector(pts))
    )
    scans = [
        correct_scan(np.fromfile(path, dtype=np.float32).reshape((-1, 4))[:, :3].astype(np.float64))
        for path in bins
    ]
    odom = KissICP(config=kiss_load_config(None))
    start = time.perf_counter()
    for pts in scans:
        odom.register_frame(pts, np.array([]))
    elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / len(scans)


def _write_table(rows: list[dict]) -> Path:
    def fmt_ms(value: float) -> str:
        return f"{value:.3f}" if value < 1.0 else f"{value:.2f}"

    def fmt_hz(value: float) -> str:
        return r"$>1000$" if value > 1000.0 else f"{value:.1f}"

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Accuracy--runtime Pareto analysis on the short protocol. "
        r"ATE is the mean Sim(3) ATE over the configured KITTI records. Runtime is local "
        r"inference time per frame; MLP training is excluded. LiDAR-IMU rows "
        r"include the sampled ICP frontend cost.}",
        r"\label{tab:runtime_pareto}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrlll@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Mean ATE} & \textbf{ms/frame} & \textbf{Hz} & \textbf{Pareto} & \textbf{Sensors} & \textbf{Map} & \textbf{Role} \\",
        r"\midrule",
    ]
    for row in rows:
        pareto = "yes" if row["pareto"] else "no"
        lines.append(
            f"  {row['method']} & {row['mean_ate']:.2f} & {fmt_ms(row['ms_per_frame'])} & "
            f"{fmt_hz(row['hz'])} & {pareto} & {row['sensors']} & {row['map_usage']} & {row['role']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_runtime_pareto.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_figure(rows: list[dict]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for row in rows:
        color = "#0072B2" if row["pareto"] else "#999999"
        marker = "o" if row["pareto"] else "x"
        ax.scatter(row["ms_per_frame"], row["mean_ate"], color=color, marker=marker, s=64)
        ax.annotate(row["method"], (row["ms_per_frame"], row["mean_ate"]), xytext=(5, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Runtime per frame (ms, log scale)")
    ax.set_ylabel("Mean ATE(Sim3) over 4 sequences [m]")
    ax.grid(True, which="both", alpha=0.25)
    ax.set_title("Accuracy--Runtime Pareto Tradeoff")
    fig.tight_layout()
    fig_dir = OUT_DIR / "figures" / "short"
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / "fig_runtime_pareto.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-seq", default="00", choices=ALL_SEQS)
    parser.add_argument("--sample-frames", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    caches = {seq: collect_sequence(seq, rng, use_pt2plane=False) for seq in ALL_SEQS}
    models = _train_loo_models(caches)
    accuracy = _load_accuracy_rows()

    fusion_ms: dict[str, list[float]] = {m: [] for m in [
        "IMU Only", "ICP Only", "Analytical", "EKF", "MLP (LOO)", "MLP-OOD fallback"
    ]}
    for seq in ALL_SEQS:
        mlp, ood = models[seq]
        for method in fusion_ms:
            fusion_ms[method].append(
                _time_cached_method(caches[seq], method, mlp=mlp, ood=ood, repeats=args.repeats)
            )

    icp_ms = _estimate_icp_frontend_ms(args.sample_seq, args.sample_frames)
    kiss_ms = _estimate_kiss_ms(args.sample_seq, args.sample_frames)

    metadata = {
        "sample_seq": args.sample_seq,
        "sample_frames": args.sample_frames,
        "icp_frontend_ms": icp_ms,
        "kiss_icp_ms": kiss_ms,
        "machine": platform.platform(),
        "processor": platform.processor(),
    }

    rows = []
    descriptors = {
        "IMU Only": ("OXTS", "none", "baseline"),
        "ICP Only": ("LiDAR+OXTS init", "none", "scan-to-scan"),
        "Analytical": ("LiDAR+OXTS", "none", "rule fusion"),
        "EKF": ("LiDAR+OXTS", "none", "probabilistic"),
        "MLP (LOO)": ("LiDAR+OXTS", "none", "learned"),
        "MLP-OOD fallback": ("LiDAR+OXTS", "none", "learned+guard"),
        "KISS-ICP": ("LiDAR", "local", "scan-to-map"),
    }

    for method, per_seq in accuracy.items():
        mean_ate = float(np.mean([per_seq[s] for s in ALL_SEQS]))
        if method == "IMU Only":
            ms = float(np.mean(fusion_ms[method]))
        elif method == "KISS-ICP":
            if kiss_ms is None:
                continue
            ms = float(kiss_ms)
        else:
            ms = float(icp_ms + np.mean(fusion_ms.get(method, [0.0])))
        sensors, map_usage, role = descriptors[method]
        rows.append({
            "method": method,
            "mean_ate": mean_ate,
            "ms_per_frame": ms,
            "hz": 1000.0 / ms if ms > 0 else float("inf"),
            "sensors": sensors,
            "map_usage": map_usage,
            "role": role,
        })

    rows = mark_pareto_front(rows, error_key="mean_ate", runtime_key="ms_per_frame")
    rows.sort(key=lambda row: row["ms_per_frame"])

    out_json = OUT_DIR / "runtime_pareto_short.json"
    out_json.write_text(json.dumps(_jsonable({"metadata": metadata, "rows": rows}), indent=2))
    table_path = _write_table(rows)
    fig_path = _write_figure(rows)

    print(f"ICP frontend: {icp_ms:.2f} ms/frame")
    if kiss_ms is not None:
        print(f"KISS-ICP: {kiss_ms:.2f} ms/frame")
    else:
        print("KISS-ICP runtime skipped: package not available")
    print(f"Saved -> {out_json}")
    print(f"Saved -> {table_path}")
    print(f"Saved -> {fig_path}")


if __name__ == "__main__":
    main()
