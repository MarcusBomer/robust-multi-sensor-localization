#!/usr/bin/env python3
"""Sensor degradation experiments with dual protocol support.

Simulates low-cost IMU characteristics by degrading OXTS signals:
  1. Velocity noise — Gaussian noise added to (vf, vl, vu)
  2. Gyro bias — constant bias added to (wf, wl, wu)
  3. GPS dropout — velocity zeroed for configurable intervals
LiDAR-side controlled degradations can also be injected through
``collect_degraded(..., lidar_degradation=...)`` for rain/fog sparsity and
geometry-degeneracy stress tests.

Evaluates Analytical, EKF, and MLP(LOO-clean) fusion under each degradation.
MLP uses weights trained on clean data to test cross-condition generalization.
"""

from __future__ import annotations

import json, os, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.evaluation import chain_poses, compute_metrics
from msloc.imu_lidar.degradation import (
    DegradationConfig,
    LidarDegradationConfig,
    apply_degradation,
    apply_lidar_degradation,
)
from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.ekf import SE3EKF, from_Rt
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import (
    analytical_fusion_alpha, blend_SE3, collect_training_samples,
    fusion_features, train_fusion_mlp,
)
from msloc.imu_lidar.oxts import load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt
from msloc.kitti_protocol import (
    DEFAULT_EVAL_SEQS,
    all_protocol_frame_maps,
    config_paths,
    ground_truth_paths,
    loo_splits,
)

PROTOCOL = os.environ.get("PROTOCOL", "short")  # "short" or "full"
MAX_FRAMES_MAP = all_protocol_frame_maps()

OUT_DIR = REPO / "outputs"
CACHE_DIR = OUT_DIR / "cache" / "degrad" / PROTOCOL
TABLE_DIR = OUT_DIR / "tables" / PROTOCOL
FIG_DIR = OUT_DIR / "figures" / PROTOCOL
WEIGHTS_DIR = OUT_DIR / "mlp_weights" / PROTOCOL
for d in [CACHE_DIR, TABLE_DIR, FIG_DIR, WEIGHTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CONFIGS = config_paths(REPO)
GT_PATHS = ground_truth_paths()
ALL_SEQS = list(DEFAULT_EVAL_SEQS)

_IMU_TO_VELO_TX, _IMU_TO_VELO_TY, _IMU_TO_VELO_TZ = 0.81, 0.32, 1.73

LOO_SPLITS = loo_splits(DEFAULT_EVAL_SEQS)


def _load_T_imu_velo(cfg: dict) -> np.ndarray:
    T_IV = np.eye(4, dtype=np.float64)
    T_IV[0, 3] = float(cfg.get("extrinsics", {}).get("imu_to_velo_tx", _IMU_TO_VELO_TX))
    T_IV[1, 3] = float(cfg.get("extrinsics", {}).get("imu_to_velo_ty", _IMU_TO_VELO_TY))
    T_IV[2, 3] = float(cfg.get("extrinsics", {}).get("imu_to_velo_tz", _IMU_TO_VELO_TZ))
    return T_IV


def _adjoint(T_rel: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
    return T_ab @ T_rel @ np.linalg.inv(T_ab)


# ---------------------------------------------------------------------------
# Degradation-aware data collection (modified copy of collect_sequence)
# ---------------------------------------------------------------------------

def collect_degraded(seq_id: str, rng: np.random.Generator,
                     degradation: DegradationConfig,
                     degrad_rng: np.random.Generator,
                     lidar_degradation: LidarDegradationConfig | None = None) -> dict:
    """Collect per-frame data under sensor degradation. Cached separately."""
    max_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    key = repr(degradation) if repr(degradation) else "clean"
    if lidar_degradation is not None and repr(lidar_degradation) != "clean_lidar":
        key = f"{key}_{repr(lidar_degradation)}"
    cache_path = CACHE_DIR / f"lio_v2_{seq_id}_n{max_frames}_degrad_{key}.npz"
    if cache_path.exists():
        data = dict(np.load(cache_path, allow_pickle=True))
        return {k: list(data[k]) if k in ("t_imu","t_icp","R_imu","R_icp",
                "rmse","features","t_gt","dt_list") else data[k]
                for k in data.keys()}

    cfg = load_yaml_config(CONFIGS[seq_id])
    data_root = resolve_data_root(cfg, CONFIGS[seq_id])
    seq_cfg = cfg.get("sequence", {})
    calib_path = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, GT_PATHS[seq_id])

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
    T_CI = np.linalg.inv(T_IC)

    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))
    _, ox_packets = load_oxts_sequence(sync_dir)
    t_series = load_oxts_timestamps_seconds(sync_dir)
    gt_poses = load_kitti_poses_txt(gt_file)
    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], gt_poses.shape[0], max_frames)

    T_WC_gt = np.zeros((n_avail, 4, 4), dtype=np.float64)
    for i in range(n_avail):
        T_WC = np.eye(4); T_WC[:3, :] = gt_poses[i]; T_WC_gt[i] = T_WC

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if lidar_degradation is not None:
            xyz = apply_lidar_degradation(xyz, lidar_degradation, degrad_rng)
        if z_clip > 0:
            xyz = xyz[np.abs(xyz[:, 2]) < z_clip]
        if voxel_size > 0:
            return voxel_downsample(xyz, voxel_size, rng=rng)
        return random_downsample(xyz, max_pts, rng=rng)

    t_imu_l, t_icp_l, R_imu_l, R_icp_l, rmse_l = [], [], [], [], []
    t_gt_l, feats_l, dt_l = [], [], []
    t_elapsed = 0.0

    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        dt_l.append(dt)

        # --- degraded IMU delta ---
        w = np.asarray([ox0.wf, ox0.wl, ox0.wu], dtype=np.float64)
        v = np.asarray([ox0.vf, ox0.vl, ox0.vu], dtype=np.float64)
        if degradation is not None:
            v_deg, w_deg = apply_degradation(v, w, degradation, t_elapsed, degrad_rng)
        else:
            v_deg, w_deg = v, w
        R_imu = rotvec_to_matrix(w_deg * max(dt, 1e-9))
        t_imu = v_deg * dt
        R_imu_l.append(R_imu); t_imu_l.append(t_imu)

        # ICP init via adjoint (LiDAR is NOT degraded — only IMU is)
        T_rel_imu_init = np.eye(4); T_rel_imu_init[:3,:3] = R_imu; T_rel_imu_init[:3,3] = t_imu
        T_rel_velo_init = _adjoint(T_rel_imu_init, T_IV)

        src = scan_xyz(bins[i + 1]); tgt = scan_xyz(bins[i])
        R_icp_v, t_icp_v, rmse = icp_point_to_point(
            src, tgt, R_init=T_rel_velo_init[:3,:3], t_init=T_rel_velo_init[:3,3],
            max_iterations=icp_iters,
        )

        T_rel_icp_velo = np.eye(4); T_rel_icp_velo[:3,:3] = R_icp_v; T_rel_icp_velo[:3,3] = t_icp_v
        T_rel_icp_imu = _adjoint(T_rel_icp_velo, T_VI)
        R_icp_l.append(T_rel_icp_imu[:3,:3]); t_icp_l.append(T_rel_icp_imu[:3,3])
        rmse_l.append(rmse)

        T_WI_gt_i = T_WC_gt[i] @ T_CI
        T_WI_gt_j = T_WC_gt[i + 1] @ T_CI
        T_rel_gt = np.linalg.inv(T_WI_gt_i) @ T_WI_gt_j
        t_gt_l.append(T_rel_gt[:3, 3])

        feats_l.append(fusion_features(
            t_imu=t_imu, t_icp=T_rel_icp_imu[:3,3], icp_rmse=rmse,
            gyro_norm=float(np.linalg.norm(w_deg)),
            vel_norm=float(np.linalg.norm(v_deg)),
            dt=dt,
        ))

        t_elapsed += dt

    np.savez_compressed(cache_path,
        t_imu=np.array(t_imu_l), t_icp=np.array(t_icp_l),
        R_imu=np.array(R_imu_l), R_icp=np.array(R_icp_l),
        rmse=np.array(rmse_l), features=np.array(feats_l),
        t_gt=np.array(t_gt_l), dt_list=np.array(dt_l),
        T_WC_gt=T_WC_gt, T_CI=T_CI,
    )
    return {
        "t_imu": t_imu_l, "t_icp": t_icp_l, "R_imu": R_imu_l, "R_icp": R_icp_l,
        "rmse": rmse_l, "features": feats_l, "t_gt": t_gt_l, "dt_list": dt_l,
        "T_WC_gt": T_WC_gt, "T_CI": T_CI,
    }


# ---------------------------------------------------------------------------
# Fusion evaluation on cached data
# ---------------------------------------------------------------------------

def evaluate_fusion(cache: dict, method: str, *,
                    mlp=None, rmse_low=0.3, rmse_high=1.5, max_alpha=0.5) -> np.ndarray:
    """Run one fusion method and return camera-frame poses (N, 3, 4)."""
    n = len(cache["t_imu"])
    T_IC = cache["T_CI"]  # stored as T_CI but is actually T_IC (camera→IMU)

    if method == "IMU Only":
        deltas = list(zip(cache["R_imu"], cache["t_imu"]))
    elif method == "ICP Only":
        deltas = list(zip(cache["R_icp"], cache["t_icp"]))
    elif method == "Analytical":
        deltas = []
        for i in range(n):
            alpha = analytical_fusion_alpha(
                cache["rmse"][i], rmse_low=rmse_low, rmse_high=rmse_high,
                t_imu=cache["t_imu"][i], t_icp=cache["t_icp"][i],
            )
            alpha = min(alpha, max_alpha)
            R, t = blend_SE3(R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                             R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                             alpha=alpha)
            deltas.append((R, t))
    elif method == "EKF":
        ekf = SE3EKF()
        poses_list = [np.eye(4) @ T_IC]
        for i in range(n):
            ekf.predict(from_Rt(cache["R_imu"][i], cache["t_imu"][i]),
                       dt=cache["dt_list"][i])
            ekf.update(from_Rt(cache["R_icp"][i], cache["t_icp"][i]),
                      icp_rmse=cache["rmse"][i])
            T_WI = ekf.get_pose()
            poses_list.append(T_WI @ T_IC)
        out = np.zeros((len(poses_list), 3, 4), dtype=np.float64)
        for i, T in enumerate(poses_list):
            out[i] = T[:3, :4]
        return out
    elif method == "MLP":
        deltas = []
        for i in range(n):
            alpha = mlp.forward_numpy(cache["features"][i])
            R, t = blend_SE3(R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                             R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                             alpha=alpha)
            deltas.append((R, t))
    else:
        raise ValueError(f"Unknown method: {method}")

    return chain_poses(deltas, T_IC)


# ---------------------------------------------------------------------------
# Degradation test grids
# ---------------------------------------------------------------------------

DEGRAD_GRIDS = {
    "Velocity Noise": [
        ("Clean", DegradationConfig()),
        (r"$\sigma=0.01$ m/s", DegradationConfig(vel_noise_std=0.01)),
        (r"$\sigma=0.05$ m/s", DegradationConfig(vel_noise_std=0.05)),
        (r"$\sigma=0.10$ m/s", DegradationConfig(vel_noise_std=0.10)),
    ],
    "Gyro Bias": [
        ("Clean", DegradationConfig()),
        ("b=0.01 rad/s", DegradationConfig(gyro_bias=0.01)),
        ("b=0.05 rad/s", DegradationConfig(gyro_bias=0.05)),
        ("b=0.10 rad/s", DegradationConfig(gyro_bias=0.10)),
    ],
    "GPS Dropout": [
        ("Clean", DegradationConfig()),
        ("30s/5s", DegradationConfig(gps_dropout_interval=30.0, gps_dropout_duration=5.0)),
        ("30s/10s", DegradationConfig(gps_dropout_interval=30.0, gps_dropout_duration=10.0)),
        ("30s/20s", DegradationConfig(gps_dropout_interval=30.0, gps_dropout_duration=20.0)),
    ],
}

METHODS = ["Analytical", "EKF", "MLP"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(0)
    degrad_rng = np.random.default_rng(42)

    # ---- Train MLP on clean data (LOO) ----
    print("=" * 60)
    print("Training MLP on clean data (LOO)")
    clean_caches = {}
    for seq_id in ALL_SEQS:
        clean_caches[seq_id] = collect_degraded(
            seq_id, rng, DegradationConfig(), degrad_rng,
        )
        print(f"  seq{seq_id}: {len(clean_caches[seq_id]['t_imu'])} frames")

    mlp_models = {}
    for fold_name, train_seqs, test_seqs in LOO_SPLITS:
        all_X, all_y = [], []
        for tseq in train_seqs:
            c = clean_caches[tseq]
            X, y = collect_training_samples(
                c["t_imu"], c["t_icp"], c["t_gt"], c["features"],
            )
            all_X.append(X); all_y.append(y)
        X_train = np.concatenate(all_X); y_train = np.concatenate(all_y)
        mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
        mlp_models[fold_name] = mlp
        print(f"  {fold_name}: {len(X_train)} training samples")

    # ---- Run degradation experiments ----
    all_results = {}
    for degrad_name, grid in DEGRAD_GRIDS.items():
        print(f"\n{'='*60}")
        print(f"Degradation: {degrad_name}")
        all_results[degrad_name] = {}

        for label, cfg in grid:
            cfg_key = repr(cfg)
            print(f"\n  [{label}]")
            all_results[degrad_name][label] = {}

            for seq_id in ALL_SEQS:
                cache = collect_degraded(seq_id, rng, cfg, degrad_rng)
                seq_results = {}

                for method in METHODS:
                    if method == "MLP":
                        # Use MLP trained on clean LOO for this test seq
                        for fold_name, _, test_seqs in LOO_SPLITS:
                            if seq_id in test_seqs:
                                mlp = mlp_models[fold_name]
                                break
                        poses = evaluate_fusion(cache, method, mlp=mlp)
                    else:
                        poses = evaluate_fusion(cache, method)
                    seq_results[method] = compute_metrics(poses, cache["T_WC_gt"])

                all_results[degrad_name][label][seq_id] = seq_results
                ate = seq_results["MLP"]["ate_sim3"]
                print(f"    seq{seq_id}: MLP ATE={ate:.4f}m")

    # ---- Save JSON ----
    out_json = OUT_DIR / f"degradation_results_{PROTOCOL}.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_json}")

    # ---- Generate LaTeX tables ----
    for degrad_name, grid in DEGRAD_GRIDS.items():
        fname_slug = degrad_name.lower().replace(" ", "_")
        lines = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(
            r"\caption{" + f"Degradation experiment: {degrad_name}. "
            r"ATE(Sim3) in metres. MLP uses weights trained on clean LOO data. "
            r"Clean is the within-experiment reference generated from the degradation cache.}"
        )
        lines.append(r"\label{tab:degrad_" + fname_slug + "}")
        ncols = len(ALL_SEQS) * len(METHODS)
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{@{}l" + "r" * ncols + r"@{}}")
        lines.append(r"\toprule")
        seq_header = r"\textbf{Level}"
        for s in ALL_SEQS:
            seq_header += f" & \\multicolumn{{{len(METHODS)}}}{{c}}{{\\textbf{{Seq {s}}}}}"
        lines.append(seq_header + r" \\")
        method_header = ""
        for _s in ALL_SEQS:
            for m in METHODS:
                method_header += f" & \\textbf{{{m}}}"
        lines.append(method_header + r" \\")
        lines.append(r"\midrule")

        for label, cfg in grid:
            row = f"  {label}"
            for seq_id in ALL_SEQS:
                for method in METHODS:
                    ate = all_results[degrad_name][label][seq_id][method]["ate_sim3"]
                    row += f" & {ate:.3f}"
            row += r" \\"
            lines.append(row)

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"}")
        lines.append(r"\end{table}")

        table_path = TABLE_DIR / f"table_degrad_{fname_slug}.tex"
        with open(table_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Saved → {table_path}")

    # ---- Generate degradation figure ----
    generate_degradation_figure(all_results)


def generate_degradation_figure(results: dict):
    """Plot ATE vs degradation level for each (type, sequence, method)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping figure")
        return

    degrad_types = list(DEGRAD_GRIDS.keys())
    fig, axes = plt.subplots(
        len(degrad_types), len(ALL_SEQS),
        figsize=(12, 9), sharex="col",
    )
    if len(degrad_types) == 1:
        axes = axes.reshape(1, -1)
    if len(ALL_SEQS) == 1:
        axes = axes.reshape(-1, 1)

    colors = {"Analytical": "#2196F3", "EKF": "#FF9800", "MLP": "#4CAF50"}
    markers = {"Analytical": "s", "EKF": "^", "MLP": "o"}

    for row, degrad_name in enumerate(degrad_types):
        grid = DEGRAD_GRIDS[degrad_name]
        x_labels = [label for label, _ in grid]
        x_idx = list(range(len(x_labels)))

        for col, seq_id in enumerate(ALL_SEQS):
            ax = axes[row][col]
            for method in METHODS:
                ates = [results[degrad_name][label][seq_id][method]["ate_sim3"]
                        for label, _ in grid]
                ax.plot(x_idx, ates, marker=markers[method], color=colors[method],
                        label=method, linewidth=1.5, markersize=6)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels, fontsize=8, rotation=30)
            if row == 0:
                ax.set_title(f"Seq {seq_id}", fontsize=11)
            if row == len(degrad_types) - 1:
                ax.set_xlabel("Degradation Level")
            if col == 0:
                ax.set_ylabel(f"{degrad_name}\nATE(Sim3) [m]", fontsize=9)
            ax.legend(fontsize=7, framealpha=0.8)
            ax.grid(True, alpha=0.3)

    fig.suptitle("Fusion Robustness Under Sensor Degradation", fontsize=13, y=1.01)
    fig.tight_layout()
    fig_path = FIG_DIR / "fig_degradation.pdf"
    fig.savefig(fig_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved → {fig_path}")


if __name__ == "__main__":
    main()
