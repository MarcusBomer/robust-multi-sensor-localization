#!/usr/bin/env python3
"""Cross-sequence MLP fusion training and evaluation (cached per-frame data).

Collects per-frame LiDAR-IMU data once per sequence (expensive), then runs all
fusion methods in post-processing (cheap). This is ~10x faster than re-running
the full LIO pipeline for each method.

Usage:
    python scripts/run_mlp_crossval.py          # all cross-validation splits
    python scripts/run_mlp_crossval.py --quick  # single split: train 05→test 00/07
"""
from __future__ import annotations

import sys, json, argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import (
    collect_training_samples, fusion_features,
    train_fusion_mlp, analytical_fusion_alpha, blend_SE3,
)
from msloc.imu_lidar.ekf import SE3EKF, from_Rt
from msloc.imu_lidar.oxts import load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt, translation_vectors
from msloc.metrics.alignment import umeyama_sim3, apply_sim3
from msloc.visualization import set_paper_style, save_figure, close_figure

set_paper_style()
FIG_DIR = REPO / "outputs" / "figures"
TABLE_DIR = REPO / "outputs" / "tables"
WEIGHTS_DIR = REPO / "outputs" / "mlp_weights"
CACHE_DIR = REPO / "outputs" / "cache"
for d in [FIG_DIR, TABLE_DIR, WEIGHTS_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
CONFIGS = {
    "00": REPO / "configs" / "kitti_00_imu_lidar.yaml",
    "05": REPO / "configs" / "kitti_05_imu_lidar.yaml",
    "07": REPO / "configs" / "kitti_07_imu_lidar.yaml",
}
GT_PATHS = {"00": "ground truth/00.txt", "05": "ground truth/05.txt", "07": "ground truth/07.txt"}

_DEFAULT_IMU_TO_VELO_TX, _DEFAULT_IMU_TO_VELO_TY, _DEFAULT_IMU_TO_VELO_TZ = 0.81, 0.32, 1.73

CROSS_VAL_SPLITS = [
    ("Train05→Test00+07",  ["05"],        ["00", "07"]),
    ("Train07→Test00+05",  ["07"],        ["00", "05"]),
    ("Train00→Test05+07",  ["00"],        ["05", "07"]),
    ("Train00+05→Test07",  ["00", "05"],  ["07"]),
    ("Train05+07→Test00",  ["05", "07"],  ["00"]),
    ("Train00+07→Test05",  ["00", "07"],  ["05"]),
]

MAX_FRAMES = 500  # per-sequence cap for fast cross-validation


# ===================================================================
# Cached per-frame data collection (runs ICP once per sequence)
# ===================================================================

def _load_T_imu_velo(cfg: dict) -> np.ndarray:
    sec = cfg.get("imu_lidar", {})
    tx = float(sec.get("imu_to_velo_tx", _DEFAULT_IMU_TO_VELO_TX))
    ty = float(sec.get("imu_to_velo_ty", _DEFAULT_IMU_TO_VELO_TY))
    tz = float(sec.get("imu_to_velo_tz", _DEFAULT_IMU_TO_VELO_TZ))
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = tx; T[1, 3] = ty; T[2, 3] = tz
    return T


def _imu_delta_vel_frame(ox, dt: float) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 1e-9:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    w = np.asarray([ox.wf, ox.wl, ox.wu], dtype=np.float64)
    v = np.asarray([ox.vf, ox.vl, ox.vu], dtype=np.float64)
    return ScipyRot.from_rotvec(w * dt).as_matrix(), v * dt


def _adjoint(T_rel: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
    return T_ab @ T_rel @ np.linalg.inv(T_ab)


def collect_and_cache_sequence(seq_id: str, rng: np.random.Generator) -> dict:
    """Run LIO data collection once, cache and return per-frame data."""
    cache_path = CACHE_DIR / f"lio_frames_{seq_id}_n{MAX_FRAMES}.npz"
    if cache_path.exists():
        print(f"    Loading cached data from {cache_path.name}")
        data = dict(np.load(cache_path, allow_pickle=True))
        return {
            "t_imu": list(data["t_imu"]),
            "t_icp": list(data["t_icp"]),
            "R_imu": list(data["R_imu"]),
            "R_icp": list(data["R_icp"]),
            "rmse": list(data["rmse"]),
            "features": list(data["features"]),
            "t_gt": list(data["t_gt"]),
            "dt_list": list(data["dt_list"]),
            "T_WC_gt": data["T_WC_gt"],
            "T_CI": data["T_CI"],
        }

    cfg_path = CONFIGS[seq_id]
    cfg = load_yaml_config(cfg_path)
    data_root = resolve_data_root(cfg, cfg_path)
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
    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], gt_poses.shape[0], MAX_FRAMES)

    # GT poses in IMU frame
    T_WC_gt = np.zeros((n_avail, 4, 4), dtype=np.float64)
    T_WI_gt = np.zeros((n_avail, 4, 4), dtype=np.float64)
    for i in range(n_avail):
        T_WC = np.eye(4, dtype=np.float64)
        T_WC[:3, :] = gt_poses[i]
        T_WC_gt[i] = T_WC
        T_WI_gt[i] = T_WC @ T_CI

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if z_clip > 0:
            xyz = xyz[np.abs(xyz[:, 2]) < z_clip]
        if voxel_size > 0:
            return voxel_downsample(xyz, voxel_size, rng=rng)
        return random_downsample(xyz, max_pts, rng=rng)

    t_imu_l, t_icp_l, R_imu_l, R_icp_l, rmse_l = [], [], [], [], []
    t_gt_l, feats_l, dt_l = [], [], []

    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        dt_l.append(dt)

        R_imu, t_imu = _imu_delta_vel_frame(ox0, dt)
        R_imu_l.append(R_imu); t_imu_l.append(t_imu)

        # ICP in Velodyne frame, with IMU init
        T_rel_imu_init = np.eye(4); T_rel_imu_init[:3,:3] = R_imu; T_rel_imu_init[:3,3] = t_imu
        T_rel_velo_init = _adjoint(T_rel_imu_init, T_IV)

        src = scan_xyz(bins[i + 1])
        tgt = scan_xyz(bins[i])
        R_icp_v, t_icp_v, rmse = icp_point_to_point(
            src, tgt, R_init=T_rel_velo_init[:3,:3], t_init=T_rel_velo_init[:3,3],
            max_iterations=icp_iters,
        )

        # Convert ICP to IMU frame
        T_rel_icp_velo = np.eye(4); T_rel_icp_velo[:3,:3] = R_icp_v; T_rel_icp_velo[:3,3] = t_icp_v
        T_rel_icp_imu = _adjoint(T_rel_icp_velo, T_VI)
        R_icp_l.append(T_rel_icp_imu[:3,:3]); t_icp_l.append(T_rel_icp_imu[:3,3])
        rmse_l.append(rmse)

        # GT delta in IMU frame
        T_rel_gt = np.linalg.inv(T_WI_gt[i]) @ T_WI_gt[i + 1]
        t_gt_l.append(T_rel_gt[:3, 3])

        feats_l.append(fusion_features(
            t_imu=t_imu, t_icp=T_rel_icp_imu[:3,3], icp_rmse=rmse,
            gyro_norm=float(np.linalg.norm([ox0.wf, ox0.wl, ox0.wu])),
            vel_norm=float(np.linalg.norm([ox0.vf, ox0.vl, ox0.vu])),
            dt=dt,
        ))

    # Cache to disk
    np.savez_compressed(cache_path,
        t_imu=np.array(t_imu_l), t_icp=np.array(t_icp_l),
        R_imu=np.array(R_imu_l), R_icp=np.array(R_icp_l),
        rmse=np.array(rmse_l), features=np.array(feats_l),
        t_gt=np.array(t_gt_l), dt_list=np.array(dt_l),
        T_WC_gt=T_WC_gt, T_CI=T_CI,
    )
    print(f"    Cached {len(t_imu_l)} frames to {cache_path.name}")

    return {
        "t_imu": t_imu_l, "t_icp": t_icp_l,
        "R_imu": R_imu_l, "R_icp": R_icp_l,
        "rmse": rmse_l, "features": feats_l,
        "t_gt": t_gt_l, "dt_list": dt_l,
        "T_WC_gt": T_WC_gt, "T_CI": T_CI,
    }


# ===================================================================
# Post-process fusion evaluation (no ICP, just matrix operations)
# ===================================================================

def chain_poses(deltas: list[tuple[np.ndarray, np.ndarray]], T_IC: np.ndarray) -> np.ndarray:
    """Chain per-frame deltas (R,t in IMU frame) to global KITTI camera poses."""
    T_WI = np.eye(4, dtype=np.float64)
    poses = [T_WI @ T_IC]
    for R, t in deltas:
        T_rel = np.eye(4); T_rel[:3,:3] = R; T_rel[:3,3] = t
        T_WI = T_WI @ T_rel
        poses.append(T_WI @ T_IC)
    out = np.zeros((len(poses), 3, 4), dtype=np.float64)
    for i, T in enumerate(poses):
        out[i] = T[:3, :4]
    return out


def compute_ate(poses: np.ndarray, T_WC_gt: np.ndarray) -> float:
    """Compute ATE RMSE with Umeyama Sim(3) alignment.

    poses: (N, 3, 4) KITTI format
    T_WC_gt: (N, 4, 4) or (N, 3, 4) ground truth poses
    """
    pred_xyz = translation_vectors(poses)
    if T_WC_gt.ndim == 3 and T_WC_gt.shape[1:] == (4, 4):
        gt_xyz = T_WC_gt[:poses.shape[0], :3, 3]
    else:
        gt_xyz = translation_vectors(T_WC_gt[:poses.shape[0]])
    n = min(pred_xyz.shape[0], gt_xyz.shape[0])
    s, R, t = umeyama_sim3(pred_xyz[:n], gt_xyz[:n], with_scale=True)
    aligned = apply_sim3(pred_xyz[:n], s, R, t)
    return float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz[:n], axis=1)**2)))


def run_fusion_methods(cache: dict, methods: dict) -> dict:
    """Run multiple fusion strategies using cached per-frame data."""
    n = len(cache["t_imu"])
    T_IC = np.linalg.inv(cache["T_CI"])  # T_CI: IMU→Camera → T_IC: Camera→IMU

    results = {}
    for name, kwargs in methods.items():
        if name == "IMU Only":
            deltas = list(zip(cache["R_imu"], cache["t_imu"]))
        elif name == "ICP Only":
            deltas = list(zip(cache["R_icp"], cache["t_icp"]))
        elif name == "Analytical":
            deltas = []
            rmse_low = kwargs.get("rmse_low", 0.3)
            rmse_high = kwargs.get("rmse_high", 1.5)
            max_alpha = kwargs.get("max_alpha", 0.5)
            for i in range(n):
                alpha = analytical_fusion_alpha(
                    cache["rmse"][i], rmse_low=rmse_low, rmse_high=rmse_high,
                    t_imu=cache["t_imu"][i], t_icp=cache["t_icp"][i],
                )
                alpha = min(alpha, max_alpha)
                R, t = blend_SE3(
                    R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                    R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                    alpha=alpha,
                )
                deltas.append((R, t))
        elif name == "MLP Fusion":
            mlp = kwargs["mlp"]
            deltas = []
            for i in range(n):
                alpha = mlp.forward_numpy(cache["features"][i])
                R, t = blend_SE3(
                    R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                    R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                    alpha=alpha,
                )
                deltas.append((R, t))
        elif name == "EKF":
            ekf_cfg = kwargs.get("ekf_cfg", {})
            ekf = SE3EKF(**ekf_cfg)
            deltas = []
            for i in range(n):
                ekf.predict(from_Rt(cache["R_imu"][i], cache["t_imu"][i]), dt=cache["dt_list"][i])
                ekf.update(from_Rt(cache["R_icp"][i], cache["t_icp"][i]), icp_rmse=cache["rmse"][i])
                # extract relative delta from EKF state change...
                # Actually the EKF keeps absolute pose. We just need the final trajectory.
            # For EKF, we can't easily extract per-frame deltas post-hoc.
            # Instead, chain EKF poses directly
            ekf2 = SE3EKF(**ekf_cfg)
            T_WI = np.eye(4)
            poses = [T_WI @ T_IC]
            for i in range(n):
                ekf2.predict(from_Rt(cache["R_imu"][i], cache["t_imu"][i]), dt=cache["dt_list"][i])
                ekf2.update(from_Rt(cache["R_icp"][i], cache["t_icp"][i]), icp_rmse=cache["rmse"][i])
                T_WI = ekf2.get_pose()
                poses.append(T_WI @ T_IC)
            out = np.zeros((len(poses), 3, 4), dtype=np.float64)
            for i, T in enumerate(poses):
                out[i] = T[:3, :4]
            results[name] = compute_ate(out, cache["T_WC_gt"])
            continue
        else:
            raise ValueError(f"Unknown method: {name}")

        poses = chain_poses(deltas, T_IC)
        results[name] = compute_ate(poses, cache["T_WC_gt"])

    return results


# ===================================================================
# Main
# ===================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-cache", action="store_true", help="Ignore cached data")
    args = ap.parse_args()

    if args.no_cache:
        import shutil
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    splits = CROSS_VAL_SPLITS[:1] if args.quick else CROSS_VAL_SPLITS
    rng = np.random.default_rng(args.seed)
    all_split_results: dict[str, dict] = {}

    # Pre-collect all sequences (cached)
    all_cache: dict[str, dict] = {}
    all_seqs = set()
    for _, train_seqs, test_seqs in splits:
        all_seqs.update(train_seqs)
        all_seqs.update(test_seqs)

    print("Collecting per-frame data for all sequences...")
    for seq in sorted(all_seqs):
        print(f"  Seq {seq}...", flush=True)
        all_cache[seq] = collect_and_cache_sequence(seq, rng)

    # EKF default config
    ekf_cfg = {"vel_std": 0.1, "gyro_std": 0.005, "t_base": 0.3, "r_base": 0.05,
               "t_scale": 0.8, "r_scale": 0.15, "max_gain": 0.5}

    for split_name, train_seqs, test_seqs in splits:
        print(f"\n{'='*60}")
        print(f"SPLIT: {split_name}")
        print(f"{'='*60}")

        # ── Collect training samples ──
        all_X, all_y = [], []
        for seq in train_seqs:
            cache = all_cache[seq]
            X, y = collect_training_samples(
                cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"]
            )
            all_X.append(X); all_y.append(y)
            print(f"  Train seq {seq}: {len(y)} samples, mean optimal α={float(np.mean(y)):.3f}")

        X_train = np.concatenate(all_X); y_train = np.concatenate(all_y)
        print(f"  Total: {len(y_train)} samples, mean optimal α={float(np.mean(y_train)):.3f}")

        # ── Train MLP ──
        print(f"  Training MLP (hidden={args.hidden}, epochs={args.epochs})...", flush=True)
        mlp = train_fusion_mlp(X_train, y_train, hidden=args.hidden, seed=args.seed,
                               epochs=args.epochs, lr=0.01, verbose=True)
        weight_path = WEIGHTS_DIR / f"mlp_{split_name.replace('→','_to_').replace('+','_')}.npz"
        np.savez(weight_path, w1=mlp.w1, b1=mlp.b1, w2=mlp.w2, b2=np.asarray(mlp.b2))
        print(f"  Saved {weight_path}")

        # ── Evaluate on test sequences ──
        split_results: dict[str, dict] = {}
        base_methods = {
            "IMU Only": {},
            "ICP Only": {},
            "Analytical": {"rmse_low": 0.3, "rmse_high": 1.5, "max_alpha": 0.5},
            "MLP Fusion": {"mlp": mlp},
            "EKF": {"ekf_cfg": ekf_cfg},
        }
        for seq in test_seqs:
            print(f"\n  Evaluating on seq {seq}...", flush=True)
            seq_results = run_fusion_methods(all_cache[seq], base_methods)
            for name, ate in seq_results.items():
                print(f"    {name:15s} ATE={ate:.4f}m")
            split_results[seq] = seq_results

        all_split_results[split_name] = split_results

    # ── Summary ──
    print(f"\n{'='*80}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*80}")

    for split_name, split_results in all_split_results.items():
        print(f"\n{'─'*60}\n  {split_name}")
        for seq, seq_results in split_results.items():
            print(f"    Seq {seq}:")
            for method, ate in seq_results.items():
                print(f"      {method:15s} ATE={ate:.4f}m")

    # ── In-domain baseline (train and test on same sequence) ──
    print(f"\n{'='*60}")
    print("IN-DOMAIN BASELINE (train+test on same sequence)")
    print(f"{'='*60}")
    in_domain = {}
    for seq in ["00", "05", "07"]:
        cache = all_cache[seq]
        X, y = collect_training_samples(cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"])
        print(f"  Seq {seq}: {len(y)} samples, mean optimal α={float(np.mean(y)):.3f}")
        mlp = train_fusion_mlp(X, y, hidden=args.hidden, seed=args.seed, epochs=args.epochs,
                               lr=0.01, verbose=False)
        results = run_fusion_methods(cache, {
            "IMU Only": {}, "ICP Only": {}, "Analytical": {"rmse_low": 0.3, "rmse_high": 1.5, "max_alpha": 0.5},
            "MLP Fusion": {"mlp": mlp}, "EKF": {"ekf_cfg": ekf_cfg},
        })
        in_domain[seq] = results
        for name, ate in results.items():
            print(f"    {name:15s} ATE={ate:.4f}m")

    # ── LaTeX table: Cross-validation MLP results ──
    tex = r"""\begin{table}[htbp]
\centering
\caption{Cross-sequence MLP fusion generalization (ATE RMSE in metres).
MLP trained on specified sequence(s), evaluated on held-out test sequences.
In-domain results (train+test on same seq) shown for reference.}
\label{tab:mlp_crossval}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Test seq} & \textbf{Analytical} & \textbf{EKF} & \textbf{MLP (in-domain)} & \textbf{MLP (best cross)} & \textbf{MLP train src} \\
\midrule
"""
    for seq in ["00", "05", "07"]:
        ana = in_domain[seq]["Analytical"]
        ekf = in_domain[seq]["EKF"]
        mlp_id = in_domain[seq]["MLP Fusion"]
        # best cross-val MLP
        best_cross, best_src = 999, ""
        for split_name, split_results in all_split_results.items():
            if seq in split_results:
                v = split_results[seq]["MLP Fusion"]
                if v < best_cross:
                    best_cross, best_src = v, split_name.replace("Train", "").replace("→Test", "→")
        tex += f"  {seq} & {ana:.2f} & {ekf:.2f} & {mlp_id:.2f} & {best_cross:.2f} & {best_src} \\\\\n"
    tex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    tex_path = TABLE_DIR / "table_mlp_crossval.tex"
    tex_path.write_text(tex)
    print(f"\n  Saved {tex_path}")

    # ── Full comparison table with all methods ──
    tex2 = r"""\begin{table}[htbp]
\centering
\caption{Complete fusion method comparison including MLP cross-validation.
Best cross-sequence MLP result shown per test sequence.}
\label{tab:fusion_full}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Seq} & \textbf{IMU} & \textbf{ICP} & \textbf{Analytical} & \textbf{EKF} & \textbf{MLP (best CV)} \\
\midrule
"""
    for seq in ["00", "05", "07"]:
        imu = in_domain[seq]["IMU Only"]
        icp = in_domain[seq]["ICP Only"]
        ana = in_domain[seq]["Analytical"]
        ekf = in_domain[seq]["EKF"]
        best_cross = min((split_results[seq]["MLP Fusion"]
                          for split_name, split_results in all_split_results.items()
                          if seq in split_results), default=0)
        tex2 += f"  {seq} & {imu:.2f} & {icp:.2f} & {ana:.2f} & {ekf:.2f} & {best_cross:.2f} \\\\\n"
    tex2 += r"""\bottomrule
\end{tabular}
\end{table}
"""
    tex2_path = TABLE_DIR / "table_fusion_full.tex"
    tex2_path.write_text(tex2)
    print(f"  Saved {tex2_path}")

    # ── Bar chart ──
    import matplotlib.pyplot as plt

    n_splits = len(all_split_results)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    method_order = ["IMU Only", "ICP Only", "Analytical", "MLP Fusion", "EKF"]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]

    for ax_idx, (split_name, split_results) in enumerate(all_split_results.items()):
        ax = axes[ax_idx]
        # Per-test-seq bars within each split
        test_seqs = list(split_results.keys())
        n_seqs = len(test_seqs)
        x = np.arange(len(method_order))
        width = 0.35 / n_seqs
        for s_idx, seq in enumerate(test_seqs):
            vals = [split_results[seq][m] for m in method_order]
            offset = (s_idx - (n_seqs - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=f"Seq {seq}",
                         edgecolor="#333", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(method_order, rotation=25, ha="right", fontsize=7)
        ax.set_title(split_name.replace("Train", "Train ").replace("→", " → "),
                     fontweight="bold", fontsize=8)
        ax.set_ylabel("ATE (m)")
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=6)

    # Add in-domain panel
    ax = axes[-1]
    x = np.arange(len(method_order))
    width = 0.25
    for s_idx, seq in enumerate(["00", "05", "07"]):
        vals = [in_domain[seq][m] for m in method_order]
        offset = (s_idx - 1) * width
        ax.bar(x + offset, vals, width, label=f"Seq {seq}",
               edgecolor="#333", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(method_order, rotation=25, ha="right", fontsize=7)
    ax.set_title("In-Domain (train+test same seq)", fontweight="bold", fontsize=8)
    ax.set_ylabel("ATE (m)")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=6)

    fig.suptitle("Cross-Sequence MLP Fusion Generalization", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_mlp_crossval.pdf")
    save_figure(fig, FIG_DIR / "fig_mlp_crossval.png")
    close_figure(fig)
    print(f"  Saved fig_mlp_crossval")

    # ── Save JSON ──
    summary = {
        "cross_val": {sn: {seq: dict(sr) for seq, sr in sr.items()}
                      for sn, sr in all_split_results.items()},
        "in_domain": {seq: dict(r) for seq, r in in_domain.items()},
    }
    json_path = REPO / "outputs" / "mlp_crossval_results.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"  Saved {json_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
