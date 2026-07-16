#!/usr/bin/env python3
"""Unified evaluation with strict protocol.

Fixes:
  1. All experiments use 500-frame prefix (same for main, SOTA, VO).
  2. Reports ATE(Sim3), ATE(SE3 no-scale), and KITTI-style RPE_t/RPE_r.
  3. MLP uses fixed 4-fold leave-one-out (train on 3 seqs, test on 1);
     no oracle "best cross" selection.
  4. OXTS is explicitly described as GPS/IMU integrated navigation.
"""
from __future__ import annotations

import sys, json, os
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.icp import icp_point_to_point, icp_point_to_plane
from msloc.imu_lidar.ekf import SE3EKF, from_Rt
from msloc.imu_lidar.mlp import (
    collect_training_samples, fusion_features, train_fusion_mlp,
    analytical_fusion_alpha, blend_SE3,
)
from msloc.imu_lidar.ood import MahalanobisOOD
from msloc.imu_lidar.oxts import load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt
from msloc.evaluation import compute_metrics, chain_poses
from msloc.visualization import set_paper_style

set_paper_style()

PROTOCOL = os.environ.get("PROTOCOL", "short")  # "short" or "full"
MAX_FRAMES_MAP = {
    "short": {"00": 500, "05": 500, "06": 500, "07": 500},
    "full":  {"00": 2000, "05": 2000, "06": 1101, "07": 1101},
}

OUT_DIR = REPO / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables" / PROTOCOL
WEIGHTS_DIR = OUT_DIR / "mlp_weights" / PROTOCOL
CACHE_DIR = OUT_DIR / "cache" / PROTOCOL
for d in [FIG_DIR, TABLE_DIR, WEIGHTS_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "00": REPO / "configs" / "kitti_00_imu_lidar.yaml",
    "05": REPO / "configs" / "kitti_05_imu_lidar.yaml",
    "06": REPO / "configs" / "kitti_06_imu_lidar.yaml",
    "07": REPO / "configs" / "kitti_07_imu_lidar.yaml",
}
GT_PATHS = {"00": "ground truth/00.txt", "05": "ground truth/05.txt",
            "06": "ground truth/06.txt", "07": "ground truth/07.txt"}
ALL_SEQS = ["00", "05", "06", "07"]

# OXTS extrinsics (IMU→Velodyne, vehicle FLU frame)
_IMU_TO_VELO_TX, _IMU_TO_VELO_TY, _IMU_TO_VELO_TZ = 0.81, 0.32, 1.73

# Fixed 4-fold leave-one-out splits (no oracle selection)
# Each fold: train on 3 sequences, test on the held-out one
LOO_SPLITS = [
    ("LOO-00", ["05", "06", "07"], ["00"]),
    ("LOO-05", ["00", "06", "07"], ["05"]),
    ("LOO-06", ["00", "05", "07"], ["06"]),
    ("LOO-07", ["00", "05", "06"], ["07"]),
]


# ===================================================================
# Helpers
# ===================================================================

def _load_T_imu_velo(cfg: dict) -> np.ndarray:
    sec = cfg.get("imu_lidar", {})
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = float(sec.get("imu_to_velo_tx", _IMU_TO_VELO_TX))
    T[1, 3] = float(sec.get("imu_to_velo_ty", _IMU_TO_VELO_TY))
    T[2, 3] = float(sec.get("imu_to_velo_tz", _IMU_TO_VELO_TZ))
    return T


def _imu_delta_vel_frame(ox, dt: float, *,
                         degradation=None,
                         t_elapsed: float = 0.0,
                         rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 1e-9:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    w = np.asarray([ox.wf, ox.wl, ox.wu], dtype=np.float64)
    v = np.asarray([ox.vf, ox.vl, ox.vu], dtype=np.float64)
    if degradation is not None:
        from msloc.imu_lidar.degradation import apply_degradation
        _rng = rng if rng is not None else np.random.default_rng(0)
        v, w = apply_degradation(v, w, degradation, t_elapsed, _rng)
    return rotvec_to_matrix(w * dt), v * dt


def _adjoint(T_rel: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
    return T_ab @ T_rel @ np.linalg.inv(T_ab)


# compute_metrics and chain_poses are imported from msloc.evaluation


# ===================================================================
# Per-sequence data collection (cached)
# ===================================================================

def collect_sequence(seq_id: str, rng: np.random.Generator, *,
                     use_pt2plane: bool = False) -> dict:
    """Collect per-frame IMU/ICP/GT data for one sequence (cached to NPZ)."""
    max_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    suffix = "_pt2plane" if use_pt2plane else ""
    cache_path = CACHE_DIR / f"lio_v2_{seq_id}_n{max_frames}{suffix}.npz"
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

    # GT poses in IMU frame
    T_WC_gt = np.zeros((n_avail, 4, 4), dtype=np.float64)
    for i in range(n_avail):
        T_WC = np.eye(4); T_WC[:3, :] = gt_poses[i]; T_WC_gt[i] = T_WC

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

    print(f"  Collecting {n_avail-1} frames for seq {seq_id}...", flush=True)
    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        dt_l.append(dt)

        # IMU delta (OXTS GPS/IMU integrated signal in vehicle FLU frame)
        R_imu, t_imu = _imu_delta_vel_frame(ox0, dt)
        R_imu_l.append(R_imu); t_imu_l.append(t_imu)

        # ICP init via adjoint
        T_rel_imu_init = np.eye(4); T_rel_imu_init[:3,:3] = R_imu; T_rel_imu_init[:3,3] = t_imu
        T_rel_velo_init = _adjoint(T_rel_imu_init, T_IV)

        src = scan_xyz(bins[i + 1]); tgt = scan_xyz(bins[i])
        if use_pt2plane:
            R_icp_v, t_icp_v, rmse = icp_point_to_plane(
                src, tgt, R_init=T_rel_velo_init[:3,:3], t_init=T_rel_velo_init[:3,3],
                max_iterations=icp_iters,
            )
        else:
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
        T_WI_gt_i = T_WC_gt[i] @ T_CI
        T_WI_gt_j = T_WC_gt[i + 1] @ T_CI
        T_rel_gt = np.linalg.inv(T_WI_gt_i) @ T_WI_gt_j
        t_gt_l.append(T_rel_gt[:3, 3])

        feats_l.append(fusion_features(
            t_imu=t_imu, t_icp=T_rel_icp_imu[:3,3], icp_rmse=rmse,
            gyro_norm=float(np.linalg.norm([ox0.wf, ox0.wl, ox0.wu])),
            vel_norm=float(np.linalg.norm([ox0.vf, ox0.vl, ox0.vu])),
            dt=dt,
        ))

    np.savez_compressed(cache_path,
        t_imu=np.array(t_imu_l), t_icp=np.array(t_icp_l),
        R_imu=np.array(R_imu_l), R_icp=np.array(R_icp_l),
        rmse=np.array(rmse_l), features=np.array(feats_l),
        t_gt=np.array(t_gt_l), dt_list=np.array(dt_l),
        T_WC_gt=T_WC_gt, T_CI=T_CI,
    )
    print(f"    Cached → {cache_path.name}")
    return {
        "t_imu": t_imu_l, "t_icp": t_icp_l, "R_imu": R_imu_l, "R_icp": R_icp_l,
        "rmse": rmse_l, "features": feats_l, "t_gt": t_gt_l, "dt_list": dt_l,
        "T_WC_gt": T_WC_gt, "T_CI": T_CI,
    }


# ===================================================================
# Fusion evaluation
# ===================================================================

def evaluate_methods(cache: dict, methods: dict, T_IC: np.ndarray) -> dict:
    """Evaluate multiple fusion methods on cached data. Returns dict of metric dicts."""
    n = len(cache["t_imu"])
    results = {}
    for name, kw in methods.items():
        if name == "IMU Only":
            deltas = list(zip(cache["R_imu"], cache["t_imu"]))
        elif name == "ICP Only":
            deltas = list(zip(cache["R_icp"], cache["t_icp"]))
        elif name == "Analytical":
            deltas = []
            for i in range(n):
                alpha = analytical_fusion_alpha(
                    cache["rmse"][i], rmse_low=kw.get("rmse_low", 0.3),
                    rmse_high=kw.get("rmse_high", 1.5),
                    t_imu=cache["t_imu"][i], t_icp=cache["t_icp"][i],
                )
                alpha = min(alpha, kw.get("max_alpha", 0.5))
                R, t = blend_SE3(R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                                 R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                                 alpha=alpha)
                deltas.append((R, t))
        elif name == "EKF":
            ekf_cfg = kw.get("ekf_cfg", {})
            ekf = SE3EKF(**ekf_cfg)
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
            results[name] = compute_metrics(out, cache["T_WC_gt"])
            continue
        elif name.startswith("MLP-OOD"):
            mlp = kw["mlp"]
            ood = kw["ood"]
            deltas = []
            fallback_count = 0
            for i in range(n):
                if ood.is_ood(cache["features"][i]):
                    alpha = analytical_fusion_alpha(
                        cache["rmse"][i],
                        rmse_low=kw.get("rmse_low", 0.3),
                        rmse_high=kw.get("rmse_high", 1.5),
                        t_imu=cache["t_imu"][i],
                        t_icp=cache["t_icp"][i],
                    )
                    alpha = min(alpha, kw.get("max_alpha", 0.5))
                    fallback_count += 1
                else:
                    alpha = mlp.forward_numpy(cache["features"][i])
                R, t = blend_SE3(R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                                 R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                                 alpha=alpha)
                deltas.append((R, t))
            poses = chain_poses(deltas, T_IC)
            metrics = compute_metrics(poses, cache["T_WC_gt"])
            metrics["fallback_rate"] = float(fallback_count / max(n, 1))
            results[name] = metrics
            continue
        elif name.startswith("MLP"):
            mlp = kw["mlp"]
            deltas = []
            for i in range(n):
                alpha = mlp.forward_numpy(cache["features"][i])
                R, t = blend_SE3(R_imu=cache["R_imu"][i], t_imu=cache["t_imu"][i],
                                 R_icp=cache["R_icp"][i], t_icp=cache["t_icp"][i],
                                 alpha=alpha)
                deltas.append((R, t))
        else:
            raise ValueError(f"Unknown method: {name}")
        poses = chain_poses(deltas, T_IC)
        results[name] = compute_metrics(poses, cache["T_WC_gt"])
    return results


# ===================================================================
# Main
# ===================================================================

def main():
    rng = np.random.default_rng(42)
    ekf_cfg = {"vel_std": 0.1, "gyro_std": 0.005, "t_base": 0.3, "r_base": 0.05,
               "t_scale": 0.8, "r_scale": 0.15, "max_gain": 0.5}

    # ── Phase 1: Collect data (Pt-Point) ──
    print("=" * 60)
    print("PHASE 1: Collecting per-frame data (Point-to-Point ICP)")
    print("=" * 60)
    all_cache = {}
    for seq in ALL_SEQS:
        print(f"  Seq {seq}...", flush=True)
        all_cache[seq] = collect_sequence(seq, rng, use_pt2plane=False)

    # ── Phase 2: In-domain evaluation ──
    print(f"\n{'='*60}")
    print("PHASE 2: In-domain evaluation (all methods, same seq)")
    print("=" * 60)
    in_domain: dict[str, dict] = {}
    base_methods_no_mlp = {
        "IMU Only": {}, "ICP Only": {},
        "Analytical": {"rmse_low": 0.3, "rmse_high": 1.5, "max_alpha": 0.5},
        "EKF": {"ekf_cfg": ekf_cfg},
    }
    for seq in ALL_SEQS:
        cache = all_cache[seq]
        T_IC = np.linalg.inv(cache["T_CI"])
        # In-domain MLP: train on this seq, test on this seq (overfit baseline, not for main claim)
        X, y = collect_training_samples(cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"])
        mlp_id = train_fusion_mlp(X, y, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
        methods = dict(base_methods_no_mlp)
        methods["MLP (in-domain)"] = {"mlp": mlp_id}
        results = evaluate_methods(cache, methods, T_IC)
        in_domain[seq] = results
        for name, m in results.items():
            print(f"  {seq} {name:20s} ATE(Sim3)={m['ate_sim3']:.3f}m  "
                  f"ATE(SE3)={m['ate_se3']:.3f}m  RPE_t={m['rpe_t']:.2f}%  RPE_r={m['rpe_r']:.3f}°/100m")

    # ── Phase 3: Cross-sequence MLP with FIXED 4-fold LOO ──
    print(f"\n{'='*60}")
    print("PHASE 3: Cross-sequence MLP (fixed 4-fold LOO, no oracle)")
    print("=" * 60)
    loo_results: dict[str, dict] = {}
    for split_name, train_seqs, test_seqs in LOO_SPLITS:
        print(f"\n  {split_name}")
        # Train on 2 sequences
        all_X, all_y = [], []
        for seq in train_seqs:
            cache = all_cache[seq]
            X, y = collect_training_samples(cache["t_imu"], cache["t_icp"], cache["t_gt"], cache["features"])
            all_X.append(X); all_y.append(y)
        X_train = np.concatenate(all_X); y_train = np.concatenate(all_y)
        print(f"    Training samples: {len(y_train)}")
        mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
        ood = MahalanobisOOD.fit(X_train, quantile=0.95)

        # Save weights
        weight_path = WEIGHTS_DIR / f"mlp_{split_name.replace(' ','_').replace('(','').replace(')','')}.npz"
        np.savez(
            weight_path,
            w1=mlp.w1, b1=mlp.b1, w2=mlp.w2, b2=np.asarray(mlp.b2),
            ood_mean=ood.mean, ood_inv_cov=ood.inv_cov,
            ood_threshold=np.asarray(ood.threshold),
        )

        # Test on held-out sequence
        for test_seq in test_seqs:
            cache = all_cache[test_seq]
            T_IC = np.linalg.inv(cache["T_CI"])
            methods = dict(base_methods_no_mlp)
            methods["MLP (cross)"] = {"mlp": mlp}
            methods["MLP-OOD fallback"] = {
                "mlp": mlp,
                "ood": ood,
                "rmse_low": 0.3,
                "rmse_high": 1.5,
                "max_alpha": 0.5,
            }
            results = evaluate_methods(cache, methods, T_IC)
            loo_results[f"{split_name}/{test_seq}"] = results
            for name, m in results.items():
                print(f"    {test_seq} {name:20s} ATE(Sim3)={m['ate_sim3']:.3f}m  "
                      f"ATE(SE3)={m['ate_se3']:.3f}m  RPE_t={m['rpe_t']:.2f}%  RPE_r={m['rpe_r']:.3f}°/100m")

    # ── Phase 4: Preprocessing ablation ──
    print(f"\n{'='*60}")
    print("PHASE 4: Preprocessing ablation (Pt-Point, Analytical fusion)")
    print("=" * 60)
    ablation_results: dict[str, dict] = {}

    # We need fresh collection with ablated configs.  For efficiency, we run
    # the existing ablation script's approach but add our metrics.
    # For now, re-collect with different settings.
    ablated_configs = {
        "Full pipeline":    {"z_clip": 2.5, "voxel": 0.5, "outlier": 3.0, "imu_init": True},
        "- z_clip":         {"z_clip": 0.0, "voxel": 0.5, "outlier": 3.0, "imu_init": True},
        "- voxel (random)": {"z_clip": 2.5, "voxel": 0.0, "outlier": 3.0, "imu_init": True},
        "- outlier rej":    {"z_clip": 2.5, "voxel": 0.5, "outlier": 0.0, "imu_init": True},
        "- IMU init":       {"z_clip": 2.5, "voxel": 0.5, "outlier": 3.0, "imu_init": False},
        "Minimal (all off)":{"z_clip": 0.0, "voxel": 0.0, "outlier": 0.0, "imu_init": False},
    }

    for cfg_name, cfg_opts in ablated_configs.items():
        ablation_results[cfg_name] = {}
        for seq in ALL_SEQS:
            cache = collect_ablation_sequence(seq, rng, cfg_opts)
            T_IC = np.linalg.inv(cache["T_CI"])
            results = evaluate_methods(cache, base_methods_no_mlp, T_IC)
            ablation_results[cfg_name][seq] = results
            ate = results["Analytical"]["ate_sim3"]
            print(f"  {cfg_name:25s} seq={seq}  ATE(Sim3)={ate:.3f}m")

    # ── Phase 5: Pt-to-Point vs Pt-to-Plane ──
    print(f"\n{'='*60}")
    print("PHASE 5: Point-to-Point vs Point-to-Plane ICP")
    print("=" * 60)
    # Collect Pt-Plane data
    pt2plane_cache = {}
    for seq in ALL_SEQS:
        pt2plane_cache[seq] = collect_sequence(seq, rng, use_pt2plane=True)

    pt2plane_results: dict[str, dict] = {}
    for seq in ALL_SEQS:
        pt2plane_results[seq] = {}
        for label, cache in [("Pt-Point", all_cache[seq]), ("Pt-Plane", pt2plane_cache[seq])]:
            T_IC = np.linalg.inv(cache["T_CI"])
            # Use LOO MLP for cross-seq evaluation
            methods = dict(base_methods_no_mlp)
            # Find the LOO split that tests on this seq
            for split_name, train_seqs, test_seqs in LOO_SPLITS:
                if seq in test_seqs:
                    break
            # Load or train the MLP for this split
            all_X, all_y = [], []
            for tseq in train_seqs:
                c = pt2plane_cache[tseq] if label == "Pt-Plane" else all_cache[tseq]
                X, y = collect_training_samples(c["t_imu"], c["t_icp"], c["t_gt"], c["features"])
                all_X.append(X); all_y.append(y)
            X_train = np.concatenate(all_X); y_train = np.concatenate(all_y)
            mlp_loo = train_fusion_mlp(X_train, y_train, hidden=16, seed=42, epochs=2000, lr=0.01, verbose=False)
            methods["MLP (cross)"] = {"mlp": mlp_loo}
            results = evaluate_methods(cache, methods, T_IC)
            pt2plane_results[seq][label] = results
            for name, m in results.items():
                print(f"  {seq} {label:10s} {name:20s} ATE(Sim3)={m['ate_sim3']:.3f}m")

    # ── Generate LaTeX tables ──
    generate_tables(in_domain, loo_results, ablation_results, pt2plane_results)

    # ── Save JSON ──
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    all_data = make_serializable({
        "in_domain": in_domain,
        "loo": loo_results,
        "ablation": ablation_results,
        "pt2plane": pt2plane_results,
    })
    (OUT_DIR / f"unified_results_{PROTOCOL}.json").write_text(json.dumps(all_data, indent=2))
    print(f"\nSaved unified_results_{PROTOCOL}.json")
    print("\nDone.")


def collect_ablation_sequence(seq_id: str, rng: np.random.Generator, opts: dict) -> dict:
    """Collect per-frame data with specific preprocessing options (no cache)."""
    cfg = load_yaml_config(CONFIGS[seq_id])
    data_root = resolve_data_root(cfg, CONFIGS[seq_id])
    seq_cfg = cfg.get("sequence", {})
    calib_path = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, GT_PATHS[seq_id])

    z_clip = opts["z_clip"]
    voxel_size = opts["voxel"]
    outlier_std = opts["outlier"]
    use_imu_init = opts["imu_init"]
    max_pts = 4096
    icp_iters = 8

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
    max_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], gt_poses.shape[0], max_frames)

    T_WC_gt = np.zeros((n_avail, 4, 4), dtype=np.float64)
    for i in range(n_avail):
        T_WC = np.eye(4); T_WC[:3, :] = gt_poses[i]; T_WC_gt[i] = T_WC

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

        src = scan_xyz(bins[i + 1]); tgt = scan_xyz(bins[i])
        if use_imu_init:
            T_rel_imu_init = np.eye(4); T_rel_imu_init[:3,:3] = R_imu; T_rel_imu_init[:3,3] = t_imu
            T_rel_velo_init = _adjoint(T_rel_imu_init, T_IV)
            R_init, t_init = T_rel_velo_init[:3,:3], T_rel_velo_init[:3,3]
        else:
            R_init, t_init = np.eye(3), np.zeros(3)

        R_icp_v, t_icp_v, rmse = icp_point_to_point(
            src, tgt, R_init=R_init, t_init=t_init,
            max_iterations=icp_iters, outlier_std=outlier_std,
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
            gyro_norm=float(np.linalg.norm([ox0.wf, ox0.wl, ox0.wu])),
            vel_norm=float(np.linalg.norm([ox0.vf, ox0.vl, ox0.vu])),
            dt=dt,
        ))

    return {
        "t_imu": t_imu_l, "t_icp": t_icp_l, "R_imu": R_imu_l, "R_icp": R_icp_l,
        "rmse": rmse_l, "features": feats_l, "t_gt": t_gt_l, "dt_list": dt_l,
        "T_WC_gt": T_WC_gt, "T_CI": T_CI,
    }


def generate_tables(in_domain, loo_results, ablation_results, pt2plane_results):
    """Generate all LaTeX tables (4 sequences, protocol-aware)."""
    n_frames = MAX_FRAMES_MAP[PROTOCOL]["00"]
    frames_desc = f"{n_frames} frames"
    n_folds = len(ALL_SEQS)

    # ── Table 1: Main fusion comparison ──
    tex1 = r"""\begin{table}[htbp]
\centering
\caption{Main results: LiDAR-IMU fusion with different strategies.
All experiments use the first """ + frames_desc + r""" of each KITTI sequence.
OXTS provides GPS/IMU integrated navigation signals (velocity + angular rate in vehicle frame).
MLP uses fixed """ + str(n_folds) + r"""-fold leave-one-out cross-validation (no oracle selection).}
\label{tab:main_results}
\begin{tabular}{@{}l""" + "c" * len(ALL_SEQS) + r"""@{}}
\toprule
\textbf{Method} & """ + " & ".join(f"\\textbf{{Seq {s}}}" for s in ALL_SEQS) + r""" \\
\midrule
"""
    for method in ["IMU Only", "ICP Only", "Analytical", "EKF", "MLP (in-domain)"]:
        vals = [f"{in_domain[seq][method]['ate_sim3']:.2f}" for seq in ALL_SEQS]
        tex1 += f"  {method} & {' & '.join(vals)} \\\\\n"

    tex1 += "\\addlinespace\n"
    tex1 += "  MLP (cross, LOO)"
    for seq in ALL_SEQS:
        key = [k for k in loo_results if f"/{seq}" in k][0]
        v = loo_results[key]["MLP (cross)"]['ate_sim3']
        tex1 += f" & {v:.2f}"
    tex1 += " \\\\\n"
    tex1 += "  MLP-OOD fallback"
    for seq in ALL_SEQS:
        key = [k for k in loo_results if f"/{seq}" in k][0]
        v = loo_results[key]["MLP-OOD fallback"]['ate_sim3']
        tex1 += f" & {v:.2f}"
    tex1 += " \\\\\n"

    tex1 += r"""\bottomrule
\end{tabular}
\end{table}
"""
    (TABLE_DIR / "table_main_results.tex").write_text(tex1)
    print("  Saved table_main_results.tex")

    # ── Table 2: Full metrics ──
    tex2 = r"""\begin{table}[htbp]
\centering
\caption{Comprehensive metrics: ATE(Sim3), ATE(SE3 no-scale), and KITTI RPE.
All results use """ + frames_desc + r""" prefix. MLP uses fixed LOO cross-validation.}
\label{tab:full_metrics}
\begin{tabular}{@{}llrrrr@{}}
\toprule
\textbf{Seq} & \textbf{Method} & \textbf{ATE$_{\text{Sim3}}$ (m)} & \textbf{ATE$_{\text{SE3}}$ (m)} & \textbf{RPE\textsubscript{t} (\%)} & \textbf{RPE\textsubscript{r} (°/100m)} \\
\midrule
"""
    for seq in ALL_SEQS:
        for method in ["IMU Only", "ICP Only", "Analytical", "EKF"]:
            m = in_domain[seq][method]
            tex2 += f"  {seq} & {method} & {m['ate_sim3']:.2f} & {m['ate_se3']:.2f} & {m['rpe_t']:.2f} & {m['rpe_r']:.3f} \\\\\n"
        key = [k for k in loo_results if f"/{seq}" in k][0]
        m = loo_results[key]["MLP (cross)"]
        tex2 += f"  {seq} & MLP (cross) & {m['ate_sim3']:.2f} & {m['ate_se3']:.2f} & {m['rpe_t']:.2f} & {m['rpe_r']:.3f} \\\\\n"
        m = loo_results[key]["MLP-OOD fallback"]
        tex2 += f"  {seq} & MLP-OOD fallback & {m['ate_sim3']:.2f} & {m['ate_se3']:.2f} & {m['rpe_t']:.2f} & {m['rpe_r']:.3f} \\\\\n"
        tex2 += "\\addlinespace\n"
    tex2 += r"""\bottomrule
\end{tabular}
\end{table}
"""
    (TABLE_DIR / "table_full_metrics.tex").write_text(tex2)
    print("  Saved table_full_metrics.tex")

    # ── Table 3: Preprocessing ablation ──
    full_ate = {seq: ablation_results["Full pipeline"][seq]["Analytical"]["ate_sim3"] for seq in ALL_SEQS}
    ncols = "r" * (2 * len(ALL_SEQS))
    header_cols = " ".join(f"& \\multicolumn{{2}}{{c}}{{\\textbf{{Seq {s}}}}} " for s in ALL_SEQS)
    subheader = "& " + " & ".join("ATE & $\\Delta$\\%" for _ in ALL_SEQS)
    tex3 = r"""\begin{table}[htbp]
\centering
\caption{Preprocessing ablation (Point-to-Point ICP + Analytical fusion, """ + frames_desc + r""").}
\label{tab:preprocess_ablation}
\begin{tabular}{@{}l""" + ncols + r"""@{}}
\toprule
\textbf{Configuration} """ + header_cols + r"""\\
""" + subheader + r""" \\
\midrule
"""
    def latex_text(s: str) -> str:
        return s.replace("_", r"\_")

    for cfg_name in ["Full pipeline", "- z_clip", "- voxel (random)", "- outlier rej", "- IMU init", "Minimal (all off)"]:
        row = [latex_text(cfg_name)]
        for seq in ALL_SEQS:
            ate = ablation_results[cfg_name][seq]["Analytical"]["ate_sim3"]
            delta = (ate - full_ate[seq]) / full_ate[seq] * 100 if full_ate[seq] > 0 else 0
            row.append(f"{ate:.2f}")
            row.append(f"{delta:+.1f}")
        tex3 += "  " + " & ".join(row) + " \\\\\n"

    tex3 += r"""\bottomrule
\end{tabular}
\end{table}
"""
    (TABLE_DIR / "table_preprocess_ablation.tex").write_text(tex3)
    print("  Saved table_preprocess_ablation.tex")

    # ── Table 4: Pt-to-Point vs Pt-to-Plane ──
    header_cols4 = " ".join(f"& \\multicolumn{{2}}{{c}}{{\\textbf{{Seq {s}}}}}" for s in ALL_SEQS)
    subheader4 = "& " + " & ".join("Pt-Point & Pt-Plane" for _ in ALL_SEQS)
    tex4 = r"""\begin{table}[htbp]
\centering
\caption{Point-to-Point vs Point-to-Plane ICP (Analytical + MLP cross, """ + frames_desc + r""").}
\label{tab:pt2plane}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l""" + ncols + r"""@{}}
\toprule
\textbf{Method} """ + header_cols4 + r"""\\
""" + subheader4 + r""" \\
\midrule
"""
    for method_label, method_key in [("ICP Only", "ICP Only"), ("Analytical", "Analytical"),
                                       ("EKF", "EKF"), ("MLP (cross)", "MLP (cross)")]:
        vals = []
        for seq in ALL_SEQS:
            for icp_type in ["Pt-Point", "Pt-Plane"]:
                v = pt2plane_results[seq][icp_type][method_key]["ate_sim3"]
                vals.append(f"{v:.2f}")
        tex4 += f"  {method_label} & {' & '.join(vals)} \\\\\n"

    tex4 += r"""\bottomrule
\end{tabular}
}
\end{table}
"""
    (TABLE_DIR / "table_pt2plane.tex").write_text(tex4)
    print("  Saved table_pt2plane.tex")

    # ── Table 5: Cross-sequence MLP (LOO) ──
    tex5 = r"""\begin{table}[htbp]
\centering
\caption{Cross-sequence MLP evaluation with fixed """ + str(n_folds) + r"""-fold leave-one-out.
Each fold trains on """ + str(n_folds - 1) + r""" sequences and tests on the held-out sequence.
No oracle selection---each test sequence is evaluated exactly once.}
\label{tab:mlp_loo}
\begin{tabular}{@{}l""" + "c" * 5 + r"""@{}}
\toprule
\textbf{Test seq} & \textbf{Analytical} & \textbf{EKF} & \textbf{MLP (in-domain)} & \textbf{MLP (LOO cross)} & \textbf{MLP-OOD fallback} \\
\midrule
"""
    for seq in ALL_SEQS:
        ana = in_domain[seq]["Analytical"]["ate_sim3"]
        ekf = in_domain[seq]["EKF"]["ate_sim3"]
        mlp_id = in_domain[seq]["MLP (in-domain)"]["ate_sim3"]
        key = [k for k in loo_results if f"/{seq}" in k][0]
        mlp_cross = loo_results[key]["MLP (cross)"]["ate_sim3"]
        mlp_ood = loo_results[key]["MLP-OOD fallback"]["ate_sim3"]
        tex5 += f"  {seq} & {ana:.2f} & {ekf:.2f} & {mlp_id:.2f} & {mlp_cross:.2f} & {mlp_ood:.2f} \\\\\n"
    tex5 += r"""\bottomrule
\end{tabular}
\end{table}
"""
    (TABLE_DIR / "table_mlp_loo.tex").write_text(tex5)
    print("  Saved table_mlp_loo.tex")


if __name__ == "__main__":
    main()
