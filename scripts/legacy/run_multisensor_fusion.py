#!/usr/bin/env python3
"""Multi-sensor joint fusion experiment: IMU + LiDAR ICP + Stereo VO.

Runs all 7 method combinations (3 single, 3 two-way, 1 three-way) on
KITTI sequences 00/05/07, limited to 500 frames per sequence for compute
feasibility.  Generates comparison tables and figures.
"""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.estimator import SequencePaths
from msloc.imu_lidar.downsample import voxel_downsample
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import analytical_fusion_alpha, blend_SE3
from msloc.imu_lidar.oxts import OxtsPacket, load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt, save_kitti_poses_txt, translation_vectors
from msloc.metrics.alignment import umeyama_sim3, apply_sim3
from msloc.metrics.ate import ate_rmse
from msloc.vo.stereo_vo import run_stereo_vo_poses
from msloc.visualization import (
    set_paper_style, save_figure, close_figure,
    PALETTE, METHOD_COLORS,
)

set_paper_style()
FIG_DIR = REPO / "outputs" / "figures"
TABLE_DIR = REPO / "outputs" / "tables"
TRAJ_DIR = REPO / "outputs" / "trajectories"
for d in [FIG_DIR, TABLE_DIR, TRAJ_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MAX_FRAMES = 500
VO_MAX_FRAMES = 500  # may differ if VO config has its own cap


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers — coordinate frame conversions
# ═══════════════════════════════════════════════════════════════════════════════
def _SE3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _adjoint(T_rel: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
    """Express relative transform T_rel from frame B in frame A."""
    return T_ab @ T_rel @ np.linalg.inv(T_ab)


def _load_T_imu_velo(cfg: dict[str, Any] | None) -> np.ndarray:
    sec = cfg.get("imu_lidar", {}) if cfg else {}
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = float(sec.get("imu_to_velo_tx", 0.81))
    T[1, 3] = float(sec.get("imu_to_velo_ty", 0.32))
    T[2, 3] = float(sec.get("imu_to_velo_tz", 1.73))
    return T


def _extract_camera_deltas(poses_WC: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Extract camera-frame frame-to-frame deltas from VO absolute poses.

    Returns list of (R, t, quality) where R,t = camera_{i+1} → camera_i.
    quality ∈ [0,1] based on whether the delta is non-degenerate.
    """
    deltas: list[tuple[np.ndarray, np.ndarray, float]] = []
    for i in range(len(poses_WC) - 1):
        T_WC_i = np.eye(4, dtype=np.float64)
        T_WC_i[:3, :4] = poses_WC_i = poses_WC[i]
        T_WC_next = np.eye(4, dtype=np.float64)
        T_WC_next[:3, :4] = poses_WC[i + 1]

        T_rel_C = np.linalg.inv(T_WC_i) @ T_WC_next  # cam_{i+1} → cam_i in homogeneous
        R = T_rel_C[:3, :3].copy()
        t = T_rel_C[:3, 3].copy()

        t_norm = float(np.linalg.norm(t))
        # Quality: non-degenerate delta → quality near 1; identity fallback → quality 0
        quality = float(np.clip(t_norm / 0.3, 0.0, 1.0))  # 30cm translation → quality=1

        deltas.append((R, t, quality))
    return deltas


# ═══════════════════════════════════════════════════════════════════════════════
# IMU delta extraction (reuses logic from lio.py)
# ═══════════════════════════════════════════════════════════════════════════════
def _imu_delta_vel_frame(ox: OxtsPacket, dt: float) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 1e-9:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    w = np.asarray([ox.wf, ox.wl, ox.wu], dtype=np.float64)
    v = np.asarray([ox.vf, ox.vl, ox.vu], dtype=np.float64)
    R = ScipyRot.from_rotvec(w * dt).as_matrix()
    t = v * dt
    return R, t


def run_imu_lidar_deltas(
    sync_dir: Path, calib_path: Path, num_frames: int,
    cfg: dict[str, Any], rng: np.random.Generator,
) -> dict[str, Any]:
    """Run LiDAR-IMU pipeline and return per-frame deltas + final trajectory.

    Returns dict with keys: imu_deltas, icp_deltas, imu_poses, icp_poses, fusion_poses, icp_rmse_list
    """
    sec = cfg.get("imu_lidar", {})
    max_pts = int(sec.get("max_points_per_cloud", 4096))
    icp_iters = int(sec.get("icp_iterations", 8))
    z_clip = float(sec.get("z_clip_m", 2.5))
    rmse_low = float(sec.get("analytical_rmse_low", 0.3))
    rmse_high = float(sec.get("analytical_rmse_high", 1.5))
    max_alpha = float(sec.get("fusion_max_alpha", 0.5))
    voxel_size = float(sec.get("voxel_size_m", 0.0))

    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib)
    T_CV = np.linalg.inv(T_VC)
    T_IV = _load_T_imu_velo(cfg)
    T_VI = np.linalg.inv(T_IV)

    # Find velodyne bins
    vdir = Path(sync_dir) / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = Path(sync_dir) / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))

    _, ox_packets = load_oxts_sequence(sync_dir)
    t_series = load_oxts_timestamps_seconds(sync_dir)

    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], num_frames)
    if n_avail < 2:
        raise ValueError(f"Need ≥2 frames, got {n_avail}")

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if z_clip > 0:
            mask = np.abs(xyz[:, 2]) < z_clip
            xyz = xyz[mask]
        if voxel_size > 0:
            return voxel_downsample(xyz, voxel_size, rng=rng)
        return xyz  # won't happen with our config

    imu_deltas: list[tuple[np.ndarray, np.ndarray]] = []
    icp_deltas: list[tuple[np.ndarray, np.ndarray]] = []
    icp_rmse_list: list[float] = []

    T_WI_imu = [np.eye(4, dtype=np.float64)]
    T_WI_icp = [np.eye(4, dtype=np.float64)]
    T_WI_fusion = [np.eye(4, dtype=np.float64)]

    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        R_imu, t_imu = _imu_delta_vel_frame(ox0, dt)
        imu_deltas.append((R_imu, t_imu))

        # ICP with IMU initialization
        src = scan_xyz(bins[i + 1])
        tgt = scan_xyz(bins[i])
        T_rel_velo_init = _adjoint(_SE3(R_imu, t_imu), T_IV)
        R_icp, t_icp, rmse = icp_point_to_point(
            src, tgt,
            R_init=T_rel_velo_init[:3, :3],
            t_init=T_rel_velo_init[:3, 3],
            max_iterations=icp_iters,
        )
        # Convert ICP result to IMU frame
        T_rel_icp_velo = _SE3(R_icp, t_icp)
        T_rel_icp = _adjoint(T_rel_icp_velo, T_VI)
        R_icp_i = T_rel_icp[:3, :3]
        t_icp_i = T_rel_icp[:3, 3]
        icp_deltas.append((R_icp_i, t_icp_i))
        icp_rmse_list.append(float(rmse))

        # Fusion
        alpha = analytical_fusion_alpha(rmse, rmse_low=rmse_low, rmse_high=rmse_high,
                                         t_imu=t_imu, t_icp=t_icp_i)
        alpha = min(alpha, max_alpha)
        R_fus, t_fus = blend_SE3(R_imu=R_imu, t_imu=t_imu,
                                  R_icp=R_icp_i, t_icp=t_icp_i, alpha=alpha)

        # Chain poses in IMU frame
        T_WI_imu.append(T_WI_imu[-1] @ _SE3(R_imu, t_imu))
        T_WI_icp.append(T_WI_icp[-1] @ _SE3(R_icp_i, t_icp_i))
        T_WI_fusion.append(T_WI_fusion[-1] @ _SE3(R_fus, t_fus))

    # Convert to camera frame
    T_IC = T_IV @ T_CV  # Camera → IMU
    def to_camera(T_WI_list):
        out = np.zeros((len(T_WI_list), 3, 4), dtype=np.float64)
        for i, T_WI in enumerate(T_WI_list):
            T_WC = T_WI @ T_IC
            out[i, :, :] = T_WC[:3, :4]
        return out

    return {
        "imu_deltas": imu_deltas,
        "icp_deltas": icp_deltas,
        "icp_rmse_list": icp_rmse_list,
        "imu_poses": to_camera(T_WI_imu),
        "icp_poses": to_camera(T_WI_icp),
        "fusion_poses": to_camera(T_WI_fusion),
        "n_frames": n_avail,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3-way fusion: IMU + ICP + VO
# ═══════════════════════════════════════════════════════════════════════════════
def vo_fusion_alpha(
    vo_quality: float,
    t_imu: np.ndarray,
    t_vo: np.ndarray,
    max_alpha: float = 0.3,
) -> float:
    """Quality-aware alpha for VO fusion.

    vo_quality: [0,1] from delta magnitude (non-degenerate check)
    agreement: direction consistency between VO and IMU
    """
    ti_norm = float(np.linalg.norm(t_imu))
    tv_norm = float(np.linalg.norm(t_vo))
    if tv_norm < 0.01:
        return 0.0
    # Direction agreement via cosine similarity
    cos_sim = float(np.dot(t_imu, t_vo)) / max(ti_norm * tv_norm, 1e-9)
    agreement = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))  # [-1,1] → [0,1]
    return float(np.clip(vo_quality * agreement, 0.0, max_alpha))


def run_all_methods(
    imu_deltas, icp_deltas, icp_rmse_list, vo_deltas, cfg,
) -> dict[str, np.ndarray]:
    """Run all 7 fusion combinations.

    Returns {method_name: (N,3,4) camera-frame poses}
    """
    sec = cfg.get("imu_lidar", {})
    rmse_low = float(sec.get("analytical_rmse_low", 0.3))
    rmse_high = float(sec.get("analytical_rmse_high", 1.5))
    max_alpha_icp = float(sec.get("fusion_max_alpha", 0.5))
    max_alpha_vo = 0.3

    n = len(imu_deltas)

    # Build T_IC for final conversion
    calib_path = Path("unused")  # won't be used, we have T_IC from config
    # Actually, we need the extrinsics. Let me build from lever arm + default Tr_velo_cam.
    from msloc.imu_lidar.transforms import default_tr_velo_cam_kitti, _top34_to_SE3
    T_VC = _top34_to_SE3(default_tr_velo_cam_kitti())
    T_CV = np.linalg.inv(T_VC)
    T_IV = _load_T_imu_velo(cfg)
    T_VI = np.linalg.inv(T_IV)
    T_IC = T_IV @ T_CV  # Camera → IMU

    # Each method tracks T_WI (world ← IMU) and converts to camera at the end
    def chain_to_camera(deltas_Rt):
        T_WI = np.eye(4, dtype=np.float64)
        poses = [T_WI @ T_IC]
        for R, t in deltas_Rt:
            T_WI = T_WI @ _SE3(R, t)
            poses.append(T_WI @ T_IC)
        out = np.zeros((len(poses), 3, 4), dtype=np.float64)
        for i, T in enumerate(poses):
            out[i, :, :] = T[:3, :4]
        return out

    results = {}

    # 1. IMU only
    results["IMU Only"] = chain_to_camera(imu_deltas)

    # 2. ICP only
    results["ICP Only"] = chain_to_camera(icp_deltas)

    # 3. VO only
    results["VO Only"] = chain_to_camera([(r, t) for r, t, _ in vo_deltas])

    # 4. IMU + ICP (current analytical fusion)
    imu_icp_deltas = []
    for i in range(n):
        R_imu, t_imu = imu_deltas[i]
        R_icp, t_icp = icp_deltas[i]
        alpha = analytical_fusion_alpha(icp_rmse_list[i], rmse_low=rmse_low, rmse_high=rmse_high,
                                         t_imu=t_imu, t_icp=t_icp)
        alpha = min(alpha, max_alpha_icp)
        R, t = blend_SE3(R_imu=R_imu, t_imu=t_imu, R_icp=R_icp, t_icp=t_icp, alpha=alpha)
        imu_icp_deltas.append((R, t))
    results["IMU+ICP"] = chain_to_camera(imu_icp_deltas)

    # 5. IMU + VO
    imu_vo_deltas = []
    for i in range(n):
        R_imu, t_imu = imu_deltas[i]
        R_vo, t_vo, q_vo = vo_deltas[i]
        alpha = vo_fusion_alpha(q_vo, t_imu, t_vo, max_alpha=max_alpha_vo)
        R, t = blend_SE3(R_imu=R_imu, t_imu=t_imu, R_icp=R_vo, t_icp=t_vo, alpha=alpha)
        imu_vo_deltas.append((R, t))
    results["IMU+VO"] = chain_to_camera(imu_vo_deltas)

    # 6. ICP + VO (no IMU backbone — blend the two corrections)
    icp_vo_deltas = []
    for i in range(n):
        R_icp, t_icp = icp_deltas[i]
        R_vo, t_vo, q_vo = vo_deltas[i]
        # Quality-weighted blend: weight based on ICP quality + VO quality
        icp_q = analytical_fusion_alpha(icp_rmse_list[i], rmse_low=rmse_low, rmse_high=rmse_high)
        vo_q = q_vo
        total_q = icp_q + vo_q
        if total_q > 1e-9:
            w_icp = icp_q / total_q
            w_vo = vo_q / total_q
        else:
            w_icp = w_vo = 0.5
        # Blend rotations via SLERP-like interpolation
        R_delta = ScipyRot.from_matrix(R_icp.T @ R_vo)
        rotvec = R_delta.as_rotvec()
        R = R_icp @ ScipyRot.from_rotvec(w_vo * rotvec).as_matrix()
        t = w_icp * t_icp + w_vo * t_vo
        icp_vo_deltas.append((R, t))
    results["ICP+VO"] = chain_to_camera(icp_vo_deltas)

    # 7. IMU + ICP + VO (full 3-way fusion)
    full_deltas = []
    for i in range(n):
        R_imu, t_imu = imu_deltas[i]
        R_icp, t_icp = icp_deltas[i]
        R_vo, t_vo, q_vo = vo_deltas[i]

        # Stage 1: IMU + ICP
        alpha_icp = analytical_fusion_alpha(icp_rmse_list[i], rmse_low=rmse_low, rmse_high=rmse_high,
                                             t_imu=t_imu, t_icp=t_icp)
        alpha_icp = min(alpha_icp, max_alpha_icp)
        R_s1, t_s1 = blend_SE3(R_imu=R_imu, t_imu=t_imu, R_icp=R_icp, t_icp=t_icp, alpha=alpha_icp)

        # Stage 2: (IMU+ICP) + VO
        alpha_vo = vo_fusion_alpha(q_vo, t_imu, t_vo, max_alpha=max_alpha_vo)
        R_final, t_final = blend_SE3(R_imu=R_s1, t_imu=t_s1, R_icp=R_vo, t_icp=t_vo, alpha=alpha_vo)

        full_deltas.append((R_final, t_final))
    results["IMU+ICP+VO"] = chain_to_camera(full_deltas)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Main experiment for one sequence
# ═══════════════════════════════════════════════════════════════════════════════
def run_sequence(seq_id, cfg_path, gt_path):
    print(f"\n{'='*60}")
    print(f"Sequence {seq_id}")
    print(f"{'='*60}")

    cfg = load_yaml_config(Path(cfg_path))
    data_root = resolve_data_root(cfg, Path(cfg_path))
    seq_cfg = cfg.get("sequence", {})
    calib = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, gt_path)

    gt_poses = load_kitti_poses_txt(gt_file)
    num_frames = min(gt_poses.shape[0], MAX_FRAMES)
    print(f"  Using {num_frames} frames", flush=True)

    # Step 1: Run LiDAR-IMU pipeline
    print("  Running LiDAR-IMU pipeline...", flush=True)
    rng = np.random.default_rng(int(cfg.get("imu_lidar", {}).get("seed", 0)))
    lio_result = run_imu_lidar_deltas(
        sync_dir=Path(sync_dir), calib_path=Path(calib),
        num_frames=num_frames, cfg=cfg, rng=rng,
    )
    n_lio = lio_result["n_frames"]
    print(f"    {n_lio} frames processed", flush=True)

    # Step 2: Run Stereo VO (needs image paths from VO config)
    print("  Running Stereo VO...", flush=True)
    # Load VO config for image globs (IMU-LiDAR config lacks these)
    vo_cfg_path = cfg_path.replace("_imu_lidar", "")
    vo_cfg_data = load_yaml_config(Path(vo_cfg_path))
    vo_root = resolve_data_root(vo_cfg_data, Path(vo_cfg_path))
    vo_seq = vo_cfg_data.get("sequence", {})
    paths = SequencePaths(
        data_root=vo_root,
        sequence_dir=resolve_path(vo_root, str(vo_seq.get("dir", vo_seq.get("id", ".")))),
        calib=resolve_path(vo_root, str(vo_seq["calib"])),
        times=resolve_path(vo_root, str(vo_seq["times"])),
        ground_truth=resolve_path(vo_root, str(vo_cfg_data.get("ground_truth", gt_path))),
        image_left_glob=vo_seq.get("image_left_glob"),
        image_right_glob=vo_seq.get("image_right_glob"),
    )
    vo_cfg = dict(vo_cfg_data)
    vo_cfg.setdefault("vo", {})["max_frames"] = min(VO_MAX_FRAMES, num_frames)
    vo_poses = run_stereo_vo_poses(paths, vo_cfg, use_yolo_mask=False)
    print(f"    {vo_poses.shape[0]} VO poses", flush=True)

    # Extract VO deltas
    vo_deltas = _extract_camera_deltas(vo_poses)
    # Align VO delta count with LiDAR
    n_common = min(len(lio_result["imu_deltas"]), len(vo_deltas))
    imu_deltas = lio_result["imu_deltas"][:n_common]
    icp_deltas = lio_result["icp_deltas"][:n_common]
    icp_rmse_list = lio_result["icp_rmse_list"][:n_common]
    vo_deltas = vo_deltas[:n_common]

    # Build T_IC for VO delta frame conversion
    from msloc.imu_lidar.transforms import default_tr_velo_cam_kitti, _top34_to_SE3
    T_VC = _top34_to_SE3(default_tr_velo_cam_kitti())
    T_CV = np.linalg.inv(T_VC)
    T_IV = _load_T_imu_velo(cfg)
    T_IC = T_IV @ T_CV  # IMU → Camera

    # Convert VO deltas from camera frame to IMU frame
    vo_deltas_imu: list[tuple[np.ndarray, np.ndarray, float]] = []
    for R_c, t_c, quality in vo_deltas:
        T_rel_C = _SE3(R_c, t_c)
        T_rel_I = _adjoint(T_rel_C, T_IC)
        vo_deltas_imu.append((T_rel_I[:3, :3], T_rel_I[:3, 3], quality))

    # Step 3: Run all 7 fusion combinations
    print("  Fusing all combinations...", flush=True)
    all_methods = run_all_methods(
        imu_deltas, icp_deltas, icp_rmse_list, vo_deltas_imu, cfg,
    )

    # Step 4: Evaluate
    gt_xyz = translation_vectors(gt_poses[:n_common + 1])

    results = {}
    for method, poses in all_methods.items():
        pred_xyz = translation_vectors(poses[:n_common + 1])
        n_eval = min(pred_xyz.shape[0], gt_xyz.shape[0])
        s, R, t = umeyama_sim3(pred_xyz[:n_eval], gt_xyz[:n_eval], with_scale=True)
        aligned = apply_sim3(pred_xyz[:n_eval], s, R, t)
        rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz[:n_eval], axis=1)**2)))
        results[method] = {"ate": rmse, "poses": poses, "aligned": aligned}
        print(f"    {method:20s}: ATE={rmse:.4f}m", flush=True)

    return results, gt_xyz[:n_common + 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Figure generation
# ═══════════════════════════════════════════════════════════════════════════════
def generate_figures(all_seq_results):
    import matplotlib.pyplot as plt

    seqs = ["07", "05", "00"]
    all_methods = [
        "IMU Only", "ICP Only", "VO Only",
        "IMU+ICP", "IMU+VO", "ICP+VO",
        "IMU+ICP+VO",
    ]

    # 1. Grouped bar chart — all methods per sequence
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = ["#1f77b4", "#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    for ax, seq in zip(axes, seqs):
        if seq not in all_seq_results:
            continue
        res = all_seq_results[seq]
        vals = [res[m]["ate"] for m in all_methods if m in res]
        labels = [m for m in all_methods if m in res]
        bars = ax.bar(range(len(labels)), vals, color=colors[:len(labels)], edgecolor="#333", linewidth=0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        ax.set_title(f"Seq {seq}", fontweight="bold")
        ax.set_ylabel("ATE RMSE (m)")
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.03,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=6, fontweight="bold")
    fig.suptitle("Multi-Sensor Fusion Ablation — All Combinations", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_multisensor_ate.pdf")
    save_figure(fig, FIG_DIR / "fig_multisensor_ate.png")
    close_figure(fig)
    print("  Saved fig_multisensor_ate", flush=True)

    # 2. Trajectory overlay — best methods + GT
    for seq in seqs:
        if seq not in all_seq_results:
            continue
        res = all_seq_results[seq]
        gt = all_seq_results[seq + "_gt"] if seq + "_gt" in all_seq_results else None
        if gt is None:
            continue

        # Get the 4 key methods for trajectory
        key_methods = ["IMU Only", "IMU+ICP", "IMU+ICP+VO", "VO Only"]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(gt[:, 0], gt[:, 1], color=PALETTE["gt"], linewidth=1.6, label="GT", zorder=10)

        colors_m = {"IMU Only": "#1f77b4", "IMU+ICP": "#2ca02c", "IMU+ICP+VO": "#e377c2", "VO Only": "#ff7f0e"}
        for method in key_methods:
            if method not in res:
                continue
            aligned = res[method].get("aligned")
            if aligned is None:
                continue
            ate = res[method]["ate"]
            ax.plot(aligned[:, 0], aligned[:, 1], color=colors_m.get(method, "#7f7f7f"),
                    linewidth=0.9, alpha=0.85, label=f"{method} (ATE={ate:.2f}m)")

        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"Seq {seq} — Multi-Sensor Trajectory Comparison")
        ax.legend(loc="upper right", framealpha=0.85, edgecolor="#cccccc", fontsize=7)
        fig.tight_layout()
        save_figure(fig, FIG_DIR / f"fig_multisensor_traj_{seq}.pdf")
        save_figure(fig, FIG_DIR / f"fig_multisensor_traj_{seq}.png")
        close_figure(fig)
        print(f"  Saved fig_multisensor_traj_{seq}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LaTeX table
# ═══════════════════════════════════════════════════════════════════════════════
def generate_table(all_seq_results):
    all_methods = [
        "IMU Only", "ICP Only", "VO Only",
        "IMU+ICP", "IMU+VO", "ICP+VO",
        "IMU+ICP+VO",
    ]
    seqs = ["00", "05", "07"]

    tex = r"""\begin{table*}[htbp]
\centering
\caption{Multi-sensor joint fusion ablation on KITTI sequences (500 frames each).
All methods operate in the IMU/vehicle frame with analytical fusion.
``IMU+ICP'' is the existing 2-way fusion; ``IMU+ICP+VO'' adds stereo VO
as a third correction source with quality-weighted blending (max VO weight 0.3).}
\label{tab:multisensor}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Method} & \textbf{Seq 00} & \textbf{Seq 05} & \textbf{Seq 07} \\
\midrule
"""
    for i, method in enumerate(all_methods):
        if i in (3, 6):  # add spacing before fusion groups
            tex += "\\addlinespace\n"
        cells = []
        for s in seqs:
            v = all_seq_results.get(s, {}).get(method, {}).get("ate")
            cells.append(f"{v:.2f}" if v is not None else "---")
        is_full = method == "IMU+ICP+VO"
        mname = rf"\textbf{{{method}}}" if is_full else method
        tex += f"  {mname} & " + " & ".join(cells) + r" \\" + "\n"

    tex += r"""\bottomrule
\end{tabular}
\end{table*}
"""
    with open(TABLE_DIR / "table_multisensor.tex", "w") as f:
        f.write(tex)
    print(f"  Saved {TABLE_DIR}/table_multisensor.tex", flush=True)
    return tex


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    configs = {
        "00": ("configs/kitti_00_imu_lidar.yaml", "ground truth/00.txt"),
        "05": ("configs/kitti_05_imu_lidar.yaml", "ground truth/05.txt"),
        "07": ("configs/kitti_07_imu_lidar.yaml", "ground truth/07.txt"),
    }

    all_results = {}
    for seq_id, (cfg_path, gt_path) in configs.items():
        results, gt_xyz = run_sequence(seq_id, cfg_path, gt_path)
        all_results[seq_id] = results
        all_results[seq_id + "_gt"] = gt_xyz

        # Save intermediate results
        summary = {m: {"ate": v["ate"]} for m, v in results.items()}
        with open(REPO / "outputs" / f"multisensor_{seq_id}.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("Generating figures and tables...")
    print(f"{'='*60}")

    generate_figures(all_results)
    tex = generate_table(all_results)

    # Print summary
    print(f"\n{'='*60}")
    print("MULTI-SENSOR FUSION RESULTS (500 frames)")
    print(f"{'='*60}")
    for seq in ["00", "05", "07"]:
        if seq not in all_results:
            continue
        print(f"\nSeq {seq}:")
        ate_imu = all_results[seq]["IMU Only"]["ate"]
        for method in ["IMU+ICP", "IMU+ICP+VO"]:
            if method in all_results[seq]:
                ate = all_results[seq][method]["ate"]
                chg = (ate - ate_imu) / ate_imu * 100
                print(f"  {method:15s}: {ate:.4f}m ({chg:+.1f}% vs IMU-only)")

    print(f"\nDone. Outputs in {FIG_DIR}/ and {TABLE_DIR}/", flush=True)


if __name__ == "__main__":
    main()
