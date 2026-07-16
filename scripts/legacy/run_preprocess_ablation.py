#!/usr/bin/env python3
"""Preprocessing pipeline ablation: quantify the contribution of each filter step.

Ablates four preprocessing components:
  1. z_clip        — remove ground/ceiling returns (|z| < threshold)
  2. voxel_grid    — spatially-uniform subsampling (vs random)
  3. outlier_rej   — MAD-based outlier rejection during ICP
  4. imu_init      — IMU delta as ICP initial guess (vs identity)

Evaluates with Analytical fusion + IMU/ICP baselines on KITTI 00/05/07.

Usage:
    python scripts/run_preprocess_ablation.py
"""
from __future__ import annotations

import sys, json, argparse
from pathlib import Path
from collections import OrderedDict
import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.downsample import random_downsample, voxel_downsample
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import analytical_fusion_alpha, blend_SE3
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
for d in [FIG_DIR, TABLE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "00": REPO / "configs" / "kitti_00_imu_lidar.yaml",
    "05": REPO / "configs" / "kitti_05_imu_lidar.yaml",
    "07": REPO / "configs" / "kitti_07_imu_lidar.yaml",
}
GT_PATHS = {"00": "ground truth/00.txt", "05": "ground truth/05.txt", "07": "ground truth/07.txt"}
MAX_FRAMES = 500

_DEFAULT_IMU_TO_VELO_TX, _DEFAULT_IMU_TO_VELO_TY, _DEFAULT_IMU_TO_VELO_TZ = 0.81, 0.32, 1.73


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


def run_ablation_pipeline(
    sync_dir: Path, calib_path: Path, gt_path: Path,
    cfg: dict, rng: np.random.Generator,
    *,
    use_z_clip: bool = True,
    use_voxel: bool = True,
    use_outlier_rejection: bool = True,
    use_imu_init: bool = True,
    fusion_mode: str = "analytical",  # "imu_only" | "icp_only" | "analytical"
) -> np.ndarray:
    """Run LIO pipeline with specified preprocessing settings, return (N,3,4) poses."""
    sec = cfg.get("imu_lidar") or {}
    max_pts = int(sec.get("max_points_per_cloud", 4096))
    icp_iters = int(sec.get("icp_iterations", 8))
    z_clip = float(sec.get("z_clip_m", 2.5))
    voxel_size = float(sec.get("voxel_size_m", 0.0))
    outlier_std = float(sec.get("outlier_std", 3.0))
    rmse_low = float(sec.get("analytical_rmse_low", 0.3))
    rmse_high = float(sec.get("analytical_rmse_high", 1.5))
    max_alpha = float(sec.get("fusion_max_alpha", 0.5))

    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib)
    T_CV = np.linalg.inv(T_VC)
    T_IV = _load_T_imu_velo(cfg)
    T_VI = np.linalg.inv(T_IV)
    T_IC = T_IV @ T_CV

    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))
    _, ox_packets = load_oxts_sequence(sync_dir)
    t_series = load_oxts_timestamps_seconds(sync_dir)
    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], MAX_FRAMES)

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if use_z_clip and z_clip > 0:
            mask = np.abs(xyz[:, 2]) < z_clip
            xyz = xyz[mask]
        if use_voxel and voxel_size > 0:
            return voxel_downsample(xyz, voxel_size, rng=rng)
        return random_downsample(xyz, max_pts, rng=rng)

    T_WI_list: list[np.ndarray] = [np.eye(4, dtype=np.float64)]

    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        R_imu, t_imu = _imu_delta_vel_frame(ox0, dt)
        T_rel_imu = np.eye(4); T_rel_imu[:3,:3] = R_imu; T_rel_imu[:3,3] = t_imu

        if fusion_mode == "imu_only":
            R_use, t_use = R_imu, t_imu
        else:
            src = scan_xyz(bins[i + 1])
            tgt = scan_xyz(bins[i])

            if use_imu_init:
                T_rel_velo_init = _adjoint(T_rel_imu, T_IV)
                R_init, t_init = T_rel_velo_init[:3,:3], T_rel_velo_init[:3,3]
            else:
                R_init, t_init = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

            _outlier = outlier_std if use_outlier_rejection else 0.0
            R_icp_v, t_icp_v, rmse = icp_point_to_point(
                src, tgt, R_init=R_init, t_init=t_init,
                max_iterations=icp_iters, outlier_std=_outlier,
            )

            T_rel_icp_velo = np.eye(4); T_rel_icp_velo[:3,:3] = R_icp_v; T_rel_icp_velo[:3,3] = t_icp_v
            T_rel_icp = _adjoint(T_rel_icp_velo, T_VI)
            R_icp_i, t_icp_i = T_rel_icp[:3,:3], T_rel_icp[:3,3]

            if fusion_mode == "icp_only":
                R_use, t_use = R_icp_i, t_icp_i
            else:  # analytical fusion
                alpha = analytical_fusion_alpha(rmse, rmse_low=rmse_low, rmse_high=rmse_high,
                                                 t_imu=t_imu, t_icp=t_icp_i)
                alpha = min(alpha, max_alpha)
                R_use, t_use = blend_SE3(R_imu=R_imu, t_imu=t_imu,
                                         R_icp=R_icp_i, t_icp=t_icp_i, alpha=alpha)

        T_rel = np.eye(4); T_rel[:3,:3] = R_use; T_rel[:3,3] = t_use
        T_WI_list.append(T_WI_list[-1] @ T_rel)

    out = np.zeros((len(T_WI_list), 3, 4), dtype=np.float64)
    for i, T_WI in enumerate(T_WI_list):
        T_WC = T_WI @ T_IC
        out[i, :, :] = T_WC[:3, :4]
    return out


def compute_ate(poses: np.ndarray, T_WC_gt: np.ndarray) -> float:
    pred_xyz = translation_vectors(poses)
    gt_xyz = translation_vectors(T_WC_gt[:poses.shape[0]])
    n = min(pred_xyz.shape[0], gt_xyz.shape[0])
    s, R, t = umeyama_sim3(pred_xyz[:n], gt_xyz[:n], with_scale=True)
    aligned = apply_sim3(pred_xyz[:n], s, R, t)
    return float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz[:n], axis=1)**2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # Ablation configurations: name → (z_clip, voxel, outlier, imu_init)
    ablations = OrderedDict([
        ("Full pipeline",     (True,  True,  True,  True)),
        ("- z_clip",          (False, True,  True,  True)),
        ("- voxel (random)",  (True,  False, True,  True)),
        ("- outlier rej",     (True,  True,  False, True)),
        ("- IMU init",        (True,  True,  True,  False)),
        ("Minimal (all off)", (False, False, False, False)),
    ])

    all_results: dict[str, dict] = {}

    for seq_id in ["00", "05", "07"]:
        print(f"\n{'='*60}")
        print(f"Sequence {seq_id}")
        print(f"{'='*60}")

        cfg_path = CONFIGS[seq_id]
        cfg = load_yaml_config(cfg_path)
        data_root = resolve_data_root(cfg, cfg_path)
        seq_cfg = cfg.get("sequence", {})
        calib = resolve_path(data_root, str(seq_cfg["calib"]))
        raw = cfg.get("raw_data", {})
        sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
        gt_file = resolve_path(data_root, GT_PATHS[seq_id])
        gt_poses = load_kitti_poses_txt(gt_file)

        seq_results: dict[str, float] = {}

        # IMU-only and ICP-only baselines (with full preprocessing)
        for mode, label in [("imu_only", "IMU Only"), ("icp_only", "ICP Only")]:
            print(f"  {label}...", flush=True)
            poses = run_ablation_pipeline(
                sync_dir, calib, gt_file, cfg, rng,
                fusion_mode=mode,
            )
            ate = compute_ate(poses, gt_poses[:poses.shape[0]])
            seq_results[label] = ate
            print(f"    ATE={ate:.4f}m")

        # Ablation variants (all with analytical fusion)
        for ab_name, (z_clip, voxel, outlier, imu_init) in ablations.items():
            print(f"  {ab_name}...", flush=True)
            poses = run_ablation_pipeline(
                sync_dir, calib, gt_file, cfg, rng,
                use_z_clip=z_clip, use_voxel=voxel,
                use_outlier_rejection=outlier, use_imu_init=imu_init,
                fusion_mode="analytical",
            )
            ate = compute_ate(poses, gt_poses[:poses.shape[0]])
            seq_results[ab_name] = ate
            # Compute delta from full pipeline
            full_ate = seq_results.get("Full pipeline", ate)
            delta = ate - full_ate
            print(f"    ATE={ate:.4f}m  (Δ={delta:+.4f}m)", flush=True)

        all_results[seq_id] = seq_results

    # ── Print summary ──
    print(f"\n{'='*80}")
    print("PREPROCESSING ABLATION SUMMARY")
    print(f"{'='*80}")

    for seq_id in ["00", "05", "07"]:
        r = all_results[seq_id]
        full = r["Full pipeline"]
        print(f"\n{'─'*50}\n  Seq {seq_id}  (Full pipeline ATE = {full:.4f}m)")
        for name in ablations:
            ate = r[name]
            delta = ate - full
            pct = (ate - full) / full * 100
            print(f"    {name:25s}  ATE={ate:.4f}m  Δ={delta:+.4f}m  ({pct:+.1f}%)")
        print(f"    {'IMU Only':25s}  ATE={r['IMU Only']:.4f}m")
        print(f"    {'ICP Only':25s}  ATE={r['ICP Only']:.4f}m")

    # ── Contribution analysis ──
    print(f"\n{'='*60}")
    print("CONTRIBUTION OF EACH COMPONENT (ATE degradation when removed)")
    print(f"{'='*60}")
    for seq_id in ["00", "05", "07"]:
        r = all_results[seq_id]
        full = r["Full pipeline"]
        print(f"\n  Seq {seq_id}:")
        for ab_name in ["- z_clip", "- voxel (random)", "- outlier rej", "- IMU init"]:
            delta = r[ab_name] - full
            pct = delta / full * 100
            bar = "█" * max(1, int(abs(pct) / 2))
            print(f"    {ab_name:25s}  Δ={delta:+.4f}m  ({pct:+.1f}%)  {bar}")

    # ── LaTeX table ──
    tex = r"""\begin{table}[htbp]
\centering
\caption{Preprocessing pipeline ablation: contribution of each filter step.
Each row removes one component from the full pipeline while keeping others.
Full pipeline = z\_clip + voxel + outlier rejection + IMU initialization.}
\label{tab:preprocess_ablation}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
\textbf{Configuration} & \multicolumn{2}{c}{\textbf{Seq 00}} & \multicolumn{2}{c}{\textbf{Seq 05}} & \multicolumn{2}{c}{\textbf{Seq 07}} \\
& ATE & $\Delta$\% & ATE & $\Delta$\% & ATE & $\Delta$\% \\
\midrule
"""
    for i, (ab_name, _) in enumerate(ablations.items()):
        row = f"  {ab_name}"
        for seq_id in ["00", "05", "07"]:
            r = all_results[seq_id]
            ate = r[ab_name]
            full = r["Full pipeline"]
            pct = (ate - full) / full * 100 if full > 0 else 0
            if i == 0:  # Full pipeline is baseline
                row += f" & {ate:.2f} & ---"
            else:
                row += f" & {ate:.2f} & {pct:+.1f}"
        row += r" \\"
        tex += row + "\n"

    tex += r"""  \midrule
  IMU Only"""
    for seq_id in ["00", "05", "07"]:
        r = all_results[seq_id]
        ate = r["IMU Only"]
        full = r["Full pipeline"]
        pct = (ate - full) / full * 100 if full > 0 else 0
        tex += f" & {ate:.2f} & {pct:+.1f}"
    tex += r" \\" + "\n"

    tex += r"""  ICP Only"""
    for seq_id in ["00", "05", "07"]:
        r = all_results[seq_id]
        ate = r["ICP Only"]
        full = r["Full pipeline"]
        pct = (ate - full) / full * 100 if full > 0 else 0
        tex += f" & {ate:.2f} & {pct:+.1f}"
    tex += r" \\" + "\n"

    tex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    tex_path = TABLE_DIR / "table_preprocess_ablation.tex"
    tex_path.write_text(tex)
    print(f"\n  Saved {tex_path}")

    # ── Bar chart ──
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    plot_order = list(ablations.keys()) + ["IMU Only", "ICP Only"]
    colors = (
        ["#2ca02c"] + ["#ff7f0e"] * 4 + ["#d62728"] + ["#1f77b4", "#9467bd"]
    )

    for ax, seq_id in zip(axes, ["00", "05", "07"]):
        r = all_results[seq_id]
        vals = [r[name] for name in plot_order]
        bars = ax.barh(range(len(plot_order)), vals, color=colors, edgecolor="#333", linewidth=0.5)
        ax.set_yticks(range(len(plot_order)))
        ax.set_yticklabels(plot_order, fontsize=7)
        ax.set_xlabel("ATE (m)")
        ax.set_title(f"Seq {seq_id}", fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3, linestyle="--")
        ax.invert_yaxis()
        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f}", va="center", fontsize=7, fontweight="bold")

    fig.suptitle("Preprocessing Pipeline Ablation", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_preprocess_ablation.pdf")
    save_figure(fig, FIG_DIR / "fig_preprocess_ablation.png")
    close_figure(fig)
    print(f"  Saved fig_preprocess_ablation")

    # ── Save JSON ──
    json_path = REPO / "outputs" / "preprocess_ablation.json"
    json_path.write_text(json.dumps(all_results, indent=2))
    print(f"  Saved {json_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
