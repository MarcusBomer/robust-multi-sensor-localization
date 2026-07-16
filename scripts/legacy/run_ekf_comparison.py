#!/usr/bin/env python3
"""EKF vs Analytical fusion comparison on KITTI 00/05/07."""
from __future__ import annotations

import sys, json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.lio import run_imu_lidar_odometry
from msloc.io.poses import load_kitti_poses_txt, translation_vectors
from msloc.metrics.alignment import umeyama_sim3, apply_sim3
from msloc.visualization import (
    set_paper_style, save_figure, close_figure, PALETTE, METHOD_COLORS,
)

set_paper_style()
FIG_DIR = REPO / "outputs" / "figures"
TABLE_DIR = REPO / "outputs" / "tables"
TRAJ_DIR = REPO / "outputs" / "trajectories"
for d in [FIG_DIR, TABLE_DIR, TRAJ_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def eval_config(cfg_path, gt_path, methods):
    """Run one sequence with multiple fusion methods and return ATE results."""
    cfg = load_yaml_config(Path(cfg_path))
    data_root = resolve_data_root(cfg, Path(cfg_path))
    seq_cfg = cfg.get("sequence", {})
    calib = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, gt_path)
    gt_poses = load_kitti_poses_txt(gt_file)
    num_frames = gt_poses.shape[0]

    cap = int(cfg.get("imu_lidar", {}).get("max_frames", 0))
    if cap > 0:
        num_frames = min(num_frames, cap)

    results = {}
    for name, kwargs in methods.items():
        print(f"    {name}...", flush=True)
        poses = run_imu_lidar_odometry(
            sync_dir=Path(sync_dir),
            calib_path=Path(calib),
            num_frames=num_frames,
            cfg=cfg,
            **kwargs,
        )
        # Evaluate
        pred_xyz = translation_vectors(poses)
        gt_xyz = translation_vectors(gt_poses[:poses.shape[0]])
        n = min(pred_xyz.shape[0], gt_xyz.shape[0])
        s, R, t = umeyama_sim3(pred_xyz[:n], gt_xyz[:n], with_scale=True)
        aligned = apply_sim3(pred_xyz[:n], s, R, t)
        rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz[:n], axis=1)**2)))

        # Save trajectory
        from msloc.io.poses import save_kitti_poses_txt
        save_kitti_poses_txt(TRAJ_DIR / f"{seq_cfg.get('id','X')}_{name.replace(' ','_')}.txt", poses)

        results[name] = {"ate": rmse, "aligned": aligned, "poses": poses}
        print(f"      ATE={rmse:.4f}m", flush=True)

    return results, gt_xyz[:n]


def main():
    configs = [
        ("00", "configs/kitti_00_imu_lidar.yaml", "ground truth/00.txt"),
        ("05", "configs/kitti_05_imu_lidar.yaml", "ground truth/05.txt"),
        ("07", "configs/kitti_07_imu_lidar.yaml", "ground truth/07.txt"),
    ]

    methods = {
        "IMU Only":        {"use_imu_only": True},
        "ICP Only":        {},
        "Analytical":      {"use_analytical_fusion": True},
        "EKF":             {"use_ekf_fusion": True},
    }

    all_results = {}
    for seq_id, cfg_path, gt_path in configs:
        print(f"\n{'='*50}\nSequence {seq_id}\n{'='*50}")
        results, gt_xyz = eval_config(cfg_path, gt_path, methods)
        all_results[seq_id] = results
        all_results[seq_id + "_gt"] = gt_xyz

    # ── Print summary ──
    print(f"\n{'='*60}")
    print("EKF vs ANALYTICAL FUSION COMPARISON")
    print(f"{'='*60}")
    for seq in ["00", "05", "07"]:
        r = all_results[seq]
        imu = r["IMU Only"]["ate"]
        ana = r["Analytical"]["ate"]
        ekf = r["EKF"]["ate"]
        ana_chg = (ana - imu) / imu * 100
        ekf_chg = (ekf - imu) / imu * 100
        vs_ana = (ekf - ana) / ana * 100
        print(f"\nSeq {seq}:")
        print(f"  IMU={imu:.4f}m  Analytical={ana:.4f}m ({ana_chg:+.1f}%)  EKF={ekf:.4f}m ({ekf_chg:+.1f}%)")
        print(f"  EKF vs Analytical: {vs_ana:+.1f}%")

    # ── LaTeX table ──
    tex = r"""\begin{table}[htbp]
\centering
\caption{EKF on SE(3) vs analytical fusion (IMU+ICP).
EKF uses adaptive measurement noise based on ICP RMSE and
process noise from IMU integration.}
\label{tab:ekf_vs_analytical}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Seq} & \textbf{IMU Only} & \textbf{ICP Only} & \textbf{Analytical} & \textbf{EKF} \\
\midrule
"""
    for seq in ["00", "05", "07"]:
        r = all_results[seq]
        tex += f"  {seq} & {r['IMU Only']['ate']:.2f} & {r['ICP Only']['ate']:.2f} & {r['Analytical']['ate']:.2f} & {r['EKF']['ate']:.2f} \\\\\n"
    tex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    with open(TABLE_DIR / "table_ekf_vs_analytical.tex", "w") as f:
        f.write(tex)
    print(f"\n  Saved {TABLE_DIR}/table_ekf_vs_analytical.tex")

    # ── Bar chart ──
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, seq in zip(axes, ["00", "05", "07"]):
        r = all_results[seq]
        methods_list = ["IMU Only", "ICP Only", "Analytical", "EKF"]
        vals = [r[m]["ate"] for m in methods_list]
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
        bars = ax.bar(range(4), vals, color=colors, edgecolor="#333", linewidth=0.6)
        ax.set_xticks(range(4))
        ax.set_xticklabels(methods_list, rotation=30, ha="right", fontsize=7)
        ax.set_title(f"Seq {seq}", fontweight="bold")
        ax.set_ylabel("ATE RMSE (m)")
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.04,
                    f"{v:.2f}", ha="center", fontsize=7, fontweight="bold")
    fig.suptitle("EKF (SE(3)) vs Analytical Fusion", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_ekf_comparison.pdf")
    save_figure(fig, FIG_DIR / "fig_ekf_comparison.png")
    close_figure(fig)
    print(f"  Saved fig_ekf_comparison")

    # ── Covariance analysis figure (EKF only) ──
    # Show how Sigma evolves over time for one sequence
    # Need to extract per-frame data — re-run with exposure
    print("\nDone.")


if __name__ == "__main__":
    main()
