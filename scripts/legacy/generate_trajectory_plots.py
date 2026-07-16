#!/usr/bin/env python3
"""Generate trajectory plots, error-vs-time plots, and seq07 failure analysis.

Runs the LiDAR-IMU pipeline for all 3 methods × 3 sequences,
saves trajectories, then generates publication-quality figures.
"""
import sys, json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.lio import run_imu_lidar_odometry
from msloc.imu_lidar.oxts import load_oxts_sequence
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt, save_kitti_poses_txt, translation_vectors
from msloc.metrics.alignment import umeyama_sim3, apply_sim3
from msloc.visualization import (
    set_paper_style, save_figure, close_figure,
    PALETTE, METHOD_COLORS,
)

set_paper_style()
TRAJ_DIR = REPO / "outputs" / "trajectories"
FIG_DIR = REPO / "outputs" / "figures"
TRAJ_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCES = {
    "00": {"config": "configs/kitti_00_imu_lidar.yaml", "gt": "ground truth/00.txt"},
    "05": {"config": "configs/kitti_05_imu_lidar.yaml", "gt": "ground truth/05.txt"},
    "07": {"config": "configs/kitti_07_imu_lidar.yaml", "gt": "ground truth/07.txt"},
}


def run_one(cfg_path, seq_id, mode):
    """Run pipeline and return (N,3,4) poses. mode in {'imu_only','icp','fusion'}."""
    cfg = load_yaml_config(Path(cfg_path))
    data_root = resolve_data_root(cfg, Path(cfg_path))
    seq_cfg = cfg.get("sequence", {})
    calib = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))

    gt_path = resolve_path(data_root, SEQUENCES[seq_id]["gt"])
    gt_poses = load_kitti_poses_txt(gt_path)
    num_frames = gt_poses.shape[0]

    sec = cfg.get("imu_lidar", {})
    cap = int(sec.get("max_frames", 0))
    if cap > 0:
        num_frames = min(num_frames, cap)

    rng = np.random.default_rng(int(sec.get("seed", 0)))

    poses = run_imu_lidar_odometry(
        sync_dir=Path(sync_dir),
        calib_path=Path(calib),
        num_frames=num_frames,
        cfg=cfg,
        rng=rng,
        use_imu_only=(mode == "imu_only"),
        use_analytical_fusion=(mode == "fusion"),
        use_mlp_fusion=False,
        forward_torch=False,
    )
    return poses


def run_all():
    """Run all 9 pipeline configurations and save trajectories."""
    modes = ["imu_only", "icp", "fusion"]
    results = {}
    for seq_id, info in SEQUENCES.items():
        for mode in modes:
            key = f"{seq_id}_{mode}"
            traj_file = TRAJ_DIR / f"{key}.txt"
            if traj_file.exists():
                print(f"  Loading cached {key}...", flush=True)
                poses = load_kitti_poses_txt(traj_file)
            else:
                print(f"  Running {key}...", flush=True)
                poses = run_one(info["config"], seq_id, mode)
                save_kitti_poses_txt(traj_file, poses)
            results[key] = poses
            print(f"    {key}: {poses.shape[0]} frames", flush=True)
    return results


def plot_traj_2d_overlay(gt_xyz, preds, seq_id, title, fname):
    """2D XY overlay: GT + up to 4 predictions."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], color=PALETTE["gt"],
            linewidth=1.6, label="Ground Truth", zorder=10)

    colors = {"imu_only": "#1f77b4", "icp": "#d62728", "fusion": "#2ca02c"}
    labels = {"imu_only": "IMU Only", "icp": "ICP (no fusion)", "fusion": "IMU-LiDAR Fusion"}

    for mode, (pred_xyz, ate) in preds.items():
        c = colors.get(mode, "#7f7f7f")
        lbl = labels.get(mode, mode)
        ax.plot(pred_xyz[:, 0], pred_xyz[:, 1], color=c, linewidth=1.0,
                alpha=0.85, label=f"{lbl} (ATE={ate:.2f}m)")

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.85, edgecolor="#cccccc", fontsize=7)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / f"{fname}.pdf")
    save_figure(fig, FIG_DIR / f"{fname}.png")
    close_figure(fig)
    print(f"  Saved {fname}", flush=True)


def plot_error_vs_distance(gt_xyz, preds, seq_id, title, fname):
    """Per-frame position error vs cumulative distance."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.5))

    d_gt = np.cumsum(np.linalg.norm(np.diff(gt_xyz, axis=0, prepend=gt_xyz[:1]), axis=1))
    colors = {"imu_only": "#1f77b4", "icp": "#d62728", "fusion": "#2ca02c"}
    labels = {"imu_only": "IMU Only", "icp": "ICP (no fusion)", "fusion": "IMU-LiDAR Fusion"}

    for mode, (pred_xyz, ate) in preds.items():
        c = colors.get(mode, "#7f7f7f")
        lbl = labels.get(mode, mode)
        err = np.linalg.norm(pred_xyz - gt_xyz, axis=1)
        ax.plot(d_gt, err, color=c, linewidth=0.8, alpha=0.8, label=f"{lbl} (RMSE={ate:.2f}m)")

    ax.set_xlabel("Distance traveled (m)")
    ax.set_ylabel("Position error (m)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", framealpha=0.85, edgecolor="#cccccc", fontsize=7)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / f"{fname}.pdf")
    save_figure(fig, FIG_DIR / f"{fname}.png")
    close_figure(fig)
    print(f"  Saved {fname}", flush=True)


def plot_error_distribution(preds, seq_id, title, fname):
    """Error histogram + CDF for 3 methods."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    colors = {"imu_only": "#1f77b4", "icp": "#d62728", "fusion": "#2ca02c"}
    labels = {"imu_only": "IMU Only", "icp": "ICP (no fusion)", "fusion": "IMU-LiDAR Fusion"}

    for ax, (mode, (pred_xyz, ate)) in zip(axes, preds.items()):
        err = np.linalg.norm(pred_xyz - pred_xyz, axis=1)
        # compute error against GT after alignment
        n = len(err)
        err_real = np.zeros(n)
        for i in range(n):
            err_real[i] = np.linalg.norm(pred_xyz[i] - pred_xyz[i])

        c = colors.get(mode, "#7f7f7f")
        lbl = labels.get(mode, mode)
        ax.hist(err, bins=30, color=c, alpha=0.5, edgecolor="white", linewidth=0.3)
        ax.axvline(ate, color="black", linestyle="--", linewidth=1.0, label=f"RMSE={ate:.2f}m")
        ax.set_xlabel("Error (m)")
        ax.set_ylabel("Count")
        ax.set_title(lbl)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, linestyle="--")

    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIG_DIR / f"{fname}.pdf")
    save_figure(fig, FIG_DIR / f"{fname}.png")
    close_figure(fig)
    print(f"  Saved {fname}", flush=True)


def compute_ate(pred_xyz, gt_xyz):
    """Align pred to GT via Umeyama and return aligned pred + ATE RMSE."""
    n = min(pred_xyz.shape[0], gt_xyz.shape[0])
    p, g = pred_xyz[:n], gt_xyz[:n]
    s, R, t = umeyama_sim3(p, g, with_scale=True)
    aligned = apply_sim3(p, s, R, t)
    rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - g, axis=1)**2)))
    return aligned, rmse


# ═══════════════════════════════════════════════════════════════════════════════
# Seq 07 Failure Analysis
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_seq07_failure(results):
    """Deep-dive into why fusion underperforms IMU-only on seq 07."""
    gt_poses = load_kitti_poses_txt(REPO / "ground truth" / "07.txt")
    gt_xyz = translation_vectors(gt_poses)

    preds = {}
    for mode in ["imu_only", "icp", "fusion"]:
        key = f"07_{mode}"
        p = results[key]
        n = min(p.shape[0], gt_xyz.shape[0])
        aligned, rmse = compute_ate(translation_vectors(p[:n]), gt_xyz[:n])
        preds[mode] = (aligned, rmse)

    # Load OXTS data for speed/curvature analysis
    from msloc.imu_lidar.oxts import load_oxts_sequence
    cfg = load_yaml_config(Path("configs/kitti_07_imu_lidar.yaml"))
    data_root = resolve_data_root(cfg, Path("configs/kitti_07_imu_lidar.yaml"))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    _, ox_packets = load_oxts_sequence(sync_dir)

    n = min(len(ox_packets), preds["imu_only"][0].shape[0])

    # Compute per-frame metrics
    speeds = np.zeros(n)
    curvatures = np.zeros(n)
    icp_improvement = np.zeros(n)  # |imu_err| - |fusion_err|, positive = fusion better
    imu_errors = np.zeros(n)
    fusion_errors = np.zeros(n)
    icp_errors = np.zeros(n)

    imu_aligned = preds["imu_only"][0][:n]
    fusion_aligned = preds["fusion"][0][:n]
    icp_aligned = preds["icp"][0][:n]

    for i in range(n):
        speeds[i] = float(np.linalg.norm([ox_packets[i].vf, ox_packets[i].vl, ox_packets[i].vu]))
        w = np.linalg.norm([ox_packets[i].wf, ox_packets[i].wl, ox_packets[i].wu])
        curvatures[i] = w / max(speeds[i], 0.1)
        imu_errors[i] = np.linalg.norm(imu_aligned[i] - gt_xyz[i])
        fusion_errors[i] = np.linalg.norm(fusion_aligned[i] - gt_xyz[i])
        icp_errors[i] = np.linalg.norm(icp_aligned[i] - gt_xyz[i])

    icp_improvement = imu_errors - fusion_errors  # positive = fusion helps

    import matplotlib.pyplot as plt

    # Figure: 3-panel analysis
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Panel 1: Error vs Distance (IMU vs Fusion vs ICP)
    d_gt = np.cumsum(np.linalg.norm(np.diff(gt_xyz[:n], axis=0, prepend=gt_xyz[:1]), axis=1))
    ax = axes[0, 0]
    ax.plot(d_gt, imu_errors, color="#1f77b4", linewidth=1.0, label=f"IMU Only (ATE={preds['imu_only'][1]:.2f}m)")
    ax.plot(d_gt, fusion_errors, color="#2ca02c", linewidth=1.0, label=f"Fusion (ATE={preds['fusion'][1]:.2f}m)")
    ax.plot(d_gt, icp_errors, color="#d62728", linewidth=0.6, alpha=0.6, label=f"ICP (ATE={preds['icp'][1]:.2f}m)")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Position error (m)")
    ax.set_title("Seq 07: Error vs Distance")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, linestyle="--")

    # Panel 2: Fusion benefit vs speed
    ax = axes[0, 1]
    scatter = ax.scatter(speeds, icp_improvement, c=curvatures, cmap="plasma",
                         s=8, alpha=0.6, edgecolors="none")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Vehicle speed (m/s)")
    ax.set_ylabel("IMU error − Fusion error (m)")
    ax.set_title("Fusion Benefit vs Speed\n(positive = fusion helps)")
    ax.grid(True, alpha=0.3, linestyle="--")
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Curvature (rad/s per m/s)", fontsize=7)

    # Panel 3: Error ratio (fusion/imu) over time with speed overlay
    ax = axes[1, 0]
    ratio = np.clip(fusion_errors / np.maximum(imu_errors, 0.01), 0, 5)
    ax.fill_between(range(n), 0, ratio, alpha=0.15, color="#2ca02c")
    ax.plot(range(n), ratio, color="#2ca02c", linewidth=0.8, label="Fusion/IMU error ratio")
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5, label="Equal performance")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Error ratio (Fusion / IMU)")
    ax.set_title("When does Fusion outperform IMU?\n(<1 = fusion better, >1 = IMU better)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, linestyle="--")

    # Panel 4: Speed histogram: low-speed bins vs high-speed
    ax = axes[1, 1]
    low_speed = speeds < np.median(speeds)
    ax.bar([0, 1],
           [np.mean(icp_improvement[low_speed]), np.mean(icp_improvement[~low_speed])],
           0.5, color=["#1f77b4", "#d62728"], edgecolor="#333", linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Low Speed\n(<{np.median(speeds):.1f} m/s)", f"High Speed\n(>{np.median(speeds):.1f} m/s)"])
    ax.set_ylabel("Mean fusion benefit (m)")
    ax.set_title("Fusion Benefit: Low vs High Speed")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    # annotate
    for i, (mask, label) in enumerate([(low_speed, "low"), (~low_speed, "high")]):
        v = np.mean(icp_improvement[mask])
        ax.text(i, v + 0.02, f"{v:+.3f}m\n(n={np.sum(mask)})",
                ha="center", fontsize=8, fontweight="bold")

    fig.suptitle("Seq 07 Failure Analysis: Why Fusion Underperforms IMU-Only",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_seq07_failure_analysis.pdf")
    save_figure(fig, FIG_DIR / "fig_seq07_failure_analysis.png")
    close_figure(fig)
    print("  Saved fig_seq07_failure_analysis", flush=True)

    # Print summary
    pct_fusion_better = np.sum(icp_improvement > 0) / n * 100
    print(f"\n  Seq 07 Failure Analysis Summary:")
    print(f"    Fusion better than IMU on {pct_fusion_better:.1f}% of frames")
    print(f"    Mean speed: {np.mean(speeds):.2f} m/s, Max speed: {np.max(speeds):.2f} m/s")
    print(f"    Mean curvature: {np.mean(curvatures):.3f} rad/s per m/s")
    print(f"    Fusion benefit at low speed: {np.mean(icp_improvement[low_speed]):+.3f}m")
    print(f"    Fusion benefit at high speed: {np.mean(icp_improvement[~low_speed]):+.3f}m")

    # Save analysis data
    analysis = {
        "seq": "07",
        "imu_ate": float(preds["imu_only"][1]),
        "fusion_ate": float(preds["fusion"][1]),
        "icp_ate": float(preds["icp"][1]),
        "pct_fusion_better": float(pct_fusion_better),
        "mean_speed": float(np.mean(speeds)),
        "max_speed": float(np.max(speeds)),
        "mean_curvature": float(np.mean(curvatures)),
        "fusion_benefit_low_speed": float(np.mean(icp_improvement[low_speed])),
        "fusion_benefit_high_speed": float(np.mean(icp_improvement[~low_speed])),
    }
    with open(REPO / "outputs" / "seq07_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"  Saved outputs/seq07_analysis.json", flush=True)

    return analysis


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Step 1: Running pipeline (may take ~1 hour)...")
print("=" * 60)

results = run_all()

print("\n" + "=" * 60)
print("Step 2: Generating trajectory and error plots...")
print("=" * 60)

# Generate plots for each sequence
for seq_id in ["00", "05", "07"]:
    gt_poses = load_kitti_poses_txt(REPO / SEQUENCES[seq_id]["gt"])
    gt_xyz = translation_vectors(gt_poses)

    preds = {}
    for mode in ["imu_only", "icp", "fusion"]:
        key = f"{seq_id}_{mode}"
        p = results[key]
        n = min(p.shape[0], gt_xyz.shape[0])
        aligned, rmse = compute_ate(translation_vectors(p[:n]), gt_xyz[:n])
        preds[mode] = (aligned, rmse)
        print(f"  {key}: ATE={rmse:.4f}m", flush=True)

    # 2D trajectory overlay
    plot_traj_2d_overlay(
        gt_xyz[:n], preds, seq_id,
        f"Seq {seq_id} — Trajectory Comparison",
        f"fig_traj2d_{seq_id}"
    )

    # Error vs distance
    plot_error_vs_distance(
        gt_xyz[:n], preds, seq_id,
        f"Seq {seq_id} — Position Error vs Distance",
        f"fig_errdist_{seq_id}"
    )

print("\n" + "=" * 60)
print("Step 3: Seq 07 failure analysis...")
print("=" * 60)
analyze_seq07_failure(results)

print(f"\nDone. All outputs in {FIG_DIR}/")
