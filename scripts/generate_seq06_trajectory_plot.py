#!/usr/bin/env python3
"""Generate the missing short-protocol Seq 06 trajectory plot from cached deltas."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "outputs" / ".mplconfig"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.evaluation import chain_poses
from msloc.imu_lidar.mlp import analytical_fusion_alpha, blend_SE3
from msloc.metrics.alignment import apply_sim3, umeyama_sim3

from run_unified_evaluation import collect_sequence  # noqa: E402


def _xyz_from_poses(poses: np.ndarray) -> np.ndarray:
    return poses[:, :3, 3]


def _aligned_xyz(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> np.ndarray:
    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=True)
    return apply_sim3(pred_xyz, s, r, t)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    cache = collect_sequence("06", rng, use_pt2plane=False)
    T_IC = np.linalg.inv(cache["T_CI"])
    n = len(cache["t_imu"])

    analytical_deltas = []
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
        analytical_deltas.append((R, t))

    trajectories = {
        "IMU Only": chain_poses(list(zip(cache["R_imu"], cache["t_imu"])), T_IC),
        "ICP Only": chain_poses(list(zip(cache["R_icp"], cache["t_icp"])), T_IC),
        "Analytical": chain_poses(analytical_deltas, T_IC),
    }
    gt_xyz = _xyz_from_poses(cache["T_WC_gt"])

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], color="black", linewidth=1.5, label="Ground Truth")
    colors = {"IMU Only": "#4477AA", "ICP Only": "#CC6677", "Analytical": "#228833"}
    for name, poses in trajectories.items():
        pred_xyz = _xyz_from_poses(poses)
        aligned = _aligned_xyz(pred_xyz, gt_xyz[: pred_xyz.shape[0]])
        ax.plot(aligned[:, 0], aligned[:, 1], linewidth=1.0, color=colors[name], label=name)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Seq 06 short-protocol trajectory")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    out_dir = REPO / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        out = out_dir / f"fig_traj2d_06.{suffix}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
