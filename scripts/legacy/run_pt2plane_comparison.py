#!/usr/bin/env python3
"""Point-to-Point vs Point-to-Plane ICP comparison on KITTI 00/05/07.

Compares both ICP variants with Analytical, EKF, and MLP fusion.
"""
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


def eval_config(cfg_path: Path, gt_path: str, methods: dict, rng: np.random.Generator) -> dict:
    cfg = load_yaml_config(cfg_path)
    data_root = resolve_data_root(cfg, cfg_path)
    seq_cfg = cfg.get("sequence", {})
    calib = resolve_path(data_root, str(seq_cfg["calib"]))
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, gt_path)
    gt_poses = load_kitti_poses_txt(gt_file)
    num_frames = min(gt_poses.shape[0], MAX_FRAMES)

    results = {}
    for name, kwargs in methods.items():
        print(f"    {name}...", flush=True)
        poses = run_imu_lidar_odometry(
            sync_dir=Path(sync_dir), calib_path=Path(calib),
            num_frames=num_frames, cfg=cfg, **kwargs,
        )
        pred_xyz = translation_vectors(poses)
        gt_xyz = translation_vectors(gt_poses[:poses.shape[0]])
        n = min(pred_xyz.shape[0], gt_xyz.shape[0])
        s, R, t = umeyama_sim3(pred_xyz[:n], gt_xyz[:n], with_scale=True)
        aligned = apply_sim3(pred_xyz[:n], s, R, t)
        rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz[:n], axis=1)**2)))
        results[name] = rmse
        print(f"      ATE={rmse:.4f}m", flush=True)
    return results


def main():
    rng = np.random.default_rng(42)
    all_results: dict[str, dict] = {}

    for seq_id in ["00", "05", "07"]:
        print(f"\n{'='*60}\nSequence {seq_id}\n{'='*60}")

        methods = {
            "IMU Only":                {"use_imu_only": True, "rng": rng},
            "Pt-Point ICP Only":        {"rng": rng},
            "Pt-Plane ICP Only":        {"rng": rng, "use_pt2plane": True},
            "Analytical (Pt-Point)":   {"use_analytical_fusion": True, "rng": rng},
            "Analytical (Pt-Plane)":   {"use_analytical_fusion": True, "rng": rng, "use_pt2plane": True},
            "EKF (Pt-Point)":          {"use_ekf_fusion": True, "rng": rng},
            "EKF (Pt-Plane)":          {"use_ekf_fusion": True, "rng": rng, "use_pt2plane": True},
        }

        # Load best MLP from cross-validation for this sequence
        mlp_path = REPO / "outputs" / "mlp_weights"
        if seq_id == "00":
            mlp_file = mlp_path / "mlp_Train05_to_Test00_07.npz"
        elif seq_id == "05":
            # best CV for seq05 was Train00→05+07 or Train07→00+05
            mlp_file = mlp_path / "mlp_Train00_to_Test05_07.npz"
        else:
            mlp_file = mlp_path / "mlp_Train05_to_Test00_07.npz"

        if mlp_file.exists():
            from msloc.imu_lidar.mlp import TinyFusionMLP
            data = np.load(mlp_file)
            mlp = TinyFusionMLP(w1=data["w1"], b1=data["b1"], w2=data["w2"], b2=float(data["b2"].item()))
            methods["MLP (Pt-Point)"] = {"use_mlp_fusion": True, "fusion_mlp": mlp, "rng": rng}
            methods["MLP (Pt-Plane)"] = {"use_mlp_fusion": True, "fusion_mlp": mlp, "rng": rng, "use_pt2plane": True}
            print(f"  Loaded MLP from {mlp_file.name}")

        seq_results = eval_config(CONFIGS[seq_id], GT_PATHS[seq_id], methods, rng)
        all_results[seq_id] = seq_results

    # ── Summary ──
    print(f"\n{'='*80}")
    print("POINT-TO-POINT vs POINT-TO-PLANE COMPARISON")
    print(f"{'='*80}")

    for seq_id in ["00", "05", "07"]:
        r = all_results[seq_id]
        print(f"\n  Seq {seq_id}:")
        for name, ate in r.items():
            print(f"    {name:30s} ATE={ate:.4f}m")

        # Head-to-head comparison
        if "Analytical (Pt-Point)" in r and "Analytical (Pt-Plane)" in r:
            pt = r["Analytical (Pt-Point)"]
            pl = r["Analytical (Pt-Plane)"]
            delta = (pl - pt) / pt * 100
            print(f"    → Analytical Pt-Plane vs Pt-Point: {delta:+.1f}%")

    # ── LaTeX table ──
    tex = r"""\begin{table}[htbp]
\centering
\caption{Point-to-Point vs Point-to-Plane ICP comparison.
All methods use the same preprocessing (z\_clip + voxel + outlier rejection).
MLP weights from best cross-validation split per sequence.}
\label{tab:pt2plane}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
\textbf{Method} & \multicolumn{2}{c}{\textbf{Seq 00}} & \multicolumn{2}{c}{\textbf{Seq 05}} & \multicolumn{2}{c}{\textbf{Seq 07}} \\
& Pt-Point & Pt-Plane & Pt-Point & Pt-Plane & Pt-Point & Pt-Plane \\
\midrule
"""
    rows = [
        ("ICP Only", "Pt-Point ICP Only", "Pt-Plane ICP Only"),
        ("Analytical", "Analytical (Pt-Point)", "Analytical (Pt-Plane)"),
        ("EKF", "EKF (Pt-Point)", "EKF (Pt-Plane)"),
    ]
    if "MLP (Pt-Point)" in all_results.get("00", {}):
        rows.append(("MLP", "MLP (Pt-Point)", "MLP (Pt-Plane)"))

    for label, pt_key, pl_key in rows:
        r00, r05, r07 = all_results["00"], all_results["05"], all_results["07"]
        pt00 = r00.get(pt_key, 0); pl00 = r00.get(pl_key, 0)
        pt05 = r05.get(pt_key, 0); pl05 = r05.get(pl_key, 0)
        pt07 = r07.get(pt_key, 0); pl07 = r07.get(pl_key, 0)
        tex += f"  {label} & {pt00:.2f} & {pl00:.2f} & {pt05:.2f} & {pl05:.2f} & {pt07:.2f} & {pl07:.2f} \\\\\n"

    tex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    tex_path = TABLE_DIR / "table_pt2plane.tex"
    tex_path.write_text(tex)
    print(f"\n  Saved {tex_path}")

    # ── Bar chart ──
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, seq_id in zip(axes, ["00", "05", "07"]):
        r = all_results[seq_id]
        paired = [("ICP Only", "Pt-Point ICP Only", "Pt-Plane ICP Only"),
                  ("Analytical", "Analytical (Pt-Point)", "Analytical (Pt-Plane)"),
                  ("EKF", "EKF (Pt-Point)", "EKF (Pt-Plane)")]
        if "MLP (Pt-Point)" in r:
            paired.append(("MLP", "MLP (Pt-Point)", "MLP (Pt-Plane)"))

        x = np.arange(len(paired))
        width = 0.35
        pt_vals = [r[pk] for _, pk, _ in paired]
        pl_vals = [r[pk] for _, _, pk in paired]
        b1 = ax.bar(x - width/2, pt_vals, width, label="Pt-Point", color="#1f77b4", edgecolor="#333", linewidth=0.5)
        b2 = ax.bar(x + width/2, pl_vals, width, label="Pt-Plane", color="#ff7f0e", edgecolor="#333", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([l for l, _, _ in paired], fontsize=7)
        ax.set_title(f"Seq {seq_id}", fontweight="bold")
        ax.set_ylabel("ATE (m)")
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=7)
        for bar, v in zip(b1, pt_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(pt_vals+pl_vals)*0.02,
                    f"{v:.2f}", ha="center", fontsize=6, fontweight="bold")
        for bar, v in zip(b2, pl_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(pt_vals+pl_vals)*0.02,
                    f"{v:.2f}", ha="center", fontsize=6, fontweight="bold")

    fig.suptitle("Point-to-Point vs Point-to-Plane ICP", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_pt2plane.pdf")
    save_figure(fig, FIG_DIR / "fig_pt2plane.png")
    close_figure(fig)
    print(f"  Saved fig_pt2plane")

    json_path = REPO / "outputs" / "pt2plane_results.json"
    json_path.write_text(json.dumps(all_results, indent=2))
    print(f"  Saved {json_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
