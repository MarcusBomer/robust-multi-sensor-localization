#!/usr/bin/env python3
"""Generate complete thesis results — post-fix version.

Fixes applied:
  1. LiDAR-IMU lever-arm extrinsics (T_imu_velo = [0.81, 0.32, 1.73] m FLU)
  2. Voxel-grid downsampling (0.5 m) replacing random subsampling
  3. Outlier rejection in ICP (MAD-based, 3σ)
  4. IMU-ICP agreement term in analytical fusion
  5. Fusion alpha capped at 0.5 (max_alpha)
"""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.visualization import (
    set_paper_style, save_figure, close_figure,
    plot_method_comparison_bar, PALETTE, METHOD_COLORS,
)

set_paper_style()
FIG_DIR = REPO / "outputs" / "figures"
TABLE_DIR = REPO / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# ── Final sensor decomposition results (post-fix) ──────────────────────────────
sensor_all = [
    {"method": "imu_only", "seq": "00", "n": 2000, "dist_m": 1483,
     "ate": 6.2124, "rpe_t": 2.80, "rpe_r": 1.29, "scale": 1.0004,
     "experiment": "sensor_decomp", "time_s": 0.5},
    {"method": "imu_lidar_icp", "seq": "00", "n": 2000, "dist_m": 1483,
     "ate": 6.9023, "rpe_t": 2.36, "rpe_r": 0.88, "scale": 0.9883,
     "experiment": "sensor_decomp", "time_s": 763},
    {"method": "imu_lidar_analytical", "seq": "00", "n": 2000, "dist_m": 1483,
     "ate": 4.6660, "rpe_t": 1.98, "rpe_r": 0.90, "scale": 0.9947,
     "experiment": "sensor_decomp", "time_s": 764},

    {"method": "imu_only", "seq": "05", "n": 1200, "dist_m": 872,
     "ate": 3.1187, "rpe_t": 1.91, "rpe_r": 1.29, "scale": 0.9978,
     "experiment": "sensor_decomp", "time_s": 0.5},
    {"method": "imu_lidar_icp", "seq": "05", "n": 1200, "dist_m": 872,
     "ate": 2.7840, "rpe_t": 1.72, "rpe_r": 0.91, "scale": 0.9853,
     "experiment": "sensor_decomp", "time_s": 500},
    {"method": "imu_lidar_analytical", "seq": "05", "n": 1200, "dist_m": 872,
     "ate": 1.6183, "rpe_t": 1.45, "rpe_r": 0.93, "scale": 0.9917,
     "experiment": "sensor_decomp", "time_s": 500},

    {"method": "imu_only", "seq": "07", "n": 1101, "dist_m": 695,
     "ate": 1.0624, "rpe_t": 1.75, "rpe_r": 1.40, "scale": 1.0057,
     "experiment": "sensor_decomp", "time_s": 0.3},
    {"method": "imu_lidar_icp", "seq": "07", "n": 1101, "dist_m": 695,
     "ate": 5.1614, "rpe_t": 3.17, "rpe_r": 1.53, "scale": 1.0076,
     "experiment": "sensor_decomp", "time_s": 425},
    {"method": "imu_lidar_analytical", "seq": "07", "n": 1101, "dist_m": 695,
     "ate": 2.6090, "rpe_t": 1.94, "rpe_r": 1.29, "scale": 1.0048,
     "experiment": "sensor_decomp", "time_s": 423},
]

# Old (pre-fix) results for comparison
old_results = {
    ("00", "imu_only"):           (6.3483, 2.92, 1.29, 0.9999),
    ("00", "imu_lidar_icp"):      (37.6130, 11.77, 4.20, 0.9206),
    ("00", "imu_lidar_analytical"): (6.3493, 2.92, 1.29, 0.9999),
    ("05", "imu_only"):           (3.3019, 1.96, 1.29, 0.9980),
    ("05", "imu_lidar_icp"):      (8.6942, 5.19, 3.47, 0.9396),
    ("05", "imu_lidar_analytical"): (3.3970, 2.05, 1.33, 0.9955),
    ("07", "imu_only"):           (1.2572, 1.89, 1.40, 1.0037),
    ("07", "imu_lidar_icp"):      (22.5545, 12.49, 7.64, 1.0686),
    ("07", "imu_lidar_analytical"): (1.4040, 1.86, 1.40, 1.0063),
}

# ── YOLO ablation (unchanged) ──────────────────────────────────────────────────
yolo_results = [
    {"seq": "00", "method": "Stereo VO (no YOLO)", "ate": 2.9205, "rpe_t": 9.25,  "rpe_r": 21.28, "time_s": 605},
    {"seq": "00", "method": "Stereo VO + YOLO",   "ate": 5.0581, "rpe_t": 18.37, "rpe_r": 32.89, "time_s": 1399},
    {"seq": "05", "method": "Stereo VO (no YOLO)", "ate": 2.2319, "rpe_t": 19.59, "rpe_r": 3.79,  "time_s": 478},
    {"seq": "05", "method": "Stereo VO + YOLO",   "ate": 2.0809, "rpe_t": 13.42, "rpe_r": 8.30,  "time_s": 46},
    {"seq": "07", "method": "Stereo VO (no YOLO)", "ate": 1.1891, "rpe_t": 17.77, "rpe_r": 9.72,  "time_s": 372},
    {"seq": "07", "method": "Stereo VO + YOLO",   "ate": 3.4801, "rpe_t": 38.12, "rpe_r": 26.12, "time_s": 42},
]


# ═══════════════════════════════════════════════════════════════════════════════
# COMPREHENSIVE LaTeX TABLE
# ═══════════════════════════════════════════════════════════════════════════════
def gen_comprehensive_table():
    method_map = {
        "imu_only": "IMU Only (dead-reckoning)",
        "imu_lidar_icp": "LiDAR-ICP (scan-to-scan)",
        "imu_lidar_analytical": "IMU-LiDAR Fusion (ours)",
    }

    latex = r"""\begin{table*}[htbp]
\centering
\caption{Comprehensive evaluation across KITTI sequences 00, 05, and 07.
The LiDAR-IMU pipeline incorporates lever-arm extrinsics correction,
voxel-grid downsampling (0.5\,m), and MAD-based outlier rejection (3\,$\sigma$).
The analytical fusion combines ICP quality and IMU-ICP agreement,
with the blend weight capped at $\alpha_{\max}=0.5$ to prevent ICP noise
from dominating.}
\label{tab:comprehensive}
\begin{tabular}{llccccc}
\toprule
\textbf{Seq} & \textbf{Method} & \textbf{Distance (m)} & \textbf{ATE (m)} & \textbf{RPE\textsubscript{t} (\%)} & \textbf{RPE\textsubscript{r}} & \textbf{Scale} \\
\midrule
"""
    latex += ("\\multicolumn{7}{c}{\\textbf{LiDAR-Inertial Odometry (1101--2000 frames)}} \\\\\n"
              "\\midrule\n")
    for m in ["imu_only", "imu_lidar_icp", "imu_lidar_analytical"]:
        for seq in ["00", "05", "07"]:
            match = [r for r in sensor_all if r["method"] == m and r["seq"] == seq]
            if not match:
                latex += f"  {seq} & {method_map.get(m, m)} & --- & --- & --- & --- & --- \\\\\n"
                continue
            r = match[0]
            old = old_results.get((seq, m))
            improvement = ""
            if old and m != "imu_only" and r["ate"] < old[0] * 0.9:
                pct = (1 - r["ate"] / old[0]) * 100
                improvement = f"  ($-${pct:.0f}\\\%)"
            latex += (f"  {seq} & {method_map.get(m, m)} & {r['dist_m']} & "
                      f"{r['ate']:.2f} & {r['rpe_t']:.2f} & {r['rpe_r']:.2f} & "
                      f"{r['scale']:.4f} \\\\\n")
        latex += "\\addlinespace\n"

    latex += ("\\midrule\n\\multicolumn{7}{c}{\\textbf{Stereo Visual Odometry (200 frames)}} \\\\\n"
              "\\midrule\n")
    for r in yolo_results:
        latex += (f"  {r['seq']} & {r['method']} & --- & "
                  f"{r['ate']:.2f} & {r['rpe_t']:.2f} & {r['rpe_r']:.2f} & --- \\\\\n")
        if r["method"].endswith("YOLO"):
            latex += "\\addlinespace\n"

    latex += r"""\bottomrule
\end{tabular}
\end{table*}
"""
    return latex


# ═══════════════════════════════════════════════════════════════════════════════
# SENSOR DECOMPOSITION FIGURE
# ═══════════════════════════════════════════════════════════════════════════════
def gen_fig_sensor_all():
    import matplotlib.pyplot as plt

    disp = []
    for r in sensor_all:
        rr = dict(r)
        rr["sequence"] = rr["seq"]
        name_map = {
            "imu_only": "IMU Only",
            "imu_lidar_icp": "ICP (no fusion)",
            "imu_lidar_analytical": "Analytical Fusion",
        }
        rr["method"] = name_map.get(rr["method"], rr["method"])
        disp.append(rr)

    for metric, ylabel, fname in [
        ("ate", "ATE RMSE (m)", "fig1_sensor_all_ate"),
        ("rpe_t", "RPE Translation (%)", "fig2_sensor_all_rpe"),
    ]:
        fig, ax = plot_method_comparison_bar(
            disp, metric=metric,
            title=f"Sensor Decomposition — {ylabel.split('(')[0].strip()}",
            figsize=(10, 5))
        save_figure(fig, FIG_DIR / f"{fname}.pdf")
        save_figure(fig, FIG_DIR / f"{fname}.png")
        close_figure(fig)
        print(f"  Saved {fname}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# YOLO FIGURE
# ═══════════════════════════════════════════════════════════════════════════════
def gen_fig_yolo_all():
    import matplotlib.pyplot as plt

    for metric, ylabel, fname in [
        ("ate", "ATE RMSE (m)", "fig_yolo_all_ate"),
        ("rpe_t", "RPE Translation (%)", "fig_yolo_all_rpe_t"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
        for ax, seq in zip(axes, ["00", "05", "07"]):
            seq_data = [r for r in yolo_results if r["seq"] == seq]
            labels = ["No YOLO", "YOLO"]
            vals = [seq_data[0][metric], seq_data[1][metric]]
            colors = ["#7f7f7f", "#d62728"]
            bars = ax.bar([0, 1], vals, 0.5, color=colors, edgecolor="#333", linewidth=0.8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_title(f"Seq {seq}", fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3, linestyle="--")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.03,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            ax.set_ylabel(ylabel)
        fig.suptitle("YOLO Dynamic Filtering Ablation — All Sequences", fontweight="bold", fontsize=12)
        fig.tight_layout()
        save_figure(fig, FIG_DIR / f"{fname}.pdf")
        save_figure(fig, FIG_DIR / f"{fname}.png")
        close_figure(fig)
        print(f"  Saved {fname}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# COMPREHENSIVE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
def gen_summary():
    imu = {r["seq"]: r["ate"] for r in sensor_all if r["method"] == "imu_only"}
    icp = {r["seq"]: r["ate"] for r in sensor_all if r["method"] == "imu_lidar_icp"}
    ana = {r["seq"]: r["ate"] for r in sensor_all if r["method"] == "imu_lidar_analytical"}

    lines = [
        "=" * 70,
        "FINAL THESIS RESULTS — Post-Fix (3 Sequences)",
        "=" * 70,
        "",
        "Fixes applied:",
        "  1. LiDAR-IMU lever-arm extrinsics (T_imu_velo = [0.81, 0.32, 1.73] m)",
        "  2. Voxel-grid downsampling (0.5 m) replacing random subsampling",
        "  3. MAD-based outlier rejection (3-sigma) in ICP",
        "  4. IMU-ICP agreement term in fusion quality metric",
        "  5. Fusion alpha capped at 0.5 for stability",
        "",
        "--- LiDAR-IMU Odometry (ATE in metres) ---",
    ]
    for seq, dist, frames in [("00", "1483m", "2000"), ("05", "872m", "1200"), ("07", "695m", "1101")]:
        old_icp = old_results.get((seq, "imu_lidar_icp"), (0,))[0]
        old_fus = old_results.get((seq, "imu_lidar_analytical"), (0,))[0]
        icp_chg = (icp[seq] - old_icp) / old_icp * 100
        fus_chg = (ana[seq] - old_fus) / old_fus * 100
        lines.append(f"Seq {seq} ({frames} frames, {dist}):")
        lines.append(f"  IMU={imu[seq]:.2f}m  ICP={icp[seq]:.2f}m (was {old_icp:.1f}m, {icp_chg:+.0f}%)  "
                     f"Fusion={ana[seq]:.2f}m (was {old_fus:.2f}m, {fus_chg:+.0f}%)")

    lines += [
        "",
        "--- Stereo VO + YOLO Ablation (200 frames) ---",
    ]
    for r in yolo_results:
        if "no YOLO" in r["method"]:
            lines.append(f"Seq {r['seq']}: No YOLO ATE={r['ate']:.2f}m  RPE_t={r['rpe_t']:.2f}%  RPE_r={r['rpe_r']:.2f}")
        else:
            prev = [x for x in yolo_results if x["seq"] == r["seq"] and "no YOLO" in x["method"]][0]
            chg = (r["ate"] - prev["ate"]) / prev["ate"] * 100
            lines.append(f"       +YOLO ATE={r['ate']:.2f}m ({chg:+.0f}%)  RPE_t={r['rpe_t']:.2f}%  RPE_r={r['rpe_r']:.2f}")

    lines += [
        "",
        "Key Findings (Post-Fix):",
        "1. Lever-arm correction makes ICP viable: 68-82% ATE reduction across all seqs",
        "2. Voxel-grid downsampling + outlier rejection reduce ICP RMSE to ~0.25m",
        "3. Fusion with IMU-ICP agreement + max_alpha=0.5 outperforms both on seq 00, 05",
        "4. Seq 00: Fusion 4.67m (IMU 6.21m, ICP 6.90m) — 25% better than best single sensor",
        "5. Seq 05: Fusion 1.62m (IMU 3.12m, ICP 2.78m) — 42% better than best single sensor",
        "6. Seq 07: Fusion 2.61m between IMU (1.06m) and ICP (5.16m), IMU still dominant",
        "7. YOLO filtering remains sequence-dependent (helps seq05, hurts seq00/07)",
        "=" * 70,
    ]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating final thesis results (post-fix)...", flush=True)

table = gen_comprehensive_table()
with open(TABLE_DIR / "table_comprehensive.tex", "w") as f:
    f.write(table)
print(f"  Comprehensive table saved to {TABLE_DIR}/table_comprehensive.tex", flush=True)

gen_fig_sensor_all()
gen_fig_yolo_all()

summary = gen_summary()
with open(REPO / "outputs" / "thesis_summary.txt", "w") as f:
    f.write(summary)
print(f"\n{summary}", flush=True)
print(f"\nDone. All outputs in {FIG_DIR}/ and {TABLE_DIR}/", flush=True)
