#!/usr/bin/env python3
"""Generate YOLO ablation figure and table for thesis."""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.visualization import set_paper_style, save_figure, close_figure, PALETTE

set_paper_style()
FIG_DIR = REPO / "outputs" / "figures"
TABLE_DIR = REPO / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# YOLO ablation results
results = [
    {"seq": "05", "method": "Stereo VO (no YOLO)", "ate": 2.2319, "rpe_t": 19.59, "rpe_r": 3.79, "time_s": 477},
    {"seq": "05", "method": "Stereo VO + YOLO", "ate": 2.0809, "rpe_t": 13.42, "rpe_r": 8.30, "time_s": 48},
    {"seq": "07", "method": "Stereo VO (no YOLO)", "ate": 1.2197, "rpe_t": 17.86, "rpe_r": 9.76, "time_s": 404},
    {"seq": "07", "method": "Stereo VO + YOLO", "ate": 3.4386, "rpe_t": 37.79, "rpe_r": 26.16, "time_s": 43},
]


# ═══════════════════════════════════════════════════════════════════════════════
# LaTeX TABLE
# ═══════════════════════════════════════════════════════════════════════════════
def gen_yolo_table():
    latex = r"""\begin{table}[htbp]
\centering
\caption{YOLO dynamic object filtering ablation for stereo VO.
YOLO filtering improves translation accuracy on Seq 05 (13.42\% vs 19.59\% RPE\textsubscript{t})
but degrades performance on Seq 07, suggesting sequence-dependent
effectiveness of dynamic object removal.}
\label{tab:yolo_ablation}
\begin{tabular}{llcccc}
\toprule
\textbf{Seq} & \textbf{Method} & \textbf{ATE (m)} & \textbf{RPE\textsubscript{t} (\%)} & \textbf{RPE\textsubscript{r}} & \textbf{Time (s)} \\
\midrule
"""
    for i, r in enumerate(results):
        if i > 0 and r["seq"] != results[i-1]["seq"]:
            latex += "\\midrule\n"
        latex += (f"  {r['seq']} & {r['method']} & "
                  f"{r['ate']:.2f} & {r['rpe_t']:.2f} & {r['rpe_r']:.2f} & "
                  f"{r['time_s']:.0f} \\\\\n")

    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return latex


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE: Grouped bar chart comparing YOLO vs no-YOLO
# ═══════════════════════════════════════════════════════════════════════════════
def gen_yolo_figure():
    import matplotlib.pyplot as plt

    for metric, ylabel, fname in [
        ("ate", "ATE RMSE (m)", "fig6_yolo_ate"),
        ("rpe_t", "RPE Translation (%)", "fig7_yolo_rpe_t"),
        ("rpe_r", "RPE Rotation (deg/100m)", "fig8_yolo_rpe_r"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

        for ax, seq in zip(axes, ["05", "07"]):
            seq_data = [r for r in results if r["seq"] == seq]
            labels = ["No YOLO", "YOLO"]
            vals = [seq_data[0][metric], seq_data[1][metric]]

            colors = ["#7f7f7f", "#d62728"]
            bars = ax.bar([0, 1], vals, 0.5, color=colors, edgecolor="#333333",
                         linewidth=0.8)

            ax.set_xticks([0, 1])
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_ylabel(ylabel)
            ax.set_title(f"Seq {seq}", fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3, linestyle="--")

            # Value labels
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.03,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

            # Arrow annotation showing improvement/degradation
            change_pct = (vals[1] - vals[0]) / vals[0] * 100
            color = "green" if (metric == "ate" and change_pct < 0) or \
                              (metric != "ate" and change_pct < 0) else "red"
            direction = "↓" if change_pct < 0 else "↑"
            ax.annotate(f"{direction}{abs(change_pct):.0f}%",
                       xy=(1, vals[1]), xytext=(0.5, max(vals) * 1.15),
                       ha="center", fontsize=8, color=color, fontweight="bold")

        fig.suptitle(f"YOLO Dynamic Filtering Ablation — {ylabel}",
                    fontweight="bold", fontsize=11)
        fig.tight_layout()
        save_figure(fig, FIG_DIR / f"{fname}.pdf")
        save_figure(fig, FIG_DIR / f"{fname}.png")
        close_figure(fig)
        print(f"  Saved {fname}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating YOLO ablation figures and tables...")

# Table
table = gen_yolo_table()
with open(TABLE_DIR / "table6_yolo_ablation.tex", "w") as f:
    f.write(table)

# Append to combined tables
with open(TABLE_DIR / "all_tables.tex", "a") as f:
    f.write("\n% === table6_yolo_ablation.tex ===\n")
    f.write(table)
print(f"  Table saved to {TABLE_DIR}/table6_yolo_ablation.tex")

# Figures
gen_yolo_figure()

# Key findings update
findings = """
YOLO ABLATION KEY FINDINGS:

Seq 05 (200 frames): YOLO filtering improves ATE (2.23→2.08m, -7%)
  and RPE_t (19.59→13.42%, -32%), but degrades RPE_r (3.79→8.30, +119%).

Seq 07 (200 frames): YOLO filtering severely degrades all metrics:
  ATE (1.22→3.44m, +182%), RPE_t (17.86→37.79%, +112%),
  RPE_r (9.76→26.16, +168%).

Analysis: YOLO filtering effectiveness is sequence-dependent. On Seq 05,
removing dynamic objects (cars, pedestrians) improves translation accuracy
by reducing outlier feature matches. However, the rotation degradation
suggests that kpt clustering on static regions provides weaker rotational
constraints. On Seq 07, YOLO likely removes too many valid static keypoints
(false positives on narrow roads / complex scenes), leading to catastrophic
degradation.

Speed: YOLO filtering reduces keypoint count by ~90%, making feature matching
~10× faster (48s vs 477s for 200 frames). However, this speedup comes at the
cost of reduced accuracy when scene geometry is unfavorable.
"""
with open(REPO / "outputs" / "key_findings.txt", "a") as f:
    f.write(findings)
print(findings)
print("Done.")
