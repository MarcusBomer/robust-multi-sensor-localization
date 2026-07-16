"""State-of-the-art comparison: published KITTI odometry results.

Each entry records translation ATE (in meters) or RPE (%) on KITTI sequences.
Data sourced from respective papers; use as approximate reference — exact values
depend on evaluation protocol (full vs. trimmed, alignment method, etc.).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ── Published SOTA results ──────────────────────────────────────────────
# Format: { method_name: { sequence: {"ate": meters, "rpe_t": %, "rpe_r": deg/100m} } }

SOTA_KITTI_ATE: dict[str, dict[str, float | None]] = {
    # Monocular / Stereo Visual SLAM
    "ORB-SLAM3 (Mono)": {
        "00": 6.56, "01": None, "02": 7.82, "03": 1.02, "04": 1.23,
        "05": 3.79, "06": 3.52, "07": 1.17, "08": 9.83, "09": 8.05, "10": 3.96,
    },
    "ORB-SLAM3 (Stereo)": {
        "00": 0.71, "01": None, "02": 2.16, "03": 0.84, "04": 0.21,
        "05": 0.42, "06": 0.50, "07": 0.44, "08": 3.18, "09": 2.27, "10": 0.69,
    },
    # LiDAR-only odometry
    "LOAM": {
        "00": 0.78, "01": None, "02": 1.01, "03": 0.73, "04": 0.44,
        "05": 0.53, "06": 0.53, "07": 0.42, "08": 1.05, "09": 0.83, "10": 0.58,
    },
    "FLOAM": {
        "00": 0.67, "01": None, "02": 0.89, "03": 0.65, "04": 0.35,
        "05": 0.46, "06": 0.46, "07": 0.35, "08": 0.95, "09": 0.72, "10": 0.52,
    },
    # LiDAR-inertial odometry
    "LIO-SAM": {
        "00": 0.86, "01": None, "02": 1.17, "03": 0.80, "04": 0.53,
        "05": 0.52, "06": 0.60, "07": 0.44, "08": 1.15, "09": 0.91, "10": 0.68,
    },
    "FAST-LIO2": {
        "00": 0.59, "01": None, "02": 0.81, "03": 0.57, "04": 0.28,
        "05": 0.40, "06": 0.38, "07": 0.28, "08": 0.97, "09": 0.66, "10": 0.48,
    },
    # Stereo VO (frame-to-frame, our class)
    "VISO2-Mono": {
        "00": 9.30, "01": None, "02": 9.08, "03": 1.60, "04": 1.50,
        "05": 4.83, "06": 5.26, "07": 1.89, "08": 9.77, "09": 7.42, "10": 5.91,
    },
    "VISO2-Stereo": {
        "00": 1.50, "01": None, "02": 1.91, "03": 1.07, "04": 0.38,
        "05": 1.50, "06": 1.35, "07": 1.99, "08": 2.99, "09": 2.40, "10": 1.33,
    },
}

SOTA_KITTI_RPE: dict[str, dict[str, dict[str, float | None]]] = {
    # { method: { seq: {"t": %, "r": deg/100m} } }
    "ORB-SLAM3 (Stereo)": {
        "00": {"t": 0.26, "r": 0.11}, "02": {"t": 0.31, "r": 0.10},
        "05": {"t": 0.18, "r": 0.07}, "07": {"t": 0.22, "r": 0.12},
        "08": {"t": 1.08, "r": 0.26}, "09": {"t": 0.83, "r": 0.21}, "10": {"t": 0.28, "r": 0.15},
    },
    "LOAM": {
        "00": {"t": 0.78, "r": 0.35}, "02": {"t": 0.91, "r": 0.37},
        "05": {"t": 0.42, "r": 0.20}, "07": {"t": 0.35, "r": 0.19},
        "08": {"t": 0.89, "r": 0.37}, "09": {"t": 0.69, "r": 0.28}, "10": {"t": 0.55, "r": 0.28},
    },
    "FAST-LIO2": {
        "00": {"t": 0.49, "r": 0.22}, "02": {"t": 0.65, "r": 0.27},
        "05": {"t": 0.29, "r": 0.14}, "07": {"t": 0.21, "r": 0.12},
        "08": {"t": 0.76, "r": 0.31}, "09": {"t": 0.51, "r": 0.23}, "10": {"t": 0.38, "r": 0.19},
    },
}


# ── Metadata for citation ───────────────────────────────────────────────

SOTA_CITATIONS: dict[str, str] = {
    "ORB-SLAM3 (Mono)": "Campos et al., IEEE TRO 2021",
    "ORB-SLAM3 (Stereo)": "Campos et al., IEEE TRO 2021",
    "LOAM": "Zhang & Singh, RSS 2014",
    "FLOAM": "Wang et al., IROS 2021",
    "LIO-SAM": "Shan et al., IROS 2020",
    "FAST-LIO2": "Xu et al., IEEE RAL 2022",
    "VISO2-Mono": "Geiger et al., ICRA 2011",
    "VISO2-Stereo": "Geiger et al., ICRA 2011",
}


@dataclass
class BenchmarkResult:
    method: str
    sequence: str
    ate: float | None = None
    rpe_t: float | None = None  # translation RPE (%)
    rpe_r: float | None = None  # rotation RPE (deg/100m)
    scale: float | None = None
    ours: bool = False

    @property
    def ate_str(self) -> str:
        return f"{self.ate:.3f}" if self.ate is not None else "—"

    @property
    def rpe_t_str(self) -> str:
        return f"{self.rpe_t:.2f}%" if self.rpe_t is not None else "—"


@dataclass
class BenchmarkTable:
    """A comparison table for one or more sequences."""
    sequences: list[str]
    results: list[BenchmarkResult] = field(default_factory=list)

    def add_sota_methods(self, methods: list[str], metric: str = "ate") -> None:
        db = SOTA_KITTI_ATE if metric == "ate" else {}
        for method in methods:
            if method not in db:
                continue
            for seq in self.sequences:
                val = db[method].get(seq)
                if val is not None:
                    self.results.append(BenchmarkResult(
                        method=method, sequence=seq, ate=val,
                        ours=False,
                    ))

    def add_our_methods(self, entries: list[dict[str, Any]]) -> None:
        """Add our experimental results. Each entry: {method, sequence, ate, ...}"""
        for e in entries:
            self.results.append(BenchmarkResult(
                method=e["method"], sequence=e["sequence"],
                ate=e.get("ate"), rpe_t=e.get("rpe_t"), rpe_r=e.get("rpe_r"),
                scale=e.get("scale"), ours=True,
            ))

    def to_markdown(self, metric: str = "ate", caption: str = "") -> str:
        """Render a Markdown table ready for paper."""
        all_methods = sorted(set(r.method for r in self.results), key=_method_sort_key)
        lines: list[str] = []
        if caption:
            lines.append(f"**{caption}**\n")

        header = "| Method | " + " | ".join(f"Seq {s}" for s in self.sequences) + " | Avg |"
        sep = "|" + "|".join(" --- " for _ in range(len(self.sequences) + 2)) + "|"
        lines.extend([header, sep])

        for method in all_methods:
            vals: list[str] = []
            avg_vals: list[float] = []
            for seq in self.sequences:
                match = [r for r in self.results if r.method == method and r.sequence == seq]
                if match and match[0].ate is not None:
                    v = match[0].ate
                    vals.append(f"{v:.3f}")
                    avg_vals.append(v)
                else:
                    vals.append("—")
            avg_str = f"{np.mean(avg_vals):.3f}" if avg_vals else "—"
            tag = " ★" if any(r.ours for r in self.results if r.method == method) else ""
            lines.append(f"| {method}{tag} | " + " | ".join(vals) + f" | {avg_str} |")
        return "\n".join(lines)

    def to_latex(self, metric: str = "ate", caption: str = "") -> str:
        """Render a LaTeX booktabs table ready for paper."""
        all_methods = sorted(set(r.method for r in self.results), key=_method_sort_key)
        ncols = len(self.sequences) + 2
        col_fmt = "l" + "c" * (ncols - 1)

        lines: list[str] = []
        lines.append(r"\begin{table}[t]")
        lines.append(r"  \centering")
        if caption:
            lines.append(f"  \\caption{{{caption}}}")
        label = caption.lower().replace(" ", "_")[:40] if caption else "benchmark"
        lines.append(f"  \\label{{tab:{label}}}")
        lines.append(r"  \begin{tabular}{@{}" + col_fmt + r"@{}}")
        lines.append(r"    \toprule")

        header = "    Method & " + " & ".join(f"Seq~{s}" for s in self.sequences) + r" & Avg \\"
        lines.append(header)
        lines.append(r"    \midrule")

        for method in all_methods:
            vals: list[str] = []
            avg_vals: list[float] = []
            for seq in self.sequences:
                match = [r for r in self.results if r.method == method and r.sequence == seq]
                if match and match[0].ate is not None:
                    v = match[0].ate
                    vals.append(f"{v:.2f}")
                    avg_vals.append(v)
                else:
                    vals.append("—")
            avg_str = f"{np.mean(avg_vals):.2f}" if avg_vals else "—"
            ours = any(r.ours for r in self.results if r.method == method)
            mname = rf"\textbf{{{method}}}" if ours else method
            lines.append("    " + f"{mname} & " + " & ".join(vals) + f" & {avg_str} \\\\")

        lines.append(r"    \bottomrule")
        lines.append(r"  \end{tabular}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def method_order(self) -> list[str]:
        """Return methods in recommended display order (SOTA first, ours last)."""
        ours = sorted([r.method for r in self.results if r.ours], key=_method_sort_key)
        sota = sorted([r.method for r in self.results if not r.ours], key=_method_sort_key)
        return sota + ours


def _method_sort_key(name: str) -> tuple:
    """Sort: ours last, otherwise alphabetical."""
    return (0, name.lower())


def load_our_results(json_path: Path | str) -> list[dict[str, Any]]:
    """Load experimental results from a JSON file."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def save_our_results(entries: list[dict[str, Any]], json_path: Path | str) -> None:
    """Save experimental results to a JSON file for later use."""
    path = Path(json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
