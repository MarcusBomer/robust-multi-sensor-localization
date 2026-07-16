"""Paper-quality visualization for SLAM/odometry evaluation.

Provides programmatic APIs (not CLI) so that plot generation can be scripted
for a thesis or paper.  All functions accept numpy arrays and return
(matplotlib Figure, axes) tuples for further customisation before saving.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from msloc.metrics.alignment import apply_sim3, umeyama_sim3

# ── Colour palette ─────────────────────────────────────────────────────────
# Colour-blind friendly + distinguishable when printed greyscale.
PALETTE = {
    "gt":       "#1a1a1a",   # near-black
    "pred":     "#d62728",   # red
    "aligned":  "#1f77b4",   # blue
    "error":    "#d62728",   # red
    "ours":     "#2ca02c",   # green
    "sota":     "#7f7f7f",   # grey
    "bar_ours": "#2ca02c",   # green
    "bar_sota": "#bcbd22",   # olive
    "bar_other":"#7f7f7f",   # grey
}
METHOD_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def set_paper_style(
    *,
    small: bool = False,
    latex: bool = False,
    serif: bool = True,
) -> None:
    """Configure matplotlib rcParams for publication-quality output.

    Parameters
    ----------
    small :
        Use smaller font sizes suitable for a 2-column paper figure.
    latex :
        Enable LaTeX text rendering (requires LaTeX installation).
    serif :
        Use serif font family (Times New Roman / STIX).
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    base_size = 8 if small else 10
    mpl.rcParams.update({
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 1,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.3,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "#cccccc",
    })
    if serif:
        mpl.rcParams.update({
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
        })
    if latex:
        mpl.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
        })


def _cumulative_distance(xyz: np.ndarray) -> np.ndarray:
    """Cumulative travel distance along a trajectory."""
    d = np.linalg.norm(np.diff(xyz, axis=0, prepend=xyz[:1]), axis=1)
    return np.cumsum(d)


# ── Trajectory plots ────────────────────────────────────────────────────────

def plot_trajectory_2d(
    gt_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    *,
    with_scale: bool = True,
    title: str = "",
    pred_label: str = "Prediction",
    gt_label: str = "Ground Truth",
    figsize: tuple[float, float] = (5, 5),
    show_error_ribbon: bool = False,
) -> "tuple[Any, Any]":
    """Plot XY trajectory overlay (aligned pred vs GT).

    Returns ``(fig, ax)`` for further styling before ``save_figure``.
    """
    import matplotlib.pyplot as plt

    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz, axis=1)**2)))

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], color=PALETTE["gt"],
            linewidth=1.4, label=gt_label, zorder=3)
    ax.plot(pred_xyz[:, 0], pred_xyz[:, 1], color=PALETTE["pred"],
            linewidth=1.0, alpha=0.5, label=f"{pred_label} (raw)", zorder=1)
    ax.plot(aligned[:, 0], aligned[:, 1], color=PALETTE["aligned"],
            linewidth=1.2, label=f"{pred_label} (aligned)", zorder=2)

    if show_error_ribbon:
        err = np.linalg.norm(aligned - gt_xyz, axis=1)
        ax.scatter(aligned[:, 0], aligned[:, 1], c=err, cmap="hot",
                   s=2, zorder=4, alpha=0.6, edgecolors="none")
        plt.colorbar(ax.collections[0], ax=ax, label="error (m)", shrink=0.85)

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    suffix = f"  |  ATE RMSE = {rmse:.2f} m" if not title else ""
    ax.set_title(title + suffix)

    ax.legend(loc="upper right", framealpha=0.85, edgecolor="#cccccc")
    fig.tight_layout()
    return fig, ax


def plot_trajectory_3d(
    gt_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    *,
    with_scale: bool = True,
    title: str = "",
    figsize: tuple[float, float] = (7, 6),
) -> "tuple[Any, Any]":
    """3D trajectory comparison.

    Returns ``(fig, ax)`` for further styling.
    """
    import matplotlib.pyplot as plt

    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_xyz, axis=1)**2)))

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2],
            color=PALETTE["gt"], linewidth=1.4, label="GT")
    ax.plot(aligned[:, 0], aligned[:, 1], aligned[:, 2],
            color=PALETTE["aligned"], linewidth=1.2, label="Pred (aligned)")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.legend(loc="upper right")
    suffix = f"  |  ATE RMSE = {rmse:.2f} m" if not title else ""
    ax.set_title(title + suffix)
    fig.tight_layout()
    return fig, ax


# ── Error analysis plots ────────────────────────────────────────────────────

def plot_error_vs_distance(
    gt_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    *,
    with_scale: bool = True,
    title: str = "",
    figsize: tuple[float, float] = (5.5, 3.5),
    window_m: float = 50.0,
) -> "tuple[Any, Any]":
    """Position error vs cumulative travel distance (standard SLAM plot).

    Parameters
    ----------
    window_m :
        Sliding-window size in meters for the moving-average line.
    """
    import matplotlib.pyplot as plt

    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    dist = _cumulative_distance(gt_xyz)
    rmse = float(np.sqrt(np.mean(err**2)))

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(dist, err, color=PALETTE["error"], linewidth=0.6, alpha=0.7,
            label="per-frame error")

    # sliding window average
    if dist[-1] > window_m and len(dist) > 20:
        win_pts = max(5, int(window_m / (dist[-1] / len(dist))))
        kernel = np.ones(win_pts) / win_pts
        smoothed = np.convolve(err, kernel, mode="valid")
        d_smooth = dist[win_pts // 2 : win_pts // 2 + len(smoothed)]
        ax.plot(d_smooth, smoothed, color="black", linewidth=1.2,
                label=f"{window_m:.0f} m moving avg")

    ax.set_xlabel("Distance traveled (m)")
    ax.set_ylabel("Position error (m)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_title(title + f"  |  ATE RMSE = {rmse:.2f} m")
    ax.legend(loc="upper left", framealpha=0.85, edgecolor="#cccccc")
    fig.tight_layout()
    return fig, ax


def plot_error_vs_time(
    gt_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    *,
    times: np.ndarray | None = None,
    with_scale: bool = True,
    title: str = "",
    figsize: tuple[float, float] = (5.5, 3),
) -> "tuple[Any, Any]":
    """Position error vs time (or frame index).

    Parameters
    ----------
    times :
        Optional wall-clock timestamps (seconds). If None, frame index is used.
    """
    import matplotlib.pyplot as plt

    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))

    fig, ax = plt.subplots(figsize=figsize)
    if times is not None and times.shape[0] == err.shape[0]:
        t_plot = times - times[0]
        xlabel = "Time (s)"
    else:
        t_plot = np.arange(len(err))
        xlabel = "Frame index"

    ax.fill_between(t_plot, 0, err, color=PALETTE["error"], alpha=0.15)
    ax.plot(t_plot, err, color=PALETTE["error"], linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Position error (m)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_title(title + f"  |  ATE RMSE = {rmse:.2f} m")
    fig.tight_layout()
    return fig, ax


def plot_error_distribution(
    gt_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    *,
    with_scale: bool = True,
    title: str = "",
    figsize: tuple[float, float] = (5.5, 3),
    bins: int = 40,
) -> "tuple[Any, Any]":
    """Histogram + CDF of per-frame position errors."""
    import matplotlib.pyplot as plt

    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=with_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)

    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    ax1.hist(err, bins=bins, color=PALETTE["pred"], alpha=0.5, edgecolor="white",
             linewidth=0.3)
    ax1.set_xlabel("Position error (m)")
    ax1.set_ylabel("Count", color=PALETTE["pred"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["pred"])

    sorted_err = np.sort(err)
    cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    ax2.plot(sorted_err, cdf, color="black", linewidth=1.2)
    ax2.set_ylabel("CDF", color="black")

    # annotate percentiles
    for pct, ls in [(50, "--"), (90, "-."), (95, ":")]:
        v = float(np.percentile(err, pct))
        ax1.axvline(v, color="black", linestyle=ls, linewidth=0.8,
                    label=f"P{pct} = {v:.2f} m")
    ax1.legend(loc="upper right", framealpha=0.85, fontsize=7, edgecolor="#cccccc")

    ax1.set_title(title or "Error distribution")
    fig.tight_layout()
    return fig, ax1


# ── Method comparison plots ─────────────────────────────────────────────────

def plot_method_comparison_bar(
    results: list[dict[str, Any]],
    *,
    metric: str = "ate",
    title: str = "",
    figsize: tuple[float, float] = (8, 4),
    sort: bool = True,
) -> "tuple[Any, Any]":
    """Grouped bar chart: one group per sequence, one bar per method.

    Parameters
    ----------
    results :
        List of dicts with keys: ``method``, ``sequence``, ``ate`` (or `rpe_t`).
    metric :
        Which key to use as the bar height (``ate``, ``rpe_t``, ``rpe_r``).
    """
    import matplotlib.pyplot as plt

    if not results:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No results", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="grey")
        return fig, ax

    sequences = sorted(set(r["sequence"] for r in results))
    methods = sorted(set(r["method"] for r in results))
    if sort:
        # sort methods by average metric value
        def _avg(m: str) -> float:
            vals = [r[metric] for r in results
                    if r["method"] == m and r.get(metric) is not None]
            return float(np.mean(vals)) if vals else float("inf")
        methods = sorted(methods, key=_avg)

    n_seq = len(sequences)
    n_met = len(methods)
    x = np.arange(n_seq)
    width = 0.8 / n_met

    fig, ax = plt.subplots(figsize=figsize)
    for i, method in enumerate(methods):
        vals = []
        for seq in sequences:
            match = [r for r in results
                     if r["method"] == method and r["sequence"] == seq]
            vals.append(match[0][metric] if match else 0)
        offset = (i - (n_met - 1) / 2) * width
        color = METHOD_COLORS[i % len(METHOD_COLORS)]
        ours = any(r.get("ours") for r in results if r["method"] == method)
        hatch = "" if ours else "//"
        bar = ax.bar(x + offset, vals, width * 0.9, color=color,
                     edgecolor="white" if ours else "#555555",
                     linewidth=0.5, hatch=hatch, label=method)
        # value labels
        for xi, v in zip(x + offset, vals):
            if v > 0:
                ax.text(xi, v + max(vals) * 0.02, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Seq {s}" for s in sequences])
    ylabel = {"ate": "ATE RMSE (m)", "rpe_t": "RPE trans. (%)",
               "rpe_r": "RPE rot. (deg/100m)"}.get(metric, metric)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.85, edgecolor="#cccccc",
              ncol=min(2, n_met))
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    return fig, ax


# ── SOTA comparison plot ────────────────────────────────────────────────────

def plot_sota_comparison(
    sota_results: list[dict[str, Any]],
    our_results: list[dict[str, Any]],
    *,
    sequences: list[str] | None = None,
    metric: str = "ate",
    title: str = "",
    figsize: tuple[float, float] = (9, 5),
) -> "tuple[Any, Any]":
    """Comparison chart: our methods vs published SOTA, per sequence.

    Parameters
    ----------
    sota_results :
        Published results, same format as ``our_results``:
        ``[{method, sequence, ate/rpe_t/rpe_r}]``.
    our_results :
        Our experimental results.
    sequences :
        Which sequences to include (default: all present).
    """
    import matplotlib.pyplot as plt

    all_results = sota_results + our_results
    if sequences is None:
        sequences = sorted(set(r["sequence"] for r in all_results))

    methods = sorted(set(r["method"] for r in all_results))
    ours_names = set(r["method"] for r in our_results)

    # sort: SOTA first, ours last
    def _sort_key(m: str) -> tuple[int, str]:
        return (1 if m in ours_names else 0, m.lower())
    methods = sorted(methods, key=_sort_key)

    n_seq = len(sequences)
    n_met = len(methods)
    x = np.arange(n_seq)
    width = 0.8 / n_met

    fig, ax = plt.subplots(figsize=figsize)
    for i, method in enumerate(methods):
        vals = []
        for seq in sequences:
            match = [r for r in all_results
                     if r["method"] == method and r["sequence"] == seq]
            vals.append(match[0].get(metric) if match else 0)

        offset = (i - (n_met - 1) / 2) * width
        is_ours = method in ours_names
        color = PALETTE["bar_ours"] if is_ours else METHOD_COLORS[i % len(METHOD_COLORS)]
        edge = "black" if is_ours else "none"
        lw = 1.0 if is_ours else 0
        bar = ax.bar(x + offset, vals, width * 0.88, color=color,
                     edgecolor=edge, linewidth=lw, label=method)
        for xi, v in zip(x + offset, vals):
            if v and v > 0:
                ax.text(xi, v + max(vals)*0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=5.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Seq {s}" for s in sequences])
    ylabel = {"ate": "ATE RMSE (m)", "rpe_t": "RPE trans. (%)",
               "rpe_r": "RPE Rot. (deg/100m)"}.get(metric, metric)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left", framealpha=0.85, edgecolor="#cccccc",
              fontsize=7, ncol=2)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    return fig, ax


# ── Multi-method trajectory overlay ─────────────────────────────────────────

def plot_multi_trajectory_2d(
    gt_xyz: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    title: str = "",
    figsize: tuple[float, float] = (7, 6),
    with_scale: bool = True,
) -> "tuple[Any, Any]":
    """Overlay GT with multiple aligned predictions in one XY plot.

    Parameters
    ----------
    predictions :
        ``{method_name: pred_xyz}`` dict.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], color=PALETTE["gt"],
            linewidth=1.6, label="GT", zorder=10)

    for i, (name, pred) in enumerate(predictions.items()):
        n = min(pred.shape[0], gt_xyz.shape[0])
        pred_n, gt_n = pred[:n], gt_xyz[:n]
        s, r, t = umeyama_sim3(pred_n, gt_n, with_scale=with_scale)
        aligned = apply_sim3(pred_n, s, r, t)
        rmse = float(np.sqrt(np.mean(np.linalg.norm(aligned - gt_n, axis=1)**2)))
        color = METHOD_COLORS[i % len(METHOD_COLORS)]
        ax.plot(aligned[:, 0], aligned[:, 1], color=color, linewidth=1.0,
                label=f"{name} (RMSE {rmse:.2f} m)")

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title or "Trajectory comparison")
    ax.legend(loc="upper right", framealpha=0.85, edgecolor="#cccccc", fontsize=7)
    fig.tight_layout()
    return fig, ax


# ── Scale analysis ──────────────────────────────────────────────────────────

def plot_scale_analysis(
    gt_xyz: np.ndarray,
    pred_xyz: np.ndarray,
    *,
    title: str = "",
    figsize: tuple[float, float] = (8, 4),
    window_frames: int = 30,
) -> "tuple[Any, Any]":
    """Two-panel: (left) cumulative scale over window, (right) trajectory w/ scale.

    Useful for diagnosing monocular scale drift.
    """
    import matplotlib.pyplot as plt

    s_global, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=True)
    aligned = apply_sim3(pred_xyz, s_global, r, t)

    # per-window scale
    n = pred_xyz.shape[0]
    scales, centers = [], []
    for i in range(0, n - window_frames, max(1, window_frames // 3)):
        j = min(i + window_frames, n)
        s_loc, _, _ = umeyama_sim3(pred_xyz[i:j], gt_xyz[i:j], with_scale=True)
        scales.append(s_loc)
        centers.append((i + j) / 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax1.axhline(s_global, color=PALETTE["aligned"], linewidth=0.8,
                linestyle="--", alpha=0.6, label=f"global scale = {s_global:.3f}")
    ax1.plot(centers, scales, color=PALETTE["pred"], linewidth=1.0,
             marker="o", markersize=2)
    ax1.set_xlabel("Frame index")
    ax1.set_ylabel("Scale factor")
    ax1.set_title("Local scale vs frame")
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3, linestyle="--")

    ax2.plot(gt_xyz[:, 0], gt_xyz[:, 1], color=PALETTE["gt"],
             linewidth=1.4, label="GT")
    ax2.plot(aligned[:, 0], aligned[:, 1], color=PALETTE["aligned"],
             linewidth=1.2, linestyle="--", label=f"Aligned (s={s_global:.3f})")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_title("Trajectory after Sim(3) alignment")
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3, linestyle="--")

    fig.suptitle(title) if title else None
    fig.tight_layout()
    return fig, ax1


# ── SOTA comparison heatmap ─────────────────────────────────────────────────

def plot_sota_heatmap(
    results: list[dict[str, Any]],
    *,
    metric: str = "ate",
    title: str = "",
    figsize: tuple[float, float] = (9, 5),
    annotate: bool = True,
    ours_methods: set[str] | None = None,
) -> "tuple[Any, Any]":
    """Heatmap of methods x sequences.

    Parameters
    ----------
    results :
        ``[{method, sequence, ate/rpe_t}]``.
    annotate :
        Print the value inside each cell.
    ours_methods :
        Set of method names to highlight as ours.
    """
    import matplotlib.pyplot as plt

    methods = sorted(set(r["method"] for r in results))
    sequences = sorted(set(r["sequence"] for r in results))

    # build matrix
    data = np.full((len(methods), len(sequences)), np.nan)
    for ri, method in enumerate(methods):
        for ci, seq in enumerate(sequences):
            match = [r for r in results if r["method"] == method and r["sequence"] == seq]
            if match:
                data[ri, ci] = match[0].get(metric, np.nan)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", alpha=0.9)

    # ticks
    ax.set_xticks(range(len(sequences)))
    ax.set_xticklabels(sequences)
    ax.set_yticks(range(len(methods)))

    ylabels = []
    for m in methods:
        marker = " ★" if ours_methods and m in ours_methods else ""
        ylabels.append(m + marker)
    ax.set_yticklabels(ylabels)

    if annotate:
        for ri in range(len(methods)):
            for ci in range(len(sequences)):
                v = data[ri, ci]
                if not np.isnan(v):
                    text_color = "white" if v > np.nanmax(data) * 0.6 else "black"
                    ax.text(ci, ri, f"{v:.2f}", ha="center", va="center",
                            fontsize=8, color=text_color, weight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label({"ate": "ATE RMSE (m)", "rpe_t": "RPE trans. (%)",
                    "rpe_r": "RPE rot. (deg/100m)"}.get(metric, metric),
                   fontsize=9)
    ax.set_title(title or f"{metric.upper()} comparison")
    fig.tight_layout()
    return fig, ax


# ── Helpers ─────────────────────────────────────────────────────────────────

def save_figure(fig: Any, path: str | Path, **kwargs: Any) -> Path:
    """Save a matplotlib figure, creating parent directories as needed.

    Extra kwargs are forwarded to ``fig.savefig``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = {"dpi": 300, "bbox_inches": "tight", "pad_inches": 0.02}
    defaults.update(kwargs)
    fig.savefig(path, **defaults)
    return path


def close_figure(fig: Any) -> None:
    """Close a matplotlib figure to free memory."""
    import matplotlib.pyplot as plt
    plt.close(fig)
