"""Plot predicted vs ground-truth trajectories (2D + error vs time or frame index)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from msloc.io.poses import load_kitti_poses_txt, load_tum_positions, translation_vectors
from msloc.io.timestamps import load_kitti_times
from msloc.metrics.alignment import apply_sim3, umeyama_sim3


def _load_xyz(path: Path, fmt: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(xyz, stamps_or_none)``."""
    if fmt not in {"auto", "kitti", "tum"}:
        msg = f"Unknown format {fmt!r}."
        raise ValueError(msg)
    text = path.read_text(encoding="utf-8").splitlines()
    lines = [ln.strip() for ln in text if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        msg = f"No data in {path}."
        raise ValueError(msg)
    ntok = len(lines[0].replace(",", " ").split())
    if fmt == "auto":
        use = "tum" if ntok == 8 else "kitti"
    else:
        use = fmt
    if use == "tum":
        stamps, xyz = load_tum_positions(path)
        return xyz, stamps
    poses = load_kitti_poses_txt(path)
    return translation_vectors(poses), None


def main(argv: list[str] | None = None) -> int:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "[msloc] matplotlib required for plotting. pip install -e '.[vo]'",
            file=sys.stderr,
        )
        return 2

    p = argparse.ArgumentParser(description="Plot trajectory (XY) and ATE-style errors.")
    p.add_argument("--pred", type=Path, required=True, help="Prediction KITTI or TUM trajectory.")
    p.add_argument("--gt", type=Path, required=True, help="Ground truth trajectory (KITTI 12-col).")
    p.add_argument("--out", type=Path, required=True, help="Output PNG path.")
    p.add_argument("--format", choices=["auto", "kitti", "tum"], default="auto", help="Prediction format.")
    p.add_argument(
        "--times",
        type=Path,
        default=None,
        help="Optional KITTI times.txt for error vs wall-clock offset when pred is KITTI.",
    )
    p.add_argument(
        "--no-scale",
        action="store_true",
        help="Umeyama alignment with scale fixed to 1.",
    )
    p.add_argument(
        "--trim-to-min",
        action="store_true",
        help="Use first min(N_pred, N_gt) samples if lengths differ.",
    )
    args = p.parse_args(argv)

    pred_xyz, pred_stamps = _load_xyz(args.pred.resolve(), args.format)
    gt_xyz, _ = _load_xyz(args.gt.resolve(), "kitti")

    if pred_xyz.shape[0] != gt_xyz.shape[0]:
        if not args.trim_to_min:
            print(
                f"[msloc] ERROR: length pred={pred_xyz.shape[0]} gt={gt_xyz.shape[0]}; "
                "use --trim-to-min.",
                file=sys.stderr,
            )
            return 3
        n = min(pred_xyz.shape[0], gt_xyz.shape[0])
        pred_xyz = pred_xyz[:n]
        gt_xyz = gt_xyz[:n]
        if pred_stamps is not None:
            pred_stamps = pred_stamps[:n]

    if pred_stamps is None and args.times is not None and args.times.is_file():
        times_full = load_kitti_times(args.times)
        if times_full.shape[0] >= pred_xyz.shape[0]:
            pred_stamps = times_full[: pred_xyz.shape[0]]

    s, r, t = umeyama_sim3(pred_xyz, gt_xyz, with_scale=not args.no_scale)
    aligned = apply_sim3(pred_xyz, s, r, t)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 5))

    ax0.plot(gt_xyz[:, 0], gt_xyz[:, 1], label="GT", color="black", linewidth=1.2)
    ax0.plot(aligned[:, 0], aligned[:, 1], label="Pred (aligned)", color="C0", linewidth=1.0)
    ax0.set_aspect("equal", adjustable="datalim")
    ax0.grid(True, alpha=0.3)
    ax0.set_xlabel("x (m)")
    ax0.set_ylabel("y (m)")
    ax0.set_title(f"XY trajectory (ATE RMSE ≈ {rmse:.2f} m)")
    ax0.legend(loc="best")

    if pred_stamps is not None:
        t_rel = pred_stamps - pred_stamps[0]
        ax1.plot(t_rel, err, color="C3", linewidth=1.0)
        ax1.set_xlabel("time (s)")
    else:
        ax1.plot(np.arange(len(err)), err, color="C3", linewidth=1.0)
        ax1.set_xlabel("frame index")
    ax1.set_ylabel("position error (m)")
    ax1.set_title("Error after Umeyama alignment")
    ax1.grid(True, alpha=0.3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"[msloc] saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
