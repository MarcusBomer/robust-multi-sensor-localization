"""CLI: run ATE evaluation between a prediction file and KITTI ground truth."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from msloc.baselines import BASELINES
from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.estimator import SequencePaths
from msloc.io.poses import load_kitti_poses_txt, load_positions_autodetect, save_kitti_poses_txt, translation_vectors
from msloc.metrics.ate import ate_rmse
from msloc.metrics.rpe import rpe_kitti


def _build_sequence_paths(cfg: dict[str, Any], data_root: Path) -> SequencePaths:
    seq = cfg.get("sequence", {})
    seq_dir_name = seq.get("dir", seq.get("id", "."))
    seq_dir = resolve_path(data_root, str(seq_dir_name))
    gt_rel = cfg.get("ground_truth")
    if not gt_rel:
        msg = "Config must set `ground_truth` path pattern."
        raise ValueError(msg)
    raw = cfg.get("raw_data") or {}
    sync = raw.get("sync_dir")
    return SequencePaths(
        data_root=data_root,
        sequence_dir=seq_dir,
        calib=resolve_path(data_root, str(seq["calib"])),
        times=resolve_path(data_root, str(seq["times"])),
        ground_truth=resolve_path(data_root, str(gt_rel)),
        image_left_glob=seq.get("image_left_glob"),
        image_right_glob=seq.get("image_right_glob"),
        raw_sync_dir=resolve_path(data_root, str(sync)) if sync else None,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate trajectory vs KITTI-format ground truth.")
    p.add_argument("--config", type=Path, required=True, help="YAML config (see configs/).")
    p.add_argument("--pred", type=Path, default=None, help="Prediction trajectory (KITTI 12-col or TUM 8-col).")
    p.add_argument(
        "--baseline",
        choices=sorted(BASELINES.keys()),
        default=None,
        help="Generate a trivial trajectory instead of --pred.",
    )
    p.add_argument(
        "--pred-format",
        choices=["auto", "kitti", "tum"],
        default="auto",
        help="Trajectory format for --pred (ignored for baselines saving KITTI).",
    )
    p.add_argument(
        "--no-scale",
        action="store_true",
        help="Use SE(3) alignment (scale fixed to 1) on positions.",
    )
    p.add_argument(
        "--trim-to-min",
        action="store_true",
        help="If lengths differ, evaluate on the first min(N_pred, N_gt) poses.",
    )
    p.add_argument(
        "--save-pred",
        type=Path,
        default=None,
        help="When using --baseline, optionally save KITTI poses here.",
    )
    args = p.parse_args(argv)

    cfg_path = args.config.resolve()
    cfg = load_yaml_config(cfg_path)
    data_root = resolve_data_root(cfg, cfg_path)
    paths = _build_sequence_paths(cfg, data_root)

    if not paths.ground_truth.is_file():
        print(f"[msloc] ERROR: ground truth missing: {paths.ground_truth}", file=sys.stderr)
        return 2

    gt_pos = translation_vectors(load_kitti_poses_txt(paths.ground_truth))

    if args.baseline is None and args.pred is None:
        args.baseline = "identity"

    pred_poses34: np.ndarray | None = None  # full (N,3,4) for RPE

    if args.baseline:
        est = BASELINES[args.baseline]
        pred_pose = est.run(paths, cfg)
        out_path = args.save_pred
        if out_path is None:
            out_default = (cfg.get("output") or {}).get("pred_txt")
            if out_default:
                out_path = resolve_path(data_root, str(out_default))
        if out_path is not None:
            save_kitti_poses_txt(out_path, pred_pose)
        pred_pos = translation_vectors(pred_pose)
        pred_poses34 = pred_pose
    elif args.pred is not None:
        pred_pos = load_positions_autodetect(args.pred, fmt=args.pred_format)
        try:
            pred_poses34 = load_kitti_poses_txt(args.pred)
        except Exception:
            pred_poses34 = None
    else:
        p.error("Unreachable: no prediction source.")

    if pred_pos.shape[0] != gt_pos.shape[0]:
        msg = f"Length mismatch: pred={pred_pos.shape[0]} gt={gt_pos.shape[0]}."
        if not args.trim_to_min:
            print(f"[msloc] ERROR: {msg} Pass --trim-to-min to compare overlapping prefix.", file=sys.stderr)
            return 3
        n = min(pred_pos.shape[0], gt_pos.shape[0])
        print(f"[msloc] WARNING: {msg} Trimming to N={n}.")
        pred_pos = pred_pos[:n]
        gt_pos = gt_pos[:n]

    rmse, info = ate_rmse(pred_pos, gt_pos, with_scale=not args.no_scale)
    print(f"[msloc] data_root = {data_root}")
    print(f"[msloc] sequence  = {paths.sequence_dir}")
    print(f"[msloc] ATE RMSE  = {rmse:.6f} (meters)" if rmse < 1e3 else f"[msloc] ATE RMSE  = {rmse:.3e}")
    for k in ("ate_mean", "ate_max", "alignment_scale"):
        print(f"[msloc] {k:16s} = {info[k]:.6f}")

    # RPE (requires full pose matrices)
    if pred_poses34 is not None:
        gt_poses34 = load_kitti_poses_txt(paths.ground_truth)
        n_rpe = min(pred_poses34.shape[0], gt_poses34.shape[0])
        rpe_res = rpe_kitti(pred_poses34[:n_rpe], gt_poses34[:n_rpe])
        print(f"[msloc] RPE trans  = {rpe_res['rpe_t']:.4f}%")
        print(f"[msloc] RPE rot    = {rpe_res['rpe_r']:.4f} deg/100m")
        for d_str, v in sorted(rpe_res.get("per_distance", {}).items(), key=lambda x: int(x[0])):
            print(f"[msloc]   {d_str}m: t={v['t']:.4f}%  r={v['r']:.4f}deg/100m  ({v['n_pairs']} pairs)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
