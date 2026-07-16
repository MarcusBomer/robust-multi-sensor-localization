#!/usr/bin/env python3
"""YOLO ablation: stereo VO with/without YOLO dynamic object filtering."""
import os, sys, time, numpy as np
from pathlib import Path

# Must be set before any torch import (ultralytics triggers it)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["YOLO_VERBOSE"] = "0"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root
from msloc.estimator import SequencePaths
from msloc.io.poses import load_kitti_poses_txt, translation_vectors, save_kitti_poses_txt
from msloc.metrics.ate import ate_rmse
from msloc.metrics.rpe import rpe_kitti
from msloc.baselines import BASELINES

N_FRAMES = 200  # enough for meaningful comparison, not too slow


def resolve(cfg, cfg_path):
    dr = resolve_data_root(cfg, cfg_path)
    s = cfg.get("sequence", {})
    d = s.get("dir", s.get("id", "."))
    raw = cfg.get("raw_data") or {}
    sync = raw.get("sync_dir")
    return SequencePaths(
        data_root=dr, sequence_dir=dr / d,
        calib=dr / str(s["calib"]), times=dr / str(s["times"]),
        ground_truth=dr / str(cfg["ground_truth"]),
        image_left_glob=s.get("image_left_glob"),
        image_right_glob=s.get("image_right_glob"),
        raw_sync_dir=dr / str(sync) if sync else None,
    )


def eval_pose(pred, gt):
    n = min(pred.shape[0], gt.shape[0])
    p, g = pred[:n], gt[:n]
    pos = translation_vectors(p)
    gpos = translation_vectors(g)
    rmse, info = ate_rmse(pos, gpos, with_scale=True)
    rpe = rpe_kitti(p, g)
    dist = float(np.sum(np.linalg.norm(np.diff(gpos, axis=0), axis=1)))
    return {"n": n, "dist_m": round(dist), "ate": round(rmse, 4),
            "scale": round(info["alignment_scale"], 4),
            "rpe_t": round(rpe["rpe_t"], 4), "rpe_r": round(rpe["rpe_r"], 4)}


for seq_id in ["00", "05", "07"]:
    cfg_file = REPO / "configs" / f"kitti_{seq_id}.yaml"
    cfg = load_yaml_config(cfg_file)
    paths = resolve(cfg, cfg_file)
    gt = load_kitti_poses_txt(paths.ground_truth)
    print(f"\n{'='*60}\nSeq {seq_id}: {gt.shape[0]} frames (using first {N_FRAMES})\n{'='*60}",
          flush=True)

    for bl_name in ["stereo_vo_orb", "stereo_vo_orb_yolo"]:
        # Inject frame limit into config
        if "vo" not in cfg:
            cfg["vo"] = {}
        cfg["vo"]["max_frames"] = N_FRAMES

        est = BASELINES[bl_name]
        yolo_label = "YOLO" if "yolo" in bl_name else "no-YOLO"
        print(f"\n  [{yolo_label}] Running {bl_name}...", flush=True)
        t0 = time.time()
        try:
            pred = est.run(paths, cfg)
        except Exception as e:
            print(f"  FAIL: {e}", flush=True)
            import traceback
            traceback.print_exc()
            continue
        elapsed = time.time() - t0
        r = eval_pose(pred, gt)
        print(f"  [{yolo_label}] ATE={r['ate']:.4f}m  scale={r['scale']:.4f}  "
              f"RPE_t={r['rpe_t']:.2f}%  RPE_r={r['rpe_r']:.2f}  "
              f"n={r['n']}  time={elapsed:.0f}s", flush=True)

        out_path = REPO / "outputs" / f"stereo_vo_{seq_id}_{yolo_label.lower()}.txt"
        save_kitti_poses_txt(out_path, pred)
        print(f"  Saved to {out_path}", flush=True)

print("\nDone.")
