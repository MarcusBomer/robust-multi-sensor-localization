#!/usr/bin/env python3
"""Re-run ablation with lever-arm fix, voxel downsampling, and outlier rejection."""
from __future__ import annotations
import json, time, numpy as np
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent

from msloc.config import load_yaml_config, resolve_data_root
from msloc.estimator import SequencePaths
from msloc.io.poses import load_kitti_poses_txt, translation_vectors
from msloc.metrics.ate import ate_rmse
from msloc.metrics.rpe import rpe_kitti
from msloc.imu_lidar.lio import run_imu_lidar_odometry
from msloc.imu_lidar import oxts as oxts_mod
from msloc.imu_lidar import mlp as mlp_mod
from msloc.baselines import BASELINES

from collections import namedtuple
OP = namedtuple('OP',
    'lat lon alt roll pitch yaw vf vl vu wf wl wu ax ay az af al au')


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
    pos = translation_vectors(p); gpos = translation_vectors(g)
    rmse, info = ate_rmse(pos, gpos, with_scale=True)
    rpe = rpe_kitti(p, g)
    dist = float(np.sum(np.linalg.norm(np.diff(gpos, axis=0), axis=1)))
    return {"n": n, "dist_m": round(dist), "ate": round(rmse, 4),
            "scale": round(info["alignment_scale"], 4),
            "rpe_t": round(rpe["rpe_t"], 4), "rpe_r": round(rpe["rpe_r"], 4)}


def load_oxts_cache(seq_id: str):
    data = np.load(REPO / "outputs" / "cache" / f"{seq_id}_oxts.npz")
    ts = data["timestamps"]
    pk = data["packets"]
    packets = [OP(*row) for row in pk]
    return ts, packets


all_results = []

for seq_id, cfg_file in [("00", "configs/kitti_00_imu_lidar.yaml"),
                           ("05", "configs/kitti_05_imu_lidar.yaml"),
                           ("07", "configs/kitti_07_imu_lidar.yaml")]:
    cfg_path = REPO / cfg_file
    cfg = load_yaml_config(cfg_path)
    paths = resolve(cfg, cfg_path)
    gt = load_kitti_poses_txt(paths.ground_truth)

    ts_cached, packets_cached = load_oxts_cache(seq_id)

    def patched_timestamps(_):
        return ts_cached
    def patched_sequence(_):
        return ts_cached, packets_cached

    print(f"\n{'='*60}\nSeq {seq_id}: {gt.shape[0]} frames\n{'='*60}")

    # --- [1] Sensor decomposition ---
    print("\n[1] Sensor decomposition")
    for method, kw in [("imu_only", {"use_imu_only": True}),
                        ("imu_lidar_icp", {}),
                        ("imu_lidar_analytical", {"use_analytical_fusion": True})]:
        with (patch.object(oxts_mod, "load_oxts_timestamps_seconds", patched_timestamps),
              patch.object(oxts_mod, "load_oxts_sequence", patched_sequence)):
            t0 = time.time()
            pred = run_imu_lidar_odometry(
                sync_dir=paths.raw_sync_dir, calib_path=paths.calib,
                num_frames=gt.shape[0], cfg=cfg, **kw)
        r = eval_pose(pred, gt)
        r.update(method=method, seq=seq_id, experiment="sensor_decomp",
                 time_s=round(time.time()-t0, 1))
        all_results.append(r)
        star = "★" if "analytical" in method else " "
        print(f"  {star} {method:<25s} ATE={r['ate']:.4f}m  RPE_t={r['rpe_t']:.2f}%  "
              f"RPE_r={r['rpe_r']:.2f}  scale={r['scale']:.4f}  {r['time_s']:.0f}s")

    # --- [2] Multi-seed (3 seeds) ---
    print("\n[2] Multi-seed stability")
    for method, kw in [("imu_lidar_icp", {}),
                        ("imu_lidar_analytical", {"use_analytical_fusion": True})]:
        ates, rpes_t, rpes_r = [], [], []
        for seed in [0, 42, 123]:
            scfg = dict(cfg)
            scfg["imu_lidar"] = dict(cfg.get("imu_lidar", {}))
            scfg["imu_lidar"]["seed"] = seed
            with (patch.object(oxts_mod, "load_oxts_timestamps_seconds", patched_timestamps),
                  patch.object(oxts_mod, "load_oxts_sequence", patched_sequence)):
                pred = run_imu_lidar_odometry(
                    sync_dir=paths.raw_sync_dir, calib_path=paths.calib,
                    num_frames=gt.shape[0], cfg=scfg, **kw)
            r = eval_pose(pred, gt)
            ates.append(r["ate"]); rpes_t.append(r["rpe_t"]); rpes_r.append(r["rpe_r"])
        all_results.append({
            "method": method, "seq": seq_id, "experiment": "multi_seed",
            "ate_mean": round(float(np.mean(ates)), 4),
            "ate_std": round(float(np.std(ates)), 4),
            "rpe_t_mean": round(float(np.mean(rpes_t)), 4),
            "rpe_t_std": round(float(np.std(rpes_t)), 4),
            "rpe_r_mean": round(float(np.mean(rpes_r)), 4),
            "rpe_r_std": round(float(np.std(rpes_r)), 4),
        })
        print(f"  {method:<25s} ATE={np.mean(ates):.4f}±{np.std(ates):.4f}m  "
              f"RPE_t={np.mean(rpes_t):.2f}±{np.std(rpes_t):.2f}%  "
              f"RPE_r={np.mean(rpes_r):.2f}±{np.std(rpes_r):.2f}")

    # --- [3] Threshold sensitivity ---
    print("\n[3] Threshold sensitivity")
    _orig_alpha = mlp_mod.analytical_fusion_alpha
    for low, high in [(0.05, 0.3), (0.05, 0.5), (0.10, 0.3), (0.10, 0.5),
                       (0.10, 0.8), (0.10, 1.5), (0.20, 0.5), (0.30, 1.5), (0.50, 2.0)]:
        mlp_mod.analytical_fusion_alpha = lambda r, lo=low, hi=high, **kw: _orig_alpha(r, rmse_low=lo, rmse_high=hi, **kw)
        with (patch.object(oxts_mod, "load_oxts_timestamps_seconds", patched_timestamps),
              patch.object(oxts_mod, "load_oxts_sequence", patched_sequence)):
            t0 = time.time()
            pred = run_imu_lidar_odometry(
                sync_dir=paths.raw_sync_dir, calib_path=paths.calib,
                num_frames=gt.shape[0], cfg=cfg, use_analytical_fusion=True)
        mlp_mod.analytical_fusion_alpha = _orig_alpha
        r = eval_pose(pred, gt)
        r.update(method="analytical", seq=seq_id, experiment="threshold",
                 rmse_low=low, rmse_high=high, time_s=round(time.time()-t0, 1))
        all_results.append(r)
        print(f"  low={low:.2f} high={high:.2f}  ATE={r['ate']:.4f}m  RPE_t={r['rpe_t']:.2f}%")

    # --- [4] Point density ---
    print("\n[4] Point density (voxel grid, vary voxel size)")
    for vs in [0.3, 0.5, 0.8, 1.0]:
        scfg = dict(cfg)
        scfg["imu_lidar"] = dict(cfg.get("imu_lidar", {}))
        scfg["imu_lidar"]["voxel_size_m"] = vs
        scfg["imu_lidar"].pop("max_points_per_cloud", None)
        with (patch.object(oxts_mod, "load_oxts_timestamps_seconds", patched_timestamps),
              patch.object(oxts_mod, "load_oxts_sequence", patched_sequence)):
            t0 = time.time()
            pred = run_imu_lidar_odometry(
                sync_dir=paths.raw_sync_dir, calib_path=paths.calib,
                num_frames=gt.shape[0], cfg=scfg, use_analytical_fusion=True)
        r = eval_pose(pred, gt)
        r.update(method="analytical", seq=seq_id, experiment="density",
                 voxel_size=vs, time_s=round(time.time()-t0, 1))
        all_results.append(r)
        print(f"  voxel={vs:.1f}m  ATE={r['ate']:.4f}m  RPE_t={r['rpe_t']:.2f}%  {r['time_s']:.0f}s")

    # --- [5] ICP iterations ---
    print("\n[5] ICP iterations")
    for iters in [2, 4, 8, 16]:
        scfg = dict(cfg)
        scfg["imu_lidar"] = dict(cfg.get("imu_lidar", {}))
        scfg["imu_lidar"]["icp_iterations"] = iters
        with (patch.object(oxts_mod, "load_oxts_timestamps_seconds", patched_timestamps),
              patch.object(oxts_mod, "load_oxts_sequence", patched_sequence)):
            t0 = time.time()
            pred = run_imu_lidar_odometry(
                sync_dir=paths.raw_sync_dir, calib_path=paths.calib,
                num_frames=gt.shape[0], cfg=scfg, use_analytical_fusion=True)
        r = eval_pose(pred, gt)
        r.update(method="analytical", seq=seq_id, experiment="iterations",
                 icp_iters=iters, time_s=round(time.time()-t0, 1))
        all_results.append(r)
        print(f"  {iters:2d} iters  ATE={r['ate']:.4f}m  RPE_t={r['rpe_t']:.2f}%  {r['time_s']:.0f}s")

# Save
out = REPO / "outputs" / "ablation_results_v2.json"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n{'='*60}\nSaved {len(all_results)} results to {out}")
