"""Train the TinyFusionMLP on KITTI sequences with ground-truth supervision.

Usage::

    python -m msloc.imu_lidar.train_fusion \\
        --config configs/kitti_07_imu_lidar.yaml \\
        --out trained_mlp.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.downsample import random_downsample
from msloc.imu_lidar.icp import icp_point_to_point
from msloc.imu_lidar.mlp import (
    TinyFusionMLP,
    collect_training_samples,
    default_fusion_mlp,
    fusion_features,
    train_fusion_mlp,
)
from msloc.imu_lidar.oxts import OxtsPacket, load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.imu_lidar.velodyne import load_velodyne_bin
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt

_DEFAULT_IMU_TO_VELO_TX = 0.81
_DEFAULT_IMU_TO_VELO_TY = 0.32
_DEFAULT_IMU_TO_VELO_TZ = 1.73


def _load_T_imu_velo(cfg: dict[str, Any] | None) -> np.ndarray:
    sec = cfg.get("imu_lidar", {}) if cfg else {}
    tx = float(sec.get("imu_to_velo_tx", _DEFAULT_IMU_TO_VELO_TX))
    ty = float(sec.get("imu_to_velo_ty", _DEFAULT_IMU_TO_VELO_TY))
    tz = float(sec.get("imu_to_velo_tz", _DEFAULT_IMU_TO_VELO_TZ))
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = tx
    T[1, 3] = ty
    T[2, 3] = tz
    return T


def _adjoint(T_rel: np.ndarray, T_ab: np.ndarray) -> np.ndarray:
    return T_ab @ T_rel @ np.linalg.inv(T_ab)


def _collect_lio_samples(
    sync_dir: Path,
    calib_path: Path,
    gt_path: Path,
    num_frames: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run LIO pipeline, returning per-frame deltas (all in IMU frame) and fusion features.

    All returned deltas are in the IMU/vehicle FLU frame so they can be directly
    compared for supervised training.
    """
    sec = cfg.get("imu_lidar") or {}
    max_pts = int(sec.get("max_points_per_cloud", 4096))
    icp_iters = int(sec.get("icp_iterations", 8))
    z_clip = float(sec.get("z_clip_m", 2.5))

    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib)               # Velodyne → Camera
    T_CV = np.linalg.inv(T_VC)                   # Camera → Velodyne
    T_IV = _load_T_imu_velo(cfg)                 # IMU → Velodyne
    T_VI = np.linalg.inv(T_IV)                   # Velodyne → IMU
    T_IC = T_IV @ T_CV                           # Camera → IMU
    T_CI = np.linalg.inv(T_IC)                   # IMU → Camera

    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))
    _, ox_packets = load_oxts_sequence(sync_dir)
    t_series = load_oxts_timestamps_seconds(sync_dir)

    cfg_cap = sec.get("max_frames")
    if cfg_cap is not None:
        num_frames = min(num_frames, int(cfg_cap))
    n_avail = min(len(bins), len(ox_packets), t_series.shape[0], num_frames)

    # Load GT poses and convert to IMU frame
    gt_poses = load_kitti_poses_txt(gt_path)
    T_WI_gt: list[np.ndarray] = []
    for pose in gt_poses[:n_avail]:
        T_WC = np.eye(4, dtype=np.float64)
        T_WC[:3, :] = pose
        T_WI_gt.append(T_WC @ T_CI)

    def scan_xyz(path: Path) -> np.ndarray:
        pts4 = load_velodyne_bin(path)
        xyz = pts4[:, :3].astype(np.float64)
        if z_clip > 0:
            xyz = xyz[np.abs(xyz[:, 2]) < z_clip]
        return random_downsample(xyz, max_pts, rng=rng)

    t_imu_list: list[np.ndarray] = []
    t_icp_list: list[np.ndarray] = []
    t_gt_list: list[np.ndarray] = []
    feats_list: list[np.ndarray] = []

    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])

        # IMU delta in IMU frame
        r_delta_imu, t_imu = _imu_delta_vel_frame(ox0, dt)

        # ICP in Velodyne frame (use IMU delta as initial guess, converted to Velo frame)
        T_rel_imu_init = np.eye(4, dtype=np.float64)
        T_rel_imu_init[:3, :3] = r_delta_imu
        T_rel_imu_init[:3, 3] = t_imu
        T_rel_velo_init = _adjoint(T_rel_imu_init, T_IV)

        src = scan_xyz(bins[i + 1])
        tgt = scan_xyz(bins[i])
        R_icp_v, t_icp_v, rmse = icp_point_to_point(
            src, tgt,
            R_init=T_rel_velo_init[:3, :3],
            t_init=T_rel_velo_init[:3, 3],
            max_iterations=icp_iters,
        )

        # Convert ICP result to IMU frame
        T_rel_icp_velo = np.eye(4, dtype=np.float64)
        T_rel_icp_velo[:3, :3] = R_icp_v
        T_rel_icp_velo[:3, 3] = t_icp_v
        T_rel_icp_imu = _adjoint(T_rel_icp_velo, T_VI)
        R_icp_i = T_rel_icp_imu[:3, :3]
        t_icp_i = T_rel_icp_imu[:3, 3]

        # GT delta in IMU frame: T_rel = inv(T_WI[i]) @ T_WI[i+1]
        T_rel_gt = np.linalg.inv(T_WI_gt[i]) @ T_WI_gt[i + 1]
        t_gt = T_rel_gt[:3, 3]

        t_imu_list.append(t_imu.copy())
        t_icp_list.append(t_icp_i.copy())
        t_gt_list.append(t_gt)

        feats = fusion_features(
            t_imu=t_imu,
            t_icp=t_icp_i,
            icp_rmse=rmse,
            gyro_norm=float(np.linalg.norm([ox0.wf, ox0.wl, ox0.wu])),
            vel_norm=float(np.linalg.norm([ox0.vf, ox0.vl, ox0.vu])),
            dt=dt,
        )
        feats_list.append(feats)

    return t_imu_list, t_icp_list, t_gt_list, feats_list


def _imu_delta_vel_frame(ox: OxtsPacket, dt: float) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 1e-9:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    w = np.asarray([ox.wf, ox.wl, ox.wu], dtype=np.float64)
    v = np.asarray([ox.vf, ox.vl, ox.vu], dtype=np.float64)
    r_delta = rotvec_to_matrix(w * dt)
    return r_delta, v * dt


def save_mlp_npz(mlp: TinyFusionMLP, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, w1=mlp.w1, b1=mlp.b1, w2=mlp.w2, b2=np.asarray(mlp.b2))


def load_mlp_npz(path: Path) -> TinyFusionMLP:
    data = np.load(path)
    return TinyFusionMLP(
        w1=data["w1"],
        b1=data["b1"],
        w2=data["w2"],
        b2=float(data["b2"].item()),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train TinyFusionMLP for LiDAR-IMU fusion.")
    p.add_argument("--config", type=Path, required=True, help="YAML config with imu_lidar section and raw_data.")
    p.add_argument("--out", type=Path, default=Path("trained_fusion_mlp.npz"), help="Output .npz path.")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-frames", type=int, default=None, help="Cap frames for training data collection.")
    args = p.parse_args(argv)

    cfg_path = args.config.resolve()
    cfg = load_yaml_config(cfg_path)
    data_root = resolve_data_root(cfg, cfg_path)

    seq = cfg.get("sequence", {})
    gt_rel = cfg.get("ground_truth")
    if not gt_rel:
        print("ERROR: config requires ground_truth path.", file=sys.stderr)
        return 2
    gt_path = resolve_path(data_root, str(gt_rel))

    raw = cfg.get("raw_data") or {}
    sync = raw.get("sync_dir")
    if not sync:
        print("ERROR: config requires raw_data.sync_dir.", file=sys.stderr)
        return 2
    sync_dir = resolve_path(data_root, str(sync))
    calib_path = resolve_path(data_root, str(seq.get("calib", seq.get("dir", ".") + "/calib.txt")))

    if args.max_frames is not None:
        cfg.setdefault("imu_lidar", {})["max_frames"] = args.max_frames

    n_gt = load_kitti_poses_txt(gt_path).shape[0]
    sec = cfg.get("imu_lidar") or {}
    cfg_max = sec.get("max_frames")
    n_frames = min(n_gt, int(cfg_max)) if cfg_max is not None else n_gt
    print(f"Collecting training data ({n_frames} frames)...")

    rng = np.random.default_rng(sec.get("seed", 0))
    t_imu_l, t_icp_l, t_gt_l, feats_l = _collect_lio_samples(
        sync_dir, calib_path, gt_path, n_frames, cfg, rng
    )
    print(f"Collected {len(feats_l)} samples.")

    X, y = collect_training_samples(t_imu_l, t_icp_l, t_gt_l, feats_l)
    print(f"Training MLP (hidden={args.hidden}, epochs={args.epochs}, lr={args.lr})...")
    mlp = train_fusion_mlp(X, y, hidden=args.hidden, seed=args.seed, epochs=args.epochs, lr=args.lr)

    save_mlp_npz(mlp, args.out)
    print(f"Saved trained MLP to {args.out}")

    # Quick validation: predict alpha for a few samples
    print("Sample predictions (alpha):")
    for i in range(min(5, len(X))):
        alpha_pred = mlp.forward_numpy(X[i])
        print(f"  sample {i}: pred={alpha_pred:.4f}  gt={y[i]:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
