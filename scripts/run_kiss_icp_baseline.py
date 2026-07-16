#!/usr/bin/env python3
"""KISS-ICP baseline evaluation with dual protocol support.

Runs KISS-ICP (Vizzo et al., RA-L 2023) — a strong LiDAR-only scan-to-map
odometry — on the configured KITTI records under two protocols:
  short: 500-frame prefix
  full:  2000-frame prefix for long records, full available prefix for short records

KISS-ICP is used completely off-the-shelf with default config.
"""

from __future__ import annotations

import json, os, re, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.evaluation import compute_metrics
from msloc.imu_lidar.degradation import LidarDegradationConfig, apply_lidar_degradation
from msloc.imu_lidar.kiss_quality import KissRegistrationQuality
from msloc.imu_lidar.kiss_quality import estimate_registration_quality
from msloc.imu_lidar.kiss_quality import quality_records_to_arrays
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt
from msloc.kitti_protocol import (
    DEFAULT_EVAL_SEQS,
    all_protocol_frame_maps,
    config_paths,
    ground_truth_paths,
)

PROTOCOL = os.environ.get("PROTOCOL", "short")  # "short" or "full"
MAX_FRAMES_MAP = all_protocol_frame_maps()

OUT_DIR = REPO / "outputs"
CACHE_DIR = OUT_DIR / "cache" / "kiss_icp"
TABLE_DIR = OUT_DIR / "tables" / PROTOCOL
for d in [CACHE_DIR, TABLE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CONFIGS = config_paths(REPO)
GT_PATHS = ground_truth_paths()
ALL_SEQS = list(DEFAULT_EVAL_SEQS)
_CACHE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_cache_token(text: object) -> str:
    token = _CACHE_TOKEN_RE.sub("_", str(text)).strip("_")
    return token or "condition"


def _effective_frame_count(num_bins: int, num_gt: int, max_frames: int) -> int:
    return min(int(num_bins), int(num_gt), int(max_frames))


def _cache_has_quality(data: dict[str, object]) -> bool:
    return all(key in data for key in ("registration_rmse", "fitness", "inlier_ratio"))


def _register_frame_with_quality(odom, frame: np.ndarray, timestamps: np.ndarray):
    """Register one KISS frame and estimate quality before updating the map."""
    frame = odom.preprocessor.preprocess(frame, timestamps, odom.last_delta)
    source, frame_downsample = odom.voxelize(frame)
    sigma = odom.adaptive_threshold.get_threshold()
    initial_guess = odom.last_pose @ odom.last_delta
    previous_map = odom.local_map.point_cloud()

    new_pose = odom.registration.align_points_to_map(
        points=source,
        voxel_map=odom.local_map,
        initial_guess=initial_guess,
        max_correspondance_distance=3 * sigma,
        kernel=sigma,
    )
    quality = estimate_registration_quality(
        source,
        previous_map,
        new_pose,
        max_correspondence_distance=3 * sigma,
    )

    model_deviation = np.linalg.inv(initial_guess) @ new_pose
    odom.adaptive_threshold.update_model_deviation(model_deviation)
    odom.local_map.update(frame_downsample, new_pose)
    odom.last_delta = np.linalg.inv(odom.last_pose) @ new_pose
    odom.last_pose = new_pose
    return frame, source, quality


def run_kiss_icp_sequence(
    seq_id: str,
    *,
    lidar_degradation: LidarDegradationConfig | None = None,
    seed: int = 42,
) -> dict:
    """Run KISS-ICP on one sequence and return poses + metrics."""
    max_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    if lidar_degradation is None or repr(lidar_degradation) == "clean_lidar":
        cache_dir = CACHE_DIR
        suffix = ""
    else:
        cache_dir = OUT_DIR / "cache" / "kiss_icp_lidar_degrad" / PROTOCOL
        cache_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_" + _safe_cache_token(repr(lidar_degradation))
    cache_path = cache_dir / f"kiss_icp_{seq_id}_n{max_frames}{suffix}.npz"
    if cache_path.exists():
        data = dict(np.load(cache_path, allow_pickle=True))
        if _cache_has_quality(data):
            return {
                "poses": data["poses"],
                "metrics": data["metrics"].item() if "metrics" in data else {},
            }
        print(f"  Existing cache lacks KISS quality fields, rebuilding: {cache_path}")

    # --- KISS-ICP imports (inside function so script is importable without kiss_icp) ---
    from kiss_icp.config import load_config as kiss_load_config
    from kiss_icp.kiss_icp import KissICP

    cfg = load_yaml_config(CONFIGS[seq_id])
    data_root = resolve_data_root(cfg, CONFIGS[seq_id])
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, GT_PATHS[seq_id])

    # Load KITTI calibration (same as our pipeline)
    seq_cfg = cfg.get("sequence", {})
    calib_path = resolve_path(data_root, str(seq_cfg["calib"]))
    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib)  # Velodyne → Camera, 4x4

    # Discover Velodyne bins and cap to the available GT length. Some KITTI raw
    # sync folders contain extra scans beyond the odometry ground-truth file.
    vdir = sync_dir / "velodyne_points" / "data"
    if not vdir.is_dir():
        vdir = sync_dir / "velodyne" / "data"
    bins = sorted(vdir.glob("*.bin"))

    # Load GT
    gt_poses_raw = load_kitti_poses_txt(gt_file)
    n_frames = _effective_frame_count(len(bins), gt_poses_raw.shape[0], max_frames)
    bins = bins[:n_frames]
    T_WC_gt = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for i in range(n_frames):
        T_WC = np.eye(4)
        T_WC[:3, :] = gt_poses_raw[i]
        T_WC_gt[i] = T_WC

    # --- Run KISS-ICP frame-by-frame ---
    kiss_config = kiss_load_config(None)  # defaults
    odom = KissICP(config=kiss_config)

    # KISS-ICP scan correction (same C++ function its KITTI dataloader uses)
    from kiss_icp.pybind import kiss_icp_pybind

    rng = np.random.default_rng(seed)

    def load_scan(path: Path) -> np.ndarray:
        pts = np.fromfile(path, dtype=np.float32).reshape((-1, 4))[:, :3].astype(np.float64)
        pts = np.asarray(kiss_icp_pybind._correct_kitti_scan(kiss_icp_pybind._Vector3dVector(pts)))
        if lidar_degradation is not None:
            pts = apply_lidar_degradation(pts, lidar_degradation, rng)
        return pts

    # First frame: initializes the local map
    init_pts = load_scan(bins[0])
    odom.register_frame(init_pts, np.array([]))
    poses_velo = [odom.last_pose.copy()]  # 4x4 in LiDAR frame
    quality_records = [KissRegistrationQuality.empty()]

    for idx in range(1, n_frames):
        pts = load_scan(bins[idx])
        _frame, _source, quality = _register_frame_with_quality(odom, pts, np.array([]))
        poses_velo.append(odom.last_pose.copy())
        quality_records.append(quality)

    # Convert LiDAR-frame poses to KITTI camera frame: T_cam = T_VC @ T_velo @ inv(T_VC)
    poses_cam = np.zeros((len(poses_velo), 3, 4), dtype=np.float64)
    T_inv_VC = np.linalg.inv(T_VC)
    for i, T_V in enumerate(poses_velo):
        T_C = T_VC @ T_V @ T_inv_VC
        poses_cam[i] = T_C[:3, :4]

    metrics = compute_metrics(poses_cam, T_WC_gt)

    np.savez_compressed(
        cache_path,
        poses=poses_cam,
        metrics=metrics,
        lidar_degradation=repr(lidar_degradation or LidarDegradationConfig()),
        **quality_records_to_arrays(quality_records),
    )
    return {"poses": poses_cam, "metrics": metrics}


def generate_table(results: dict) -> str:
    """Generate LaTeX table comparing KISS-ICP with our methods."""
    unified_json = OUT_DIR / f"unified_results_{PROTOCOL}.json"
    long_json = OUT_DIR / "long_protocol_results_full.json"
    our_ate = {
        "IMU Only": {},
        "ICP Only": {},
        "Analytical": {},
        "SE(3)-EKF": {},
        "MLP (LOO)": {},
        "MLP-OOD fallback": {},
    }

    if unified_json.exists():
        with open(unified_json) as f:
            our = json.load(f)
        for seq_id, methods in our.get("in_domain", {}).items():
            for method, metrics in methods.items():
                name = method.replace(" (in-domain)", "")
                name = "SE(3)-EKF" if name == "EKF" else name
                if name in our_ate:
                    our_ate[name][seq_id] = metrics.get("ate_sim3")
        for key, methods in our.get("loo", {}).items():
            test_seq = key.split("/")[-1]
            if "MLP (cross)" in methods:
                our_ate["MLP (LOO)"][test_seq] = methods["MLP (cross)"].get("ate_sim3")
    elif PROTOCOL == "full" and long_json.exists():
        with open(long_json) as f:
            long_results = json.load(f)
        for seq_id, methods in long_results.items():
            for src_name, dst_name in [
                ("IMU Only", "IMU Only"),
                ("ICP Only", "ICP Only"),
                ("Analytical", "Analytical"),
                ("EKF", "SE(3)-EKF"),
                ("MLP (cross)", "MLP (LOO)"),
                ("MLP-OOD fallback", "MLP-OOD fallback"),
            ]:
                if src_name in methods:
                    our_ate[dst_name][seq_id] = methods[src_name].get("ate_sim3")

    if PROTOCOL == "short":
        frames_desc = "500-frame prefix"
        table_scope = "vs. our methods"
        label = "tab:kiss_icp_short"
    else:
        frames_desc = "long protocol (Seq 00/05: 2000-frame prefix; Seq 06/07: full 1101-frame sequences)"
        table_scope = "vs. long-protocol LiDAR-IMU methods"
        label = "tab:kiss_icp_full"

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{KISS-ICP (LiDAR-only scan-to-map) "
        + table_scope + r" on the "
        + frames_desc + r". "
        r"ATE(Sim3) in metres with Umeyama alignment.}"
    )
    lines.append(r"\label{" + label + "}")
    cols = "c" * len(ALL_SEQS)
    lines.append(r"\begin{tabular}{@{}l" + cols + r"@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Method} & " + " & ".join(f"\\textbf{{Seq {s}}}" for s in ALL_SEQS) + r" \\")
    lines.append(r"\midrule")

    def row(name, get_ate):
        vals = []
        for s in ALL_SEQS:
            v = get_ate(name, s)
            vals.append(f"{v:.2f}" if v is not None else "--")
        return f"  {name} & " + " & ".join(vals) + r" \\"

    for m in ["IMU Only", "ICP Only", "Analytical", "SE(3)-EKF"]:
        lines.append(row(m, lambda n, s: our_ate.get(n, {}).get(s)))
    lines.append(r"\addlinespace")

    for s in ALL_SEQS:
        if s not in results:
            results[s] = {}
    lines.append(row("KISS-ICP", lambda n, s: results[s].get("metrics", {}).get("ate_sim3")))
    lines.append(row("MLP (LOO)", lambda n, s: our_ate.get(n, {}).get(s)))
    if any(our_ate["MLP-OOD fallback"].values()):
        lines.append(row("MLP-OOD fallback", lambda n, s: our_ate.get(n, {}).get(s)))

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def main():
    print("=" * 60)
    print(f"KISS-ICP Baseline Evaluation  [protocol={PROTOCOL}]")
    print("=" * 60)

    results = {}
    for seq_id in ALL_SEQS:
        print(f"\n--- Sequence {seq_id} ---")
        results[seq_id] = run_kiss_icp_sequence(seq_id)
        m = results[seq_id]["metrics"]
        print(f"  ATE(Sim3): {m['ate_sim3']:.4f}m")
        print(f"  ATE(SE3):  {m['ate_se3']:.4f}m")
        print(f"  RPE_t:     {m['rpe_t']:.2f}%")
        print(f"  RPE_r:     {m['rpe_r']:.3f} deg/100m")

    summary = {
        "description": f"KISS-ICP baseline (LiDAR-only scan-to-map, default config, protocol={PROTOCOL})",
        "sequences": {
            s: {"ate_sim3": results[s]["metrics"]["ate_sim3"],
                 "ate_se3": results[s]["metrics"]["ate_se3"],
                 "rpe_t": results[s]["metrics"]["rpe_t"],
                 "rpe_r": results[s]["metrics"]["rpe_r"]}
            for s in ALL_SEQS
        },
    }
    out_json = OUT_DIR / f"kiss_icp_results_{PROTOCOL}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved → {out_json}")

    table_tex = generate_table(results)
    table_path = TABLE_DIR / "table_kiss_icp.tex"
    with open(table_path, "w") as f:
        f.write(table_tex)
    print(f"Saved → {table_path}")


if __name__ == "__main__":
    main()
