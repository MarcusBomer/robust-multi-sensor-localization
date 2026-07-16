#!/usr/bin/env python3
"""Primary KISS-ICP + DA-OGF evaluation.

This is the journal mainline: the point-cloud frontend is KISS-ICP.  Legacy
scan-to-scan ICP is used only to provide the OXTS/IMU cache scaffold before its
LiDAR branch is replaced by KISS-ICP deltas; no primary result is reported as
``ICP Only``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROTOCOL", "short")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from msloc.evaluation import chain_poses, compute_metrics
from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.degradation import DegradationConfig, apply_degradation
from msloc.imu_lidar.kiss_frontend import cache_has_kiss_quality
from msloc.imu_lidar.kiss_daogf import (
    KISS_ANALYTICAL_LABEL,
    KISS_CLEAN_MLP_LABEL,
    KISS_DAOGF_LABEL,
    KISS_EKF_LABEL,
    KISS_LIDAR_LABEL,
    KISS_ROBUST_MLP_LABEL,
    assert_no_legacy_icp_labels,
    ensure_kiss_cache,
    prepare_kiss_cache,
    primary_method_names,
    safe_cache_token,
)
from msloc.imu_lidar.mlp import (
    analytical_fusion_alpha,
    blend_SE3,
    collect_training_samples,
    fusion_features,
    train_fusion_mlp,
)
from msloc.imu_lidar.ood import MahalanobisOOD
from msloc.imu_lidar.robust_training import (
    collect_balanced_training_samples,
    guarded_mlp_deltas,
    is_velocity_dropout_signature,
    routed_da_ogf_deltas,
)
from msloc.imu_lidar.degradation_routing import (
    FusionStrategy,
    route_da_ogf,
)
from msloc.imu_lidar.gyro_bias import rolling_gyro_bias_estimates
from msloc.imu_lidar.navigation_fault import (
    summarize_detection_classification_quality,
    summarize_detection_quality,
)
from msloc.imu_lidar.ekf import SE3EKF, from_Rt
from msloc.imu_lidar.oxts import load_oxts_sequence, load_oxts_timestamps_seconds
from msloc.imu_lidar.rotation import rotvec_to_matrix
from msloc.imu_lidar.transforms import velo_to_cam_SE3
from msloc.io.calib import load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt
from msloc.kitti_protocol import all_protocol_frame_maps, road_labels

from run_degradation_experiments import (
    ALL_SEQS,
    CONFIGS,
    DEGRAD_GRIDS,
    GT_PATHS,
    LOO_SPLITS,
    _load_T_imu_velo,
    collect_degraded,
)


PROTOCOL = os.environ.get("PROTOCOL", "short")
MAX_FRAMES_MAP = all_protocol_frame_maps()

OUT_DIR = REPO / "outputs"
TABLE_DIR = OUT_DIR / "tables" / PROTOCOL
KISS_CACHE_DIR = OUT_DIR / "cache" / "kiss_icp"
KISS_DAOGF_DEGRAD_DIR = OUT_DIR / "cache" / "kiss_daogf_degrad" / PROTOCOL
LEGACY_CLEAN_CACHE_DIR = OUT_DIR / "cache" / PROTOCOL
TABLE_DIR.mkdir(parents=True, exist_ok=True)
KISS_DAOGF_DEGRAD_DIR.mkdir(parents=True, exist_ok=True)

RUN_DEGRADATIONS = os.environ.get(
    "KISS_DAOGF_DEGRADATIONS",
    "1" if PROTOCOL == "short" else "0",
) != "0"
EXPECTED_KISS_CACHE_FRAME = "camera"

LIST_KEYS = {"t_imu", "t_icp", "R_imu", "R_icp", "rmse", "features", "t_gt", "dt_list"}

AUGMENTATION_GRID = [
    ("Clean", DegradationConfig()),
    ("vel_noise_0.05", DegradationConfig(vel_noise_std=0.05)),
    ("gyro_bias_0.05", DegradationConfig(gyro_bias=0.05)),
    ("gps_dropout_30s10s", DegradationConfig(gps_dropout_interval=30.0, gps_dropout_duration=10.0)),
]
ACTIVE_AUGMENTATION_GRID = AUGMENTATION_GRID if RUN_DEGRADATIONS else [("Clean", DegradationConfig())]

ROAD_LABELS = road_labels()
DEFAULT_TABLE_METHODS = [
    "OXTS/IMU Only",
    KISS_LIDAR_LABEL,
    KISS_ANALYTICAL_LABEL,
    KISS_EKF_LABEL,
    KISS_CLEAN_MLP_LABEL,
    KISS_ROBUST_MLP_LABEL,
    "KISS-DAOGF/OOD-Guarded MLP",
    KISS_DAOGF_LABEL,
]

DETECTION_TRUTH_BY_GROUP = {
    "Velocity Noise": "velocity_noise",
    "Gyro Bias": "gyro_bias",
    "GPS Dropout": "navigation_dropout",
}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _load_cache(path: Path) -> dict:
    data = dict(np.load(path, allow_pickle=True))
    return {key: list(value) if key in LIST_KEYS else value for key, value in data.items()}


def _metadata_string(value: object, default: str = "") -> str:
    if value is None:
        return default
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(value)


def _save_cache(path: Path, cache: dict) -> None:
    arrays = {}
    for key, value in cache.items():
        if key in {"lidar_frontend", "rmse_semantics"}:
            arrays[key] = np.asarray(value, dtype=object)
        elif key in LIST_KEYS:
            arrays[key] = np.asarray(value)
        else:
            arrays[key] = value
    np.savez_compressed(path, **arrays)


def _kiss_cache_payload(seq_id: str) -> dict[str, object]:
    n_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    path = KISS_CACHE_DIR / f"kiss_icp_{seq_id}_n{n_frames}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing KISS-ICP cache: {path}. Run scripts/run_kiss_icp_baseline.py first."
        )
    return dict(np.load(path, allow_pickle=True))


def _kiss_poses(seq_id: str) -> np.ndarray:
    return _kiss_cache_payload(seq_id)["poses"]


def _kiss_quality(seq_id: str) -> dict[str, object]:
    payload = _kiss_cache_payload(seq_id)
    return {key: value for key, value in payload.items() if key != "poses"}


def _legacy_clean_cache_path(seq_id: str, n_frames: int) -> Path:
    return LEGACY_CLEAN_CACHE_DIR / f"lio_v2_{seq_id}_n{n_frames}.npz"


def _navigation_scaffold_from_oxts(
    ox_packets,
    t_series: np.ndarray,
    gt_poses: np.ndarray,
    *,
    T_CI: np.ndarray,
    degradation: DegradationConfig | None,
    degrad_rng: np.random.Generator,
) -> dict:
    """Build a DA-OGF cache scaffold without running legacy LiDAR ICP."""
    n_avail = min(len(ox_packets), int(t_series.shape[0]), int(gt_poses.shape[0]))
    T_WC_gt = np.zeros((n_avail, 4, 4), dtype=np.float64)
    for i in range(n_avail):
        T_WC = np.eye(4, dtype=np.float64)
        T_WC[:3, :] = gt_poses[i]
        T_WC_gt[i] = T_WC

    t_imu_l, t_icp_l, R_imu_l, R_icp_l, rmse_l = [], [], [], [], []
    t_gt_l, feats_l, dt_l = [], [], []
    t_elapsed = 0.0
    for i in range(n_avail - 1):
        ox0 = ox_packets[i]
        dt = float(t_series[i + 1] - t_series[i])
        dt_l.append(dt)

        w = np.asarray([ox0.wf, ox0.wl, ox0.wu], dtype=np.float64)
        v = np.asarray([ox0.vf, ox0.vl, ox0.vu], dtype=np.float64)
        if degradation is not None:
            v_deg, w_deg = apply_degradation(v, w, degradation, t_elapsed, degrad_rng)
        else:
            v_deg, w_deg = v, w
        R_imu = rotvec_to_matrix(w_deg * max(dt, 1e-9))
        t_imu = v_deg * dt

        T_WI_gt_i = T_WC_gt[i] @ T_CI
        T_WI_gt_j = T_WC_gt[i + 1] @ T_CI
        T_rel_gt = np.linalg.inv(T_WI_gt_i) @ T_WI_gt_j

        R_imu_l.append(R_imu)
        t_imu_l.append(t_imu)
        R_icp_l.append(R_imu.copy())
        t_icp_l.append(t_imu.copy())
        rmse_l.append(0.0)
        t_gt_l.append(T_rel_gt[:3, 3].copy())
        feats_l.append(
            fusion_features(
                t_imu=t_imu,
                t_icp=t_imu,
                icp_rmse=0.0,
                gyro_norm=float(np.linalg.norm(w_deg)),
                vel_norm=float(np.linalg.norm(v_deg)),
                dt=dt,
            )
        )
        t_elapsed += dt

    return {
        "t_imu": t_imu_l,
        "t_icp": t_icp_l,
        "R_imu": R_imu_l,
        "R_icp": R_icp_l,
        "rmse": rmse_l,
        "features": feats_l,
        "t_gt": t_gt_l,
        "dt_list": dt_l,
        "T_WC_gt": T_WC_gt,
        "T_CI": T_CI,
        "scaffold_source": "oxts_gt_without_legacy_icp",
    }


def _collect_navigation_scaffold(
    seq_id: str,
    degradation: DegradationConfig,
    degrad_rng: np.random.Generator,
) -> dict:
    n_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    cfg_path = CONFIGS[seq_id]
    cfg = load_yaml_config(cfg_path)
    data_root = resolve_data_root(cfg, cfg_path)
    seq_cfg = cfg.get("sequence", {})
    raw = cfg.get("raw_data", {})
    sync_dir = resolve_path(data_root, str(raw["sync_dir"]))
    gt_file = resolve_path(data_root, GT_PATHS[seq_id])
    calib_path = resolve_path(data_root, str(seq_cfg["calib"]))

    calib = load_kitti_calib(calib_path)
    T_VC = velo_to_cam_SE3(calib)
    T_CV = np.linalg.inv(T_VC)
    T_IV = _load_T_imu_velo(cfg)
    T_IC = T_IV @ T_CV
    T_CI = np.linalg.inv(T_IC)

    _, ox_packets = load_oxts_sequence(sync_dir, limit=n_frames)
    t_series = load_oxts_timestamps_seconds(sync_dir, limit=n_frames)
    gt_poses = load_kitti_poses_txt(gt_file)
    n_avail = min(len(ox_packets), int(t_series.shape[0]), int(gt_poses.shape[0]), n_frames)
    return _navigation_scaffold_from_oxts(
        ox_packets[:n_avail],
        t_series[:n_avail],
        gt_poses[:n_avail],
        T_CI=T_CI,
        degradation=degradation,
        degrad_rng=degrad_rng,
    )


def collect_kiss_degraded(
    seq_id: str,
    label: str,
    cfg: DegradationConfig,
    rng: np.random.Generator,
    degrad_rng: np.random.Generator,
) -> dict:
    """Return a degradation cache whose LiDAR branch is KISS-ICP."""
    n_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    key = safe_cache_token(repr(cfg))
    label_key = safe_cache_token(label)
    cache_path = KISS_DAOGF_DEGRAD_DIR / f"kiss_daogf_{seq_id}_n{n_frames}_{label_key}_{key}.npz"
    if cache_path.exists():
        cache = _load_cache(cache_path)
        if _metadata_string(cache.get("cache_frame")) == EXPECTED_KISS_CACHE_FRAME:
            if cache_has_kiss_quality(cache):
                ensure_kiss_cache(cache)
                return cache
            print(f"  Upgrading stale KISS-DAOGF cache with quality fields: {cache_path}")
            upgraded = prepare_kiss_cache(
                cache,
                _kiss_poses(seq_id),
                kiss_quality=_kiss_quality(seq_id),
                output_camera_frame=True,
            )
            _save_cache(cache_path, upgraded)
            ensure_kiss_cache(upgraded)
            return upgraded
        print(f"  Rebuilding stale KISS-DAOGF cache: {cache_path}")

    legacy_clean = _legacy_clean_cache_path(seq_id, n_frames)
    if repr(cfg) == "clean" and legacy_clean.exists():
        base = _load_cache(legacy_clean)
    else:
        base = _collect_navigation_scaffold(seq_id, cfg, degrad_rng)
    cache = prepare_kiss_cache(
        base,
        _kiss_poses(seq_id),
        kiss_quality=_kiss_quality(seq_id),
        output_camera_frame=True,
    )
    _save_cache(cache_path, cache)
    return cache


def _train_clean_model(
    train_seqs: list[str],
    clean_caches: dict[str, dict],
    *,
    seed: int = 42,
    epochs: int = 1200,
):
    X_rows, y_rows = [], []
    for seq in train_seqs:
        X, y = collect_training_samples(
            clean_caches[seq]["t_imu"],
            clean_caches[seq]["t_icp"],
            clean_caches[seq]["t_gt"],
            clean_caches[seq]["features"],
        )
        X_rows.append(X)
        y_rows.append(y)
    X_train = np.concatenate(X_rows)
    y_train = np.concatenate(y_rows)
    mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=seed, epochs=epochs, lr=0.01, verbose=False)
    ood = MahalanobisOOD.fit(X_train, quantile=0.95)
    return mlp, ood


def _train_robust_model(
    train_seqs: list[str],
    condition_caches: dict[tuple[str, str], dict],
    *,
    seed: int = 42,
    epochs: int = 1200,
):
    selected = {}
    for seq in train_seqs:
        for label, _cfg in ACTIVE_AUGMENTATION_GRID:
            selected[f"{seq}:{label}"] = condition_caches[(seq, label)]
    X_train, y_train = collect_balanced_training_samples(selected, max_samples_per_condition=300)
    mlp = train_fusion_mlp(X_train, y_train, hidden=16, seed=seed, epochs=epochs, lr=0.01, verbose=False)
    ood = MahalanobisOOD.fit(X_train, quantile=0.95)
    return mlp, ood


def _metrics_from_deltas(cache: dict, deltas: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    poses = chain_poses(deltas, cache["T_CI"])
    return compute_metrics(poses, cache["T_WC_gt"])


def _eval_navigation(cache: dict) -> dict:
    return _metrics_from_deltas(cache, list(zip(cache["R_imu"], cache["t_imu"])))


def _eval_kiss_lidar(cache: dict) -> dict:
    ensure_kiss_cache(cache)
    return _metrics_from_deltas(cache, list(zip(cache["R_icp"], cache["t_icp"])))


def _eval_analytical(cache: dict, *, rmse_low=0.3, rmse_high=1.5, max_alpha=0.5) -> dict:
    deltas = []
    for i in range(len(cache["t_imu"])):
        alpha = analytical_fusion_alpha(
            cache["rmse"][i],
            rmse_low=rmse_low,
            rmse_high=rmse_high,
            t_imu=cache["t_imu"][i],
            t_icp=cache["t_icp"][i],
        )
        alpha = min(alpha, max_alpha)
        deltas.append(
            blend_SE3(
                R_imu=cache["R_imu"][i],
                t_imu=cache["t_imu"][i],
                R_icp=cache["R_icp"][i],
                t_icp=cache["t_icp"][i],
                alpha=alpha,
            )
        )
    return _metrics_from_deltas(cache, deltas)


def _eval_ekf(cache: dict) -> dict:
    ekf = SE3EKF()
    poses = [np.eye(4) @ cache["T_CI"]]
    for i in range(len(cache["t_imu"])):
        ekf.predict(from_Rt(cache["R_imu"][i], cache["t_imu"][i]), dt=cache["dt_list"][i])
        ekf.update(from_Rt(cache["R_icp"][i], cache["t_icp"][i]), icp_rmse=cache["rmse"][i])
        poses.append(ekf.get_pose() @ cache["T_CI"])
    out = np.zeros((len(poses), 3, 4), dtype=np.float64)
    for i, T in enumerate(poses):
        out[i] = T[:3, :4]
    return compute_metrics(out, cache["T_WC_gt"])


def _eval_mlp(cache: dict, mlp) -> dict:
    deltas = []
    for i, feature in enumerate(cache["features"]):
        alpha = mlp.forward_numpy(feature)
        deltas.append(
            blend_SE3(
                R_imu=cache["R_imu"][i],
                t_imu=cache["t_imu"][i],
                R_icp=cache["R_icp"][i],
                t_icp=cache["t_icp"][i],
                alpha=alpha,
            )
        )
    return _metrics_from_deltas(cache, deltas)


def _eval_guarded_mlp(cache: dict, robust_mlp, ood: MahalanobisOOD) -> dict:
    deltas, fallback_rate = guarded_mlp_deltas(
        cache,
        robust_mlp,
        ood,
        bypass_ood=is_velocity_dropout_signature,
    )
    metrics = _metrics_from_deltas(cache, deltas)
    metrics["fallback_rate"] = fallback_rate
    return metrics


def _eval_daogf(cache: dict, clean_mlp, robust_mlp, ood: MahalanobisOOD) -> dict:
    deltas, summary = routed_da_ogf_deltas(
        cache,
        clean_mlp,
        robust_mlp,
        ood,
        route_kwargs={
            "prefer_geometry_on_ood": True,
            "minimal_intervention": True,
            "split_alpha": True,
            "gyro_bias_state": True,
        },
    )
    metrics = _metrics_from_deltas(cache, deltas)
    metrics.update(summary)
    return metrics


def _collect_route_decisions(
    cache: dict,
    ood: MahalanobisOOD,
    *,
    degradation_truth: str = "clean",
) -> list[dict[str, str]]:
    decisions = []
    known_navigation_episode = any(is_velocity_dropout_signature(feature) for feature in cache["features"])
    gyro_estimates = rolling_gyro_bias_estimates(cache["R_imu"], cache["R_icp"], cache["dt_list"], window=20)
    for i, feature in enumerate(cache["features"]):
        decision = route_da_ogf(
            feature,
            ood_detector=ood,
            prefer_geometry_on_ood=True,
            minimal_intervention=True,
            gyro_bias_score=gyro_estimates[i].score_rad_s,
            gyro_bias_threshold=0.02,
        )
        known_dropout = is_velocity_dropout_signature(feature)
        strategy = decision.strategy
        if (
            known_navigation_episode
            and strategy
            not in (
                FusionStrategy.NAVIGATION_GUARD,
                FusionStrategy.GYRO_BIAS_GUARD,
            )
        ):
            strategy = FusionStrategy.ROBUST_MLP
        if decision.degradation.value == "navigation_dropout":
            route = "known_dropout"
        elif strategy == FusionStrategy.KISS_PASSTHROUGH:
            route = "passthrough"
        elif strategy in {
            FusionStrategy.ANALYTICAL_FALLBACK,
            FusionStrategy.NAVIGATION_GUARD,
            FusionStrategy.GEOMETRY_GUARD,
            FusionStrategy.GYRO_BIAS_GUARD,
            FusionStrategy.ADAPTIVE_STATE_MODEL,
        }:
            route = "fallback"
        else:
            route = "mlp"
        frame_truth = "navigation_dropout" if degradation_truth == "navigation_dropout" and known_dropout else degradation_truth
        if degradation_truth == "navigation_dropout" and not known_dropout:
            frame_truth = "clean"
        decisions.append(
            {
                "truth": "dropout" if known_dropout else "clean",
                "degradation_truth": frame_truth,
                "decision": route,
                "degradation": decision.degradation.value,
                "strategy": strategy.value,
                "ood_score": decision.ood_score,
                "ood_threshold": decision.ood_threshold,
            }
        )
    return decisions


def _evaluate_clean(cache: dict, clean_mlp, robust_mlp, guarded_ood: MahalanobisOOD, route_ood: MahalanobisOOD) -> dict:
    ensure_kiss_cache(cache)
    names = primary_method_names()
    assert_no_legacy_icp_labels(names)
    return {
        "OXTS/IMU Only": _eval_navigation(cache),
        KISS_LIDAR_LABEL: _eval_kiss_lidar(cache),
        KISS_ANALYTICAL_LABEL: _eval_analytical(cache),
        KISS_EKF_LABEL: _eval_ekf(cache),
        KISS_CLEAN_MLP_LABEL: _eval_mlp(cache, clean_mlp),
        KISS_ROBUST_MLP_LABEL: _eval_mlp(cache, robust_mlp),
        "KISS-DAOGF/OOD-Guarded MLP": _eval_guarded_mlp(cache, robust_mlp, guarded_ood),
        KISS_DAOGF_LABEL: _eval_daogf(cache, clean_mlp, robust_mlp, route_ood),
    }


def _metric_values(results: dict, method: str, sequences: list[str] | tuple[str, ...], metric: str) -> list[float]:
    return [float(results["clean"][seq][method][metric]) for seq in sequences]


def _main_table_text(
    results: dict,
    *,
    methods: list[str] | tuple[str, ...] | None = None,
    sequences: list[str] | tuple[str, ...] | None = None,
) -> str:
    methods = list(methods or DEFAULT_TABLE_METHODS)
    sequences = list(sequences or ALL_SEQS)
    assert_no_legacy_icp_labels(methods)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Primary KISS-ICP + DA-OGF evaluation over KITTI records. Road-scene roles are defined in the text; the LiDAR frontend is KISS-ICP for all rows that use point clouds. ATE(Sim3) in metres.}",
        r"\label{tab:kiss_daogf_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "r" * (len(sequences) + 1) + r"@{}}",
        r"\toprule",
        r"\textbf{Method} & "
        + " & ".join(f"\\textbf{{{s}}}" for s in sequences)
        + r" & \textbf{Mean} \\",
        r"\midrule",
    ]
    for method in methods:
        vals = _metric_values(results, method, sequences, "ate_sim3")
        lines.append(
            f"  {method} & "
            + " & ".join(f"{v:.2f}" for v in vals)
            + f" & {float(np.mean(vals)):.2f}"
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _metric_summary_table_text(
    results: dict,
    *,
    methods: list[str] | tuple[str, ...] | None = None,
    sequences: list[str] | tuple[str, ...] | None = None,
) -> str:
    methods = list(methods or DEFAULT_TABLE_METHODS)
    sequences = list(sequences or ALL_SEQS)
    assert_no_legacy_icp_labels(methods)
    metric_specs = [
        ("ATE(Sim3)", "ate_sim3", ".2f"),
        ("ATE(SE3)", "ate_se3", ".2f"),
        ("RPE_t", "rpe_t", ".2f"),
        ("RPE_r", "rpe_r", ".2f"),
        ("Scale", "sim3_scale", ".3f"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Mean KISS-ICP + DA-OGF localization metrics over the evaluated road records. ATE values are in metres; RPE_t is KITTI translational drift percentage; RPE_r is rotational drift in deg/100 m; Scale is the Sim(3) alignment scale.}",
        r"\label{tab:kiss_daogf_metric_summary}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{ATE(Sim3)} & \textbf{ATE(SE3)} & \textbf{RPE_t} & \textbf{RPE_r} & \textbf{Scale} \\",
        r"\midrule",
    ]
    for method in methods:
        rendered = []
        for _label, key, fmt in metric_specs:
            vals = _metric_values(results, method, sequences, key)
            rendered.append(format(float(np.mean(vals)), fmt))
        lines.append(f"  {method} & " + " & ".join(rendered) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _write_main_table(results: dict) -> Path:
    path = TABLE_DIR / "table_kiss_daogf_main.tex"
    path.write_text(_main_table_text(results))
    return path


def _write_metric_summary_table(results: dict) -> Path:
    path = TABLE_DIR / "table_kiss_daogf_metric_summary.tex"
    path.write_text(_metric_summary_table_text(results))
    return path


def _write_degradation_table(results: dict) -> Path:
    rows = []
    for group, levels in results["degradation"].items():
        for level, by_seq in levels.items():
            da_vals = [by_seq[seq][KISS_DAOGF_LABEL]["ate_sim3"] for seq in ALL_SEQS]
            lidar_vals = [by_seq[seq][KISS_LIDAR_LABEL]["ate_sim3"] for seq in ALL_SEQS]
            robust_vals = [by_seq[seq][KISS_ROBUST_MLP_LABEL]["ate_sim3"] for seq in ALL_SEQS]
            rows.append((group, level, float(np.mean(lidar_vals)), float(np.mean(robust_vals)), float(np.mean(da_vals))))
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{KISS-ICP + DA-OGF degradation evaluation. Values are mean ATE(Sim3) over the configured road records.}",
        r"\label{tab:kiss_daogf_degradation}",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"\textbf{Degradation} & \textbf{Level} & \textbf{KISS-ICP LiDAR} & \textbf{Robust MLP} & \textbf{KISS-DAOGF} \\",
        r"\midrule",
    ]
    for group, level, lidar, robust, daogf in rows:
        lines.append(f"  {group} & {level} & {lidar:.2f} & {robust:.2f} & {daogf:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path = TABLE_DIR / "table_kiss_daogf_degradation.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_ablation_table(results: dict) -> Path:
    scenario_refs: dict[str, list[tuple[str, str]]] = {}
    if results.get("clean"):
        scenario_refs["Clean"] = [("__clean__", "__clean__")]
    for group, levels in results.get("degradation", {}).items():
        refs = [(group, level) for level in levels.keys() if level != "Clean"]
        if refs:
            scenario_refs[group] = refs
    if not scenario_refs:
        scenario_refs["Clean"] = [("__clean__", "__clean__")]

    methods = [
        KISS_LIDAR_LABEL,
        KISS_CLEAN_MLP_LABEL,
        KISS_ROBUST_MLP_LABEL,
        "KISS-DAOGF/OOD-Guarded MLP",
        KISS_DAOGF_LABEL,
    ]

    def values_for(refs: list[tuple[str, str]], method: str) -> list[float]:
        vals = []
        for group, level in refs:
            if group == "__clean__":
                vals.extend(results["clean"][seq][method]["ate_sim3"] for seq in ALL_SEQS)
            else:
                vals.extend(
                    results["degradation"][group][level][seq][method]["ate_sim3"]
                    for seq in ALL_SEQS
                )
        return [float(v) for v in vals]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{KISS-ICP + DA-OGF component ablation. All point-cloud branches use KISS-ICP; values are mean ATE(Sim3) in metres over the listed records and degradation levels.}",
        r"\label{tab:kiss_daogf_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{KISS-ICP} & \textbf{Clean MLP} & \textbf{Robust MLP} & \textbf{OOD-guarded} & \textbf{DA-OGF} & \textbf{$\Delta_{\text{DA}}$ vs KISS \%} \\",
        r"\midrule",
    ]
    summary = []
    for scenario, refs in scenario_refs.items():
        means = {method: float(np.mean(values_for(refs, method))) for method in methods}
        kiss = means[KISS_LIDAR_LABEL]
        daogf = means[KISS_DAOGF_LABEL]
        delta = (daogf - kiss) / kiss * 100.0 if kiss > 0 else 0.0
        summary.append({"scenario": scenario, **means, "delta_vs_kiss_pct": delta})
        lines.append(
            f"  {scenario} & {kiss:.2f} & {means[KISS_CLEAN_MLP_LABEL]:.2f} & "
            f"{means[KISS_ROBUST_MLP_LABEL]:.2f} & {means['KISS-DAOGF/OOD-Guarded MLP']:.2f} & "
            f"{daogf:.2f} & {delta:+.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_kiss_daogf_ablation.tex"
    path.write_text("\n".join(lines) + "\n")
    results["ablation_summary"] = summary
    return path


def _write_detection_quality_table(results: dict) -> Path | None:
    decisions = results.get("detection_decisions", {})
    if not decisions:
        return None
    rows = summarize_detection_quality(decisions)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{KISS-DAOGF routing detection quality. Known-dropout recall measures whether GPS/OXTS velocity-dropout frames are routed to the robust branch; non-dropout protected measures non-dropout frames routed away from MLP.}",
        r"\label{tab:kiss_daogf_detection_quality}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Frames} & \textbf{Dropout recall \%} & \textbf{Dropout misfallback \%} & \textbf{Non-dropout protected \%} & \textbf{Overall protected \%} \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"  {row['scenario']} & {row['frames']:.0f} & "
            f"{row['known_dropout_recall_pct']:.1f} & "
            f"{row['fallback_on_known_dropout_pct']:.1f} & "
            f"{row['false_fallback_pct']:.1f} & "
            f"{row['fallback_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    path = TABLE_DIR / "table_kiss_daogf_detection_quality.tex"
    path.write_text("\n".join(lines) + "\n")
    results["detection_quality_summary"] = rows
    return path


def _write_detection_classification_tables(results: dict) -> tuple[Path | None, Path | None]:
    decisions = results.get("detection_decisions", {})
    if not decisions:
        return None, None
    labels = ["clean", "velocity_noise", "gyro_bias", "navigation_dropout", "unknown_ood"]
    summary = summarize_detection_classification_quality(decisions, labels=labels)

    metric_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{DA-OGF degradation-detection precision, recall, and F1. Labels are inferred from controlled degradation conditions and routed degradation classes.}",
        r"\label{tab:kiss_daogf_detection_f1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\textbf{Class} & \textbf{Support} & \textbf{Precision \%} & \textbf{Recall \%} & \textbf{F1 \%} \\",
        r"\midrule",
    ]
    for row in summary["binary"]:
        metric_lines.append(
            f"  {row['label']} & {row['support']:.0f} & "
            f"{row['precision_pct']:.1f} & {row['recall_pct']:.1f} & {row['f1_pct']:.1f} \\\\"
        )
    ood_auc = summary.get("ood_auroc_pct")
    if ood_auc is not None:
        metric_lines.append(
            r"  \multicolumn{4}{r}{\textbf{OOD AUROC \%}} & "
            f"{float(ood_auc):.1f} \\\\"
        )
    metric_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    metric_path = TABLE_DIR / "table_kiss_daogf_detection_f1.tex"
    metric_path.write_text("\n".join(metric_lines) + "\n")

    confusion = summary["confusion_matrix"]
    cols = summary["labels"]
    confusion_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{DA-OGF degradation-detection confusion matrix. Rows are controlled truth labels and columns are routed degradation labels.}",
        r"\label{tab:kiss_daogf_detection_confusion}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "r" * len(cols) + r"@{}}",
        r"\toprule",
        r"\textbf{Truth / Pred.} & " + " & ".join(f"\\textbf{{{col}}}" for col in cols) + r" \\",
        r"\midrule",
    ]
    for truth in cols:
        row = confusion.get(truth, {})
        confusion_lines.append(
            f"  {truth} & " + " & ".join(str(int(row.get(col, 0))) for col in cols) + r" \\"
        )
    confusion_lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    confusion_path = TABLE_DIR / "table_kiss_daogf_detection_confusion.tex"
    confusion_path.write_text("\n".join(confusion_lines) + "\n")

    results["detection_classification_summary"] = summary
    return metric_path, confusion_path


def main() -> None:
    rng = np.random.default_rng(0)
    degrad_rng = np.random.default_rng(42)
    clean_caches = {
        seq: collect_kiss_degraded(seq, "Clean", DegradationConfig(), rng, degrad_rng)
        for seq in ALL_SEQS
    }
    augmentation_caches = {}
    for seq in ALL_SEQS:
        for label, cfg in ACTIVE_AUGMENTATION_GRID:
            augmentation_caches[(seq, label)] = collect_kiss_degraded(seq, label, cfg, rng, degrad_rng)

    fold_models = {}
    for fold_name, train_seqs, test_seqs in LOO_SPLITS:
        clean_mlp, clean_ood = _train_clean_model(train_seqs, clean_caches)
        robust_mlp, robust_ood = _train_robust_model(train_seqs, augmentation_caches)
        for seq in test_seqs:
            fold_models[seq] = {
                "fold": fold_name,
                "clean_mlp": clean_mlp,
                "robust_mlp": robust_mlp,
                "ood": clean_ood,
                "robust_ood": robust_ood,
            }
        print(f"{fold_name}: trained KISS-DAOGF clean and robust MLPs")

    results = {
        "description": "Primary KISS-ICP frontend with DA-OGF risk routing; no legacy ICP-only baseline.",
        "protocol": PROTOCOL,
        "degradation_conditions_enabled": RUN_DEGRADATIONS,
        "augmentation_grid": [label for label, _cfg in ACTIVE_AUGMENTATION_GRID],
        "clean": {},
        "degradation": {},
        "detection_decisions": {},
    }

    for seq in ALL_SEQS:
        models = fold_models[seq]
        results["clean"][seq] = _evaluate_clean(
            clean_caches[seq],
            models["clean_mlp"],
            models["robust_mlp"],
            models["ood"],
            models["robust_ood"],
        )

    results["detection_decisions"]["Clean"] = {
        seq: _collect_route_decisions(
            clean_caches[seq],
            fold_models[seq]["robust_ood"],
            degradation_truth="clean",
        )
        for seq in ALL_SEQS
    }

    if RUN_DEGRADATIONS:
        for group, grid in DEGRAD_GRIDS.items():
            results["degradation"][group] = {}
            results["detection_decisions"][group] = {}
            for level, cfg in grid:
                results["degradation"][group][level] = {}
                results["detection_decisions"][group][level] = {}
                for seq in ALL_SEQS:
                    cache = collect_kiss_degraded(seq, level, cfg, rng, degrad_rng)
                    models = fold_models[seq]
                    results["degradation"][group][level][seq] = {
                        KISS_LIDAR_LABEL: _eval_kiss_lidar(cache),
                        KISS_CLEAN_MLP_LABEL: _eval_mlp(cache, models["clean_mlp"]),
                        KISS_ROBUST_MLP_LABEL: _eval_mlp(cache, models["robust_mlp"]),
                        "KISS-DAOGF/OOD-Guarded MLP": _eval_guarded_mlp(
                            cache,
                            models["robust_mlp"],
                            models["ood"],
                        ),
                        KISS_DAOGF_LABEL: _eval_daogf(
                            cache,
                            models["clean_mlp"],
                            models["robust_mlp"],
                            models["robust_ood"],
                        ),
                    }
                    results["detection_decisions"][group][level][seq] = _collect_route_decisions(
                        cache,
                        models["robust_ood"],
                        degradation_truth=(
                            "clean"
                            if level == "Clean"
                            else DETECTION_TRUTH_BY_GROUP.get(group, "clean")
                        ),
                    )

    out_json = OUT_DIR / f"kiss_daogf_results_{PROTOCOL}.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    main_table = _write_main_table(results)
    metric_summary_table = _write_metric_summary_table(results)
    degradation_table = _write_degradation_table(results) if RUN_DEGRADATIONS else None
    ablation_table = _write_ablation_table(results)
    detection_table = _write_detection_quality_table(results)
    detection_classification_table, detection_confusion_table = _write_detection_classification_tables(results)
    out_json.write_text(json.dumps(_jsonable(results), indent=2))
    print(f"Saved -> {out_json}")
    print(f"Saved -> {main_table}")
    print(f"Saved -> {metric_summary_table}")
    if degradation_table is not None:
        print(f"Saved -> {degradation_table}")
    print(f"Saved -> {ablation_table}")
    if detection_table is not None:
        print(f"Saved -> {detection_table}")
    if detection_classification_table is not None:
        print(f"Saved -> {detection_classification_table}")
    if detection_confusion_table is not None:
        print(f"Saved -> {detection_confusion_table}")


if __name__ == "__main__":
    main()
