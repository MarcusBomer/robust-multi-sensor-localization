"""KITTI stereo visual odometry with ORB and metric scale from stereo disparity.

Pipeline (two-view VO between consecutive **left** camera frames):

1. Match ORB features ``left[t]`` ↔ ``left[t+1]``.
2. Estimate ``E`` with RANSAC, ``recoverPose`` → rotation ``R`` and translation
   direction ``t`` (OpenCV: ``P_{t+1} = R @ P_t + t`` for 3D points).
3. Resolve metric scale: SGBM disparity gives stereo depth; monocular triangulation
   gives depth ratios; IQR-filtered median with temporal clamping scales ``t``.
4. Keyframe threshold suppresses noisy small-motion estimates.
5. Chain world-from-camera poses for **camera 0** (``image_2`` / ``P2``), matching
   the KITTI odometry convention.

This is **not** SLAM: no bundle adjustment, loop closure, or local mapping.
Drift is expected on long sequences.

Requires optional extra: ``pip install -e ".[vo]"`` (OpenCV). YOLO masking needs
``. [yolo]`` (``ultralytics``; weights download on first use — do not commit weights).
"""

from __future__ import annotations

import glob
from typing import Any

import numpy as np

from msloc.estimator import SequencePaths
from msloc.io.calib import KittiCalib, load_kitti_calib
from msloc.io.poses import load_kitti_poses_txt
from msloc.vo.masking import filter_keypoints_by_mask, mask_image_from_boxes

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None


# COCO ids: person, bicycle, car, motorbike, bus, truck
DEFAULT_YOLO_CLASS_IDS = (0, 1, 2, 3, 5, 7)


def _require_cv2() -> Any:
    if cv2 is None:
        msg = "OpenCV is required for VO. Install with: pip install -e '.[vo]'"
        raise ImportError(msg) from _CV2_IMPORT_ERROR
    return cv2


def stereo_baseline_from_p2_p3(P2: np.ndarray, P3: np.ndarray) -> tuple[float, float]:
    """Return ``(fx, baseline_meters)`` from KITTI rectified ``P2``, ``P3``."""
    fx = float(P2[0, 0])
    if fx <= 0:
        msg = "Invalid focal length from P2."
        raise ValueError(msg)
    baseline = abs(float(P2[0, 3] - P3[0, 3]) / fx)
    return fx, baseline


def disparity_depths(
    pts_uv: np.ndarray,
    disparity: np.ndarray,
    fx: float,
    baseline: float,
    *,
    min_disp: float = 0.5,
) -> np.ndarray:
    """Sample stereo depth (Z in left camera frame) at pixel coords."""
    h, w = disparity.shape[:2]
    u = np.clip(np.round(pts_uv[:, 0]).astype(np.int32), 0, w - 1)
    v = np.clip(np.round(pts_uv[:, 1]).astype(np.int32), 0, h - 1)
    d = disparity[v, u].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (fx * baseline) / (d + 1e-9)
    z[d < min_disp] = np.nan
    return z


def monocular_triangulated_z(
    pts0: np.ndarray,
    pts1: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Z coordinate in first camera frame from ``cv2.triangulatePoints``."""
    cv2 = _require_cv2()
    P0 = K @ np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    P1 = K @ np.hstack([R.astype(np.float64), t.reshape(3, 1).astype(np.float64)])
    x = cv2.triangulatePoints(P0, P1, pts0.T.astype(np.float64), pts1.T.astype(np.float64))
    x = x / (x[3:4] + 1e-12)
    return x[2].copy()


def _robust_median_scale(ratios: np.ndarray, min_inliers: int = 10) -> float | None:
    """IQR-filtered median; returns None if insufficient consensus."""
    if ratios.size < min_inliers:
        return None
    q1, q3 = np.percentile(ratios, [25, 75])
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    inlier = (ratios >= lo) & (ratios <= hi)
    if inlier.sum() < min_inliers:
        return None
    return float(np.median(ratios[inlier]))


def estimate_metric_rt(
    pts0: np.ndarray,
    pts1: np.ndarray,
    K: np.ndarray,
    disparity: np.ndarray,
    fx: float,
    baseline: float,
    *,
    ransac_thresh: float = 1.0,
    prev_scale: float | None = None,
    max_scale_ratio: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``R, t_metric, inlier_mask`` (t_metric in meters) or identity on failure.

    Scale recovery uses IQR-filtered median with optional temporal clamping against
    the previous frame's scale to suppress single-frame outliers.
    """
    cv2 = _require_cv2()
    if pts0.shape[0] < 8:
        eye = np.eye(3, dtype=np.float64)
        return eye, np.zeros(3, dtype=np.float64), np.zeros(len(pts0), dtype=np.uint8)

    E, mask_e = cv2.findEssentialMat(
        pts0,
        pts1,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=ransac_thresh,
    )
    if E is None or mask_e is None:
        eye = np.eye(3, dtype=np.float64)
        return eye, np.zeros(3, dtype=np.float64), np.zeros(len(pts0), dtype=np.uint8)

    _, R, t_unscaled, mask_rp = cv2.recoverPose(E, pts0, pts1, K, mask=mask_e)
    mask_rp = mask_rp.ravel().astype(bool)
    if mask_rp.sum() < 8:
        eye = np.eye(3, dtype=np.float64)
        return eye, np.zeros(3, dtype=np.float64), np.zeros(len(pts0), dtype=np.uint8)

    z_s = disparity_depths(pts0[mask_rp], disparity, fx, baseline)
    z_m = monocular_triangulated_z(pts0[mask_rp], pts1[mask_rp], K, R, t_unscaled.ravel())
    valid = np.isfinite(z_s) & np.isfinite(z_m) & (z_s > 0.5) & (z_m > 1e-6)
    if valid.sum() < 6:
        eye = np.eye(3, dtype=np.float64)
        return eye, np.zeros(3, dtype=np.float64), mask_rp.astype(np.uint8)

    ratios = z_s[valid] / z_m[valid]
    scale = _robust_median_scale(ratios)
    if scale is None:
        eye = np.eye(3, dtype=np.float64)
        return eye, np.zeros(3, dtype=np.float64), mask_rp.astype(np.uint8)

    if prev_scale is not None and prev_scale > 0:
        if scale > prev_scale * max_scale_ratio:
            scale = prev_scale * max_scale_ratio
        elif scale < prev_scale / max_scale_ratio:
            scale = prev_scale / max_scale_ratio

    if not np.isfinite(scale) or scale <= 0:
        eye = np.eye(3, dtype=np.float64)
        return eye, np.zeros(3, dtype=np.float64), mask_rp.astype(np.uint8)

    t_metric = (t_unscaled.ravel() * scale).astype(np.float64)
    return R, t_metric, mask_rp.astype(np.uint8)


def compose_world_pose(
    R_w_c: np.ndarray,
    t_w_c: np.ndarray,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply relative motion ``P_{t+1} = R_rel @ P_t + t_rel`` into world-from-camera."""
    R_next = R_w_c @ R_rel.T
    t_next = t_w_c - R_w_c @ R_rel.T @ t_rel
    return R_next, t_next


def yolo_dynamic_boxes(
    bgr: np.ndarray,
    *,
    class_ids: tuple[int, ...] = DEFAULT_YOLO_CLASS_IDS,
    model_name: str = "yolov8n.pt",
    device: str | None = None,
    conf: float = 0.25,
) -> np.ndarray:
    """Run Ultralytics YOLO and return Nx4 xyxy boxes for selected COCO classes."""
    try:
        from ultralytics.models.yolo.model import YOLO
    except ImportError as exc:
        try:
            from ultralytics import YOLO
        except ImportError as exc2:
            msg = "ultralytics required for YOLO masking. pip install -e '.[yolo]'"
            raise ImportError(msg) from exc2

    model = YOLO(model_name)
    kwargs: dict[str, Any] = {"conf": conf, "verbose": False, "classes": list(class_ids)}
    if device:
        kwargs["device"] = device
    results = model.predict(bgr, **kwargs)
    if not results or results[0].boxes is None or results[0].boxes.xyxy is None:
        return np.zeros((0, 4), dtype=np.float64)
    return results[0].boxes.xyxy.cpu().numpy()


def _make_sgbm(cfg: dict[str, Any] | None) -> Any:
    cv2 = _require_cv2()
    sec = cfg or {}
    min_disp = int(sec.get("sgbm_min_disparity", 0))
    num_disp = int(sec.get("sgbm_num_disparities", 128))
    bsize = int(sec.get("sgbm_block_size", 5))
    p1 = int(sec.get("sgbm_p1", 8 * 3 * bsize**2))
    p2 = int(sec.get("sgbm_p2", 32 * 3 * bsize**2))
    return cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=bsize,
        P1=p1,
        P2=p2,
        disp12MaxDiff=int(sec.get("sgbm_disp12_max_diff", 1)),
        uniquenessRatio=int(sec.get("sgbm_uniqueness_ratio", 10)),
        speckleWindowSize=int(sec.get("sgbm_speckle_window_size", 100)),
        speckleRange=int(sec.get("sgbm_speckle_range", 2)),
        preFilterCap=int(sec.get("sgbm_prefilter_cap", 63)),
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def run_stereo_vo_poses(
    paths: SequencePaths,
    cfg: dict[str, Any],
    *,
    use_yolo_mask: bool,
) -> np.ndarray:
    """Run stereo VO; output ``(N, 3, 4)`` KITTI poses (world ← left cam / ``P2``)."""
    cv2 = _require_cv2()
    if paths.ground_truth is None or not paths.ground_truth.is_file():
        msg = "stereo_vo requires ground_truth for trajectory length."
        raise FileNotFoundError(msg)

    sec_vo = cfg.get("vo") or {}
    max_frames = sec_vo.get("max_frames")
    n_gt = load_kitti_poses_txt(paths.ground_truth).shape[0]

    root = paths.data_root
    seq = cfg.get("sequence", {})
    left_glob = seq.get("image_left_glob")
    right_glob = seq.get("image_right_glob")
    if not left_glob or not right_glob:
        msg = "sequence.image_left_glob and image_right_glob are required for stereo VO."
        raise ValueError(msg)

    left_paths = sorted(glob.glob(str(root / left_glob)))
    right_paths = sorted(glob.glob(str(root / right_glob)))
    if len(left_paths) < 1 or len(right_paths) < 1:
        return _fallback_identity(n_gt)

    n_img = min(len(left_paths), len(right_paths), n_gt)
    if isinstance(max_frames, int) and max_frames > 0:
        n_img = min(n_img, max_frames)

    calib = load_kitti_calib(paths.calib)
    K, P2, P3 = _intrinsics_from_calib(calib)
    fx, baseline = stereo_baseline_from_p2_p3(P2, P3)

    n_features = int(sec_vo.get("orb_n_features", 2000))
    scale_f = float(sec_vo.get("orb_scale_factor", 1.2))
    n_levels = int(sec_vo.get("orb_n_levels", 8))
    orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=scale_f, nlevels=n_levels)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    sgbm = _make_sgbm(sec_vo)
    ransac_px = float(sec_vo.get("ransac_px", 1.0))
    yolo_expand = int(sec_vo.get("yolo_box_expand_px", 4))
    kf_trans_min = float(sec_vo.get("keyframe_trans_min", 0.0))  # meters, 0 disables

    poses34: list[np.ndarray] = []
    R_w = np.eye(3, dtype=np.float64)
    t_w = np.zeros(3, dtype=np.float64)
    poses34.append(_Rt_to_34(R_w, t_w))

    prev_gray: np.ndarray | None = None
    prev_disp: np.ndarray | None = None
    prev_scale: float | None = None  # temporal scale consistency

    for i in range(n_img):
        g_left = cv2.imread(left_paths[i], cv2.IMREAD_GRAYSCALE)
        g_right = cv2.imread(right_paths[i], cv2.IMREAD_GRAYSCALE)
        if g_left is None or g_right is None or g_left.shape != g_right.shape:
            # skip corrupted frames instead of aborting the whole sequence
            poses34.append(poses34[-1].copy())
            continue

        disp_raw = sgbm.compute(g_left, g_right).astype(np.float64) / 16.0

        if prev_gray is None:
            prev_gray = g_left
            prev_disp = disp_raw
            continue

        kp0, des0 = orb.detectAndCompute(prev_gray, None)
        kp1, des1 = orb.detectAndCompute(g_left, None)
        if (
            des0 is None
            or des1 is None
            or len(kp0) < 8
            or len(kp1) < 8
            or prev_disp is None
        ):
            R_w, t_w = compose_world_pose(R_w, t_w, np.eye(3), np.zeros(3))
            poses34.append(_Rt_to_34(R_w, t_w))
            prev_gray = g_left
            prev_disp = disp_raw
            continue

        if use_yolo_mask:
            bgr_prev = cv2.cvtColor(prev_gray, cv2.COLOR_GRAY2BGR)
            bgr_curr = cv2.cvtColor(g_left, cv2.COLOR_GRAY2BGR)
            ykwargs = dict(
                class_ids=tuple(sec_vo.get("yolo_class_ids", DEFAULT_YOLO_CLASS_IDS)),
                model_name=str(sec_vo.get("yolo_model", "yolov8n.pt")),
                device=sec_vo.get("yolo_device"),
                conf=float(sec_vo.get("yolo_conf", 0.25)),
            )
            keep0 = mask_image_from_boxes(
                prev_gray.shape[:2],
                yolo_dynamic_boxes(bgr_prev, **ykwargs),
                expand_px=yolo_expand,
            )
            keep1 = mask_image_from_boxes(
                g_left.shape[:2],
                yolo_dynamic_boxes(bgr_curr, **ykwargs),
                expand_px=yolo_expand,
            )
            kp0_f, idx0 = filter_keypoints_by_mask(kp0, keep0)
            kp1_f, idx1 = filter_keypoints_by_mask(kp1, keep1)
            des0 = des0[idx0] if len(idx0) else None
            des1 = des1[idx1] if len(idx1) else None
            kp0, kp1 = kp0_f, kp1_f
        else:
            kp0, kp1 = list(kp0), list(kp1)

        if des0 is None or des1 is None or len(kp0) < 8 or len(kp1) < 8:
            R_w, t_w = compose_world_pose(R_w, t_w, np.eye(3), np.zeros(3))
            poses34.append(_Rt_to_34(R_w, t_w))
            prev_gray = g_left
            prev_disp = disp_raw
            continue

        matches = bf.match(des0, des1)
        matches = sorted(matches, key=lambda m: m.distance)
        keep_n = int(sec_vo.get("max_matches", 200))
        matches = matches[: keep_n if keep_n > 0 else len(matches)]
        if len(matches) < 8:
            R_w, t_w = compose_world_pose(R_w, t_w, np.eye(3), np.zeros(3))
            poses34.append(_Rt_to_34(R_w, t_w))
            prev_gray = g_left
            prev_disp = disp_raw
            continue

        pts0 = np.float32([kp0[m.queryIdx].pt for m in matches])
        pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
        R_rel, t_rel, _ = estimate_metric_rt(
            pts0,
            pts1,
            K,
            prev_disp,
            fx,
            baseline,
            ransac_thresh=ransac_px,
            prev_scale=prev_scale,
        )
        t_rel_norm = float(np.linalg.norm(t_rel))
        if t_rel_norm > 1e-9:
            prev_scale = t_rel_norm

        if kf_trans_min > 0 and t_rel_norm < kf_trans_min:
            # motion too small — likely noisy, copy previous pose
            poses34.append(poses34[-1].copy())
        else:
            R_w, t_w = compose_world_pose(R_w, t_w, R_rel, t_rel)
            poses34.append(_Rt_to_34(R_w, t_w))

        prev_gray = g_left
        prev_disp = disp_raw

    out = np.stack(poses34, axis=0)
    return out


def _Rt_to_34(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.zeros((3, 4), dtype=np.float64)
    m[:, :3] = R
    m[:, 3] = t
    return m


def _intrinsics_from_calib(calib: KittiCalib) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P2 = calib.P2
    P3 = calib.P3
    K = P2[:, :3].copy()
    return K, P2, P3


def _fallback_identity(n: int) -> np.ndarray:
    eye = np.zeros((n, 3, 4), dtype=np.float64)
    eye[:, 0, 0] = 1.0
    eye[:, 1, 1] = 1.0
    eye[:, 2, 2] = 1.0
    return eye


class KittiStereoOrbVO:
    """Estimator wrapper with optional YOLO masking (``cfg["vo"]["use_yolo_mask"]``)."""

    def __init__(self, name: str, *, use_yolo_mask: bool) -> None:
        self.name = name
        self._use_yolo = use_yolo_mask

    def run(self, paths: SequencePaths, cfg: dict[str, Any]) -> np.ndarray:
        sec = cfg.get("vo") or {}
        use_yolo = bool(sec.get("use_yolo_mask", self._use_yolo))
        return run_stereo_vo_poses(paths, cfg, use_yolo_mask=use_yolo)
