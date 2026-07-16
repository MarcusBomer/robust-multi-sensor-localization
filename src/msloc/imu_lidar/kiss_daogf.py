"""KISS-ICP-first helpers for DA-OGF evaluation.

This module is the narrow interface that marks the journal mainline: LiDAR
motion comes from KISS-ICP, and DA-OGF decides how to fuse that branch with the
OXTS/IMU navigation prior.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np

from .kiss_frontend import replace_lidar_branch_with_kiss


KISS_FRONTEND_ID = "kiss_icp"
KISS_LIDAR_LABEL = "KISS-ICP LiDAR"
KISS_ANALYTICAL_LABEL = "KISS-DAOGF/Analytical"
KISS_EKF_LABEL = "KISS-DAOGF/EKF"
KISS_CLEAN_MLP_LABEL = "KISS-DAOGF/Clean MLP"
KISS_ROBUST_MLP_LABEL = "KISS-DAOGF/Robust MLP"
KISS_DAOGF_LABEL = "KISS-DAOGF"
_CACHE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _metadata_value(value) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(value)


def cache_uses_kiss(cache: Mapping[str, object]) -> bool:
    """Return True when a fusion cache uses KISS-ICP as its LiDAR branch."""
    if "lidar_frontend" not in cache:
        return False
    return _metadata_value(cache["lidar_frontend"]) == KISS_FRONTEND_ID


def ensure_kiss_cache(cache: Mapping[str, object]) -> None:
    """Reject legacy scan-to-scan ICP caches in the KISS-DAOGF mainline."""
    if not cache_uses_kiss(cache):
        raise ValueError("KISS-DAOGF requires a KISS-ICP LiDAR frontend cache")


def prepare_kiss_cache(
    base_cache: Mapping[str, object],
    kiss_poses: np.ndarray,
    *,
    kiss_quality: Mapping[str, object] | None = None,
    convert_camera_delta_to_cache_frame: bool = False,
    output_camera_frame: bool = False,
) -> dict[str, object]:
    """Replace a legacy LiDAR branch with KISS-ICP deltas and validate it."""
    out = replace_lidar_branch_with_kiss(
        base_cache,
        kiss_poses,
        kiss_quality=kiss_quality,
        convert_camera_delta_to_cache_frame=convert_camera_delta_to_cache_frame,
        output_camera_frame=output_camera_frame,
    )
    ensure_kiss_cache(out)
    return out


def safe_cache_token(text: object) -> str:
    """Return a filesystem-safe token for cache names."""
    token = _CACHE_TOKEN_RE.sub("_", str(text)).strip("_")
    return token or "condition"


def primary_method_names() -> tuple[str, ...]:
    """Names used by primary KISS-DAOGF outputs.

    The legacy label ``ICP Only`` is deliberately excluded.
    """
    return (
        "OXTS/IMU Only",
        KISS_LIDAR_LABEL,
        KISS_ANALYTICAL_LABEL,
        KISS_EKF_LABEL,
        KISS_CLEAN_MLP_LABEL,
        KISS_ROBUST_MLP_LABEL,
        KISS_DAOGF_LABEL,
    )


def assert_no_legacy_icp_labels(names: Sequence[str]) -> None:
    """Fail fast if a primary result table still exposes legacy ICP-only labels."""
    bad = [name for name in names if "ICP Only" in name]
    if bad:
        raise ValueError(f"legacy ICP-only labels are not allowed in KISS-DAOGF outputs: {bad}")
