#!/usr/bin/env python3
"""Build DA-OGF-ready caches with KISS-ICP as the LiDAR front end.

Run ``scripts/run_unified_evaluation.py`` and ``scripts/run_kiss_icp_baseline.py``
first. This script then replaces the original scan-to-scan ICP branch with
KISS-ICP relative deltas while keeping the same OXTS/IMU prior, timing, ground
truth, and fusion-feature interface.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.imu_lidar.kiss_daogf import prepare_kiss_cache
from msloc.kitti_protocol import DEFAULT_EVAL_SEQS, all_protocol_frame_maps


PROTOCOL = os.environ.get("PROTOCOL", "short")
MAX_FRAMES_MAP = all_protocol_frame_maps()
ALL_SEQS = list(DEFAULT_EVAL_SEQS)

OUT_DIR = REPO / "outputs"
LIO_CACHE_DIR = OUT_DIR / "cache" / PROTOCOL
KISS_CACHE_DIR = OUT_DIR / "cache" / "kiss_icp"
KISS_DAOGF_DIR = OUT_DIR / "cache" / "kiss_daogf" / PROTOCOL
KISS_DAOGF_DIR.mkdir(parents=True, exist_ok=True)

LIST_KEYS = {"t_imu", "t_icp", "R_imu", "R_icp", "rmse", "features", "t_gt", "dt_list"}


def _load_cache(path: Path) -> dict:
    data = dict(np.load(path, allow_pickle=True))
    return {key: list(value) if key in LIST_KEYS else value for key, value in data.items()}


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


def _kiss_quality(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if key != "poses"}


def build_sequence(seq_id: str) -> dict:
    if PROTOCOL not in MAX_FRAMES_MAP:
        raise ValueError(f"unknown protocol: {PROTOCOL}")
    n_frames = MAX_FRAMES_MAP[PROTOCOL][seq_id]
    lio_path = LIO_CACHE_DIR / f"lio_v2_{seq_id}_n{n_frames}.npz"
    kiss_path = KISS_CACHE_DIR / f"kiss_icp_{seq_id}_n{n_frames}.npz"
    out_path = KISS_DAOGF_DIR / f"kiss_daogf_{seq_id}_n{n_frames}.npz"
    if not lio_path.exists():
        raise FileNotFoundError(f"missing base cache: {lio_path}")
    if not kiss_path.exists():
        raise FileNotFoundError(f"missing KISS-ICP cache: {kiss_path}")

    cache = _load_cache(lio_path)
    kiss = dict(np.load(kiss_path, allow_pickle=True))
    out = prepare_kiss_cache(
        cache,
        kiss["poses"],
        kiss_quality=_kiss_quality(kiss),
        convert_camera_delta_to_cache_frame=True,
    )
    _save_cache(out_path, out)
    return {
        "sequence": seq_id,
        "frames": int(n_frames),
        "base_cache": str(lio_path.relative_to(REPO)),
        "kiss_cache": str(kiss_path.relative_to(REPO)),
        "out_cache": str(out_path.relative_to(REPO)),
        "deltas": len(out["t_icp"]),
        "rmse_semantics": out["rmse_semantics"],
    }


def main() -> None:
    rows = [build_sequence(seq_id) for seq_id in ALL_SEQS]
    manifest = {
        "description": "Primary DA-OGF cache set using KISS-ICP as T_lidar; legacy scan-to-scan ICP is not used as the point-cloud frontend.",
        "protocol": PROTOCOL,
        "sequences": rows,
    }
    out_json = KISS_DAOGF_DIR / "manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2))
    print(f"Saved -> {out_json}")
    for row in rows:
        print(f"  {row['sequence']}: {row['out_cache']} ({row['deltas']} deltas)")


if __name__ == "__main__":
    main()
