#!/usr/bin/env python3
"""Summarize journal-facing scene roles and OXTS quality fields."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.config import load_yaml_config, resolve_data_root, resolve_path
from msloc.imu_lidar.oxts import OxtsPacket, parse_oxts_line
from msloc.imu_lidar.scene_profile import scene_profile_for_record, summarize_oxts_quality
from msloc.kitti_protocol import DEFAULT_EVAL_SEQS, config_paths


def _raw_records() -> list[tuple[str, Path]]:
    records = []
    cfgs = config_paths(REPO, DEFAULT_EVAL_SEQS)
    for seq in DEFAULT_EVAL_SEQS:
        cfg_path = cfgs[seq]
        cfg = load_yaml_config(cfg_path)
        data_root = resolve_data_root(cfg, cfg_path)
        sync_dir = resolve_path(data_root, str(cfg["raw_data"]["sync_dir"]))
        records.append((seq, sync_dir))
    return records


RAW_RECORDS = _raw_records()
OUT_DIR = REPO / "outputs"
TABLE_DIR = OUT_DIR / "tables" / "short"


def _jsonable(obj):
    if is_dataclass(obj):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _evenly_sample(paths: list[Path], max_samples: int) -> list[Path]:
    if len(paths) <= max_samples:
        return paths
    if max_samples <= 1:
        return [paths[0]]
    last = len(paths) - 1
    indices = [round(i * last / (max_samples - 1)) for i in range(max_samples)]
    return [paths[i] for i in indices]


def _load_oxts_prefix(
    sync_dir: Path,
    *,
    max_frames: int = 500,
    max_samples: int = 10,
) -> list[OxtsPacket]:
    oxts_dir = sync_dir / "oxts" / "data"
    paths = _evenly_sample(sorted(oxts_dir.glob("*.txt"))[:max_frames], max_samples)
    if not paths:
        msg = f"No OXTS txt files in {oxts_dir}."
        raise FileNotFoundError(msg)
    packets: list[OxtsPacket] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            first_line = handle.readline().strip()
        packets.append(parse_oxts_line(first_line))
    return packets


def _summarize_record(record_id: str, sync_dir: Path, *, max_samples: int) -> dict:
    packets = _load_oxts_prefix(sync_dir, max_samples=max_samples)
    profile = scene_profile_for_record(record_id)
    quality = summarize_oxts_quality(packets)
    return {
        "record_id": record_id,
        "raw_sync_dir": str(sync_dir),
        "scene_profile": profile,
        "oxts_quality": quality,
    }


def _write_table(rows: list[dict]) -> Path:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{KITTI城市道路记录的场景角色与OXTS质量统计。记录编号仅用于复现定位；论文分析按道路场景和退化压力组织。OXTS质量由500帧前缀内的等间隔样本估计。}",
        r"\label{tab:scene_profiles}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llllrrrr@{}}",
        r"\toprule",
        r"\textbf{Record} & \textbf{Road context} & \textbf{Role} & \textbf{Nav quality} & "
        r"\textbf{Samples} & \textbf{Pos acc.} & \textbf{Vel acc.} & \textbf{Sat.} \\",
        r"\midrule",
    ]
    for row in rows:
        profile = row["scene_profile"]
        quality = row["oxts_quality"]
        lines.append(
            f"  {row['record_id']} & "
            f"{profile.road_context} & "
            f"{profile.degradation_role} & "
            f"{quality.navigation_quality_label} & "
            f"{quality.frame_count} & "
            f"{quality.mean_pos_accuracy_m:.2f} & "
            f"{quality.mean_vel_accuracy_mps:.3f} & "
            f"{quality.mean_numsats:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "table_scene_profiles.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    max_samples = int(os.environ.get("SCENE_PROFILE_MAX_SAMPLES", "10"))
    rows = [
        _summarize_record(record_id, sync_dir, max_samples=max_samples)
        for record_id, sync_dir in RAW_RECORDS
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "scene_profiles_short.json"
    out_json.write_text(json.dumps(_jsonable(rows), indent=2, ensure_ascii=False), encoding="utf-8")
    table_path = _write_table(rows)
    print(json.dumps(_jsonable(rows), indent=2, ensure_ascii=False))
    print(f"Saved -> {out_json}")
    print(f"Saved -> {table_path}")


if __name__ == "__main__":
    os.environ.setdefault("PROTOCOL", "short")
    main()
