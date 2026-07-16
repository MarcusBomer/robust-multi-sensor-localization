"""Minimal KITTI OXTS parser for synced raw sequences."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OxtsPacket:
    """Subset of one OXTS measurement line (KITTI raw sync).

    Fields follow KITTI devkit conventions for the first 23 floats:
    lat, lon, alt, roll, pitch, yaw, vn, ve, vf, vl, vu, ax, ay, az,
    af, al, au (accel FLU vehicle frame), wx, wy, wz, wf, wl, wu (gyro FLU, rad/s).
    """

    lat: float
    lon: float
    alt: float
    roll: float
    pitch: float
    yaw: float
    vn: float
    ve: float
    vf: float
    vl: float
    vu: float
    ax: float
    ay: float
    az: float
    af: float
    al: float
    au: float
    wx: float
    wy: float
    wz: float
    wf: float
    wl: float
    wu: float
    pos_accuracy: float = float("nan")
    vel_accuracy: float = float("nan")
    navstat: int = -1
    numsats: int = -1
    posmode: int = -1
    velmode: int = -1
    orimode: int = -1


def parse_oxts_line(line: str) -> OxtsPacket:
    parts = line.strip().split()
    if len(parts) < 23:
        msg = f"OXTS line needs ≥23 tokens, got {len(parts)}."
        raise ValueError(msg)
    motion = [float(x) for x in parts[:23]]
    if len(parts) >= 30:
        quality = [float(x) for x in parts[23:30]]
        return OxtsPacket(
            *motion,
            pos_accuracy=quality[0],
            vel_accuracy=quality[1],
            navstat=int(quality[2]),
            numsats=int(quality[3]),
            posmode=int(quality[4]),
            velmode=int(quality[5]),
            orimode=int(quality[6]),
        )
    return OxtsPacket(*motion)


def load_oxts_sequence(sync_dir: Path | str, limit: int | None = None) -> tuple[list[Path], list[OxtsPacket]]:
    """Load sorted ``oxts/data/*.txt`` under a KITTI-style sync folder."""
    if limit is not None and limit < 1:
        msg = "limit must be a positive integer."
        raise ValueError(msg)
    sync_dir = Path(sync_dir)
    oxts_dir = sync_dir / "oxts" / "data"
    if not oxts_dir.is_dir():
        msg = f"Missing oxts/data under {sync_dir}."
        raise FileNotFoundError(msg)
    paths = sorted(oxts_dir.glob("*.txt"))
    if not paths:
        msg = f"No OXTS txt files in {oxts_dir}."
        raise FileNotFoundError(msg)
    if limit is not None:
        paths = paths[:limit]
    packets: list[OxtsPacket] = []
    for p in paths:
        text = p.read_text(encoding="utf-8").strip().splitlines()
        if not text:
            msg = f"Empty OXTS file: {p}."
            raise ValueError(msg)
        packets.append(parse_oxts_line(text[0]))
    return paths, packets


def _parse_kitti_timestamp_seconds(line: str) -> float:
    """Parse ``YYYY-MM-DD HH:MM:SS[.fff...]`` (truncate frac to µs for stdlib)."""
    line = line.strip()
    if not line:
        msg = "Empty timestamp line."
        raise ValueError(msg)
    date_s, time_s = line.split(maxsplit=1)
    if "." in time_s:
        hms, frac = time_s.split(".", 1)
        frac = (frac + "000000")[:6]
        dt = datetime.strptime(f"{date_s} {hms}.{frac}", "%Y-%m-%d %H:%M:%S.%f")
    else:
        dt = datetime.strptime(f"{date_s} {time_s}", "%Y-%m-%d %H:%M:%S")
    return float(dt.timestamp())


def load_oxts_timestamps_seconds(sync_dir: Path | str, limit: int | None = None) -> np.ndarray:
    """Parse ``oxts/timestamps.txt`` into seconds since first stamp."""
    if limit is not None and limit < 1:
        msg = "limit must be a positive integer."
        raise ValueError(msg)
    sync_dir = Path(sync_dir)
    ts_path = sync_dir / "oxts" / "timestamps.txt"
    if not ts_path.is_file():
        msg = f"Missing {ts_path}."
        raise FileNotFoundError(msg)
    stamps: list[float] = []
    with ts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            stamps.append(_parse_kitti_timestamp_seconds(s))
            if limit is not None and len(stamps) >= limit:
                break
    if not stamps:
        msg = f"No timestamps in {ts_path}."
        raise ValueError(msg)
    t0 = stamps[0]
    return np.asarray([x - t0 for x in stamps], dtype=np.float64)
