from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KittiSequenceSpec:
    seq: str
    scene_role: str
    raw_sync_dir: str
    full_max_frames: int

    @property
    def config_name(self) -> str:
        return f"kitti_{self.seq}_imu_lidar.yaml"

    @property
    def calib(self) -> str:
        return f"{self.seq}/calib.txt"

    @property
    def times(self) -> str:
        return f"{self.seq}/times.txt"

    @property
    def ground_truth(self) -> str:
        return f"ground truth/{self.seq}.txt"


KITTI_SEQUENCE_SPECS: dict[str, KittiSequenceSpec] = {
    "00": KittiSequenceSpec("00", "long urban loop", "00 raw data/2011_10_03_drive_0027_sync", 2000),
    "01": KittiSequenceSpec("01", "highway / sparse-structure stress", "01 raw data/2011_10_03_drive_0042_sync", 1101),
    "02": KittiSequenceSpec("02", "long urban/suburban route", "02 raw data/2011_10_03_drive_0034_sync", 2000),
    "04": KittiSequenceSpec("04", "short low-speed urban route", "04 raw data/2011_09_30_drive_0016_sync", 271),
    "05": KittiSequenceSpec("05", "turns/intersections", "05 raw data/2011_09_30_drive_0018_sync", 2000),
    "06": KittiSequenceSpec("06", "scene-shift stress", "06 raw data/2011_09_30_drive_0020_sync", 1101),
    "07": KittiSequenceSpec("07", "low-speed urban", "07 raw data/2011_09_30_drive_0027_sync", 1101),
}

DEFAULT_EVAL_SEQS = ("00", "01", "02", "04", "05", "06", "07")
PROTOCOLS = ("short", "full")


def max_frames_for_protocol(protocol: str, sequences: tuple[str, ...] = DEFAULT_EVAL_SEQS) -> dict[str, int]:
    if protocol == "short":
        return {seq: 500 for seq in sequences}
    if protocol == "full":
        return {seq: KITTI_SEQUENCE_SPECS[seq].full_max_frames for seq in sequences}
    raise ValueError(f"unknown protocol: {protocol}")


def all_protocol_frame_maps(sequences: tuple[str, ...] = DEFAULT_EVAL_SEQS) -> dict[str, dict[str, int]]:
    return {protocol: max_frames_for_protocol(protocol, sequences) for protocol in PROTOCOLS}


def config_paths(repo: Path, sequences: tuple[str, ...] = DEFAULT_EVAL_SEQS) -> dict[str, Path]:
    return {seq: repo / "configs" / KITTI_SEQUENCE_SPECS[seq].config_name for seq in sequences}


def ground_truth_paths(sequences: tuple[str, ...] = DEFAULT_EVAL_SEQS) -> dict[str, str]:
    return {seq: KITTI_SEQUENCE_SPECS[seq].ground_truth for seq in sequences}


def loo_splits(sequences: tuple[str, ...] = DEFAULT_EVAL_SEQS) -> list[tuple[str, list[str], list[str]]]:
    splits = []
    for test_seq in sequences:
        train = [seq for seq in sequences if seq != test_seq]
        splits.append((f"LOO-{test_seq}", train, [test_seq]))
    return splits


def road_labels(sequences: tuple[str, ...] = DEFAULT_EVAL_SEQS) -> dict[str, str]:
    return {seq: KITTI_SEQUENCE_SPECS[seq].scene_role for seq in sequences}
