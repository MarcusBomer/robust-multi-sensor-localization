"""KITTI pose files: 12 floats per line (row-major 3x4), world from camera."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def kitti_lines_to_matrices(lines: list[str]) -> np.ndarray:
    """Parse lines into shape (N, 3, 4) float64."""
    mats: list[np.ndarray] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        v = np.asarray(s.split(), dtype=np.float64)
        if v.size != 12:
            msg = f"Line {i}: expected 12 numbers, got {v.size}."
            raise ValueError(msg)
        mats.append(v.reshape(3, 4))
    return np.stack(mats, axis=0)


def load_kitti_poses_txt(path: Path | str) -> np.ndarray:
    """Load KITTI odometry pose file -> (N, 3, 4)."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    return kitti_lines_to_matrices(lines)


def matrices_to_kitti_lines(poses: np.ndarray) -> list[str]:
    """(N, 3, 4) -> list of lines with 12 floats each."""
    if poses.ndim != 3 or poses.shape[1:] != (3, 4):
        msg = f"Expected poses (N,3,4), got {poses.shape}."
        raise ValueError(msg)
    lines: list[str] = []
    for i in range(poses.shape[0]):
        flat = poses[i].reshape(12)
        lines.append(" ".join(f"{x:.12e}" for x in flat))
    return lines


def save_kitti_poses_txt(path: Path | str, poses: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(matrices_to_kitti_lines(poses)) + "\n"
    path.write_text(text, encoding="utf-8")


def translation_vectors(poses34: np.ndarray) -> np.ndarray:
    """Camera centers in world frame: (N, 3).

    KITTI: row transforms points from camera i to a fixed world frame:
    X_w = R X_c + t  => origin O_c maps to t.
    """
    return poses34[:, :, 3].copy()


def pose34_to_mat44(p34: np.ndarray) -> np.ndarray:
    """Single (3, 4) -> (4, 4) homogeneous."""
    t44 = np.eye(4, dtype=np.float64)
    t44[:3, :4] = p34
    return t44


def load_tum_positions(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load TUM trajectory: `timestamp tx ty tz qx qy qz qw` per line.

    Returns
    -------
    stamps, xyz
        (N,), (N, 3)
    """
    path = Path(path)
    stamps: list[float] = []
    xyz: list[np.ndarray] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.replace(",", " ").split()
        if len(parts) != 8:
            msg = f"TUM line must have 8 fields, got {len(parts)}: {s[:60]!r}..."
            raise ValueError(msg)
        stamps.append(float(parts[0]))
        xyz.append(np.asarray([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64))
    return np.asarray(stamps, dtype=np.float64), np.stack(xyz, axis=0)


def load_positions_autodetect(path: Path | str, fmt: str = "auto") -> np.ndarray:
    """Load (N, 3) world positions from a KITTI pose txt or TUM trajectory."""
    path = Path(path)
    if fmt not in {"auto", "kitti", "tum"}:
        msg = f"Unknown format {fmt!r}."
        raise ValueError(msg)
    text = path.read_text(encoding="utf-8").splitlines()
    lines = [ln.strip() for ln in text if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        msg = f"No data lines in {path}."
        raise ValueError(msg)
    ntok = len(lines[0].replace(",", " ").split())
    if fmt == "auto":
        if ntok == 8:
            use = "tum"
        elif ntok == 12:
            use = "kitti"
        else:
            msg = f"Cannot autodetect format from first line with {ntok} tokens."
            raise ValueError(msg)
    else:
        use = fmt
    if use == "tum":
        _, xyz = load_tum_positions(path)
        return xyz
    poses = kitti_lines_to_matrices(text)
    return translation_vectors(poses)
