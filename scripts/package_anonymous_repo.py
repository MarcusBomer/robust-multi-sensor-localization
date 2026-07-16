#!/usr/bin/env python3
"""Create a compact anonymous review package manifest.

The script deliberately excludes raw datasets, local bags, generated caches,
virtual environments, and author-facing files.  It can either print the file
manifest or copy the selected files into an output directory.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


INCLUDE_DIRS = (
    "src",
    "scripts",
    "tests",
    "configs",
    "journal/assets",
    "outputs",
    "outputs/tables/short",
)
INCLUDE_FILES = (
    "pyproject.toml",
    "LICENSE",
    "README.md",
    "REPRODUCIBILITY.md",
    "DATA_LAYOUT.md",
    "journal/anonymous_repository_readme.md",
    "journal/reproducibility_supplement.md",
    "journal/ieee_submission_readiness.md",
    "configs/external_baseline_import_manifest.example.json",
    "configs/external_baselines_template.json",
    "scripts/import_external_baseline_results.py",
    "outputs/kiss_daogf_results_short.json",
    "outputs/kiss_daogf_results_full.json",
    "outputs/kiss_lidar_degradation_results_short.json",
    "outputs/kiss_daogf_seed_stability_short.json",
    "outputs/risk_protection_summary_short.json",
    "outputs/hilti_external_results_short.json",
    "outputs/scene_profiles_short.json",
)
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    ".pytest_cache",
    "__pycache__",
    "dataset",
    "00 raw data",
    "01 raw data",
    "02 raw data",
    "04 raw data",
    "05 raw data",
    "06 raw data",
    "07 raw data",
    "ground truth",
    "cache",
    "mlp_weights",
    "legacy",
    "trajectories",
    ".mplconfig",
}
EXCLUDED_SUFFIXES = {".bag", ".npz", ".npy", ".pyc", ".DS_Store"}


def _allowed(path: Path, root: Path) -> bool:
    rel_parts = path.relative_to(root).parts
    if any(part in EXCLUDED_PARTS for part in rel_parts):
        return False
    if path.name == ".DS_Store":
        return False
    return path.suffix not in EXCLUDED_SUFFIXES


def build_anonymous_file_manifest(root: Path) -> list[Path]:
    """Return files that should be copied into an anonymous review package."""
    root = root.resolve()
    files: set[Path] = set()
    for rel_dir in INCLUDE_DIRS:
        directory = root / rel_dir
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and _allowed(path, root):
                files.add(path.resolve())
    for rel_file in INCLUDE_FILES:
        path = root / rel_file
        if path.is_file() and _allowed(path, root):
            files.add(path.resolve())
    return sorted(files)


def copy_manifest(files: list[Path], root: Path, out_dir: Path) -> None:
    """Copy selected files to ``out_dir`` preserving relative paths."""
    root = root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        rel = src.relative_to(root)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    files = build_anonymous_file_manifest(args.root)
    if args.out is not None:
        copy_manifest(files, args.root, args.out)
    for path in files:
        print(path.relative_to(args.root.resolve()).as_posix())


if __name__ == "__main__":
    main()
