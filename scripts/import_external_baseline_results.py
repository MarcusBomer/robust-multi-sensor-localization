#!/usr/bin/env python3
"""Import independently run strong-baseline trajectories and evaluate them.

The script does not run FAST-LIO2 or LIO-SAM. It consumes their exported
trajectory files and evaluates them under the same KITTI protocol used by the
paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.kitti_protocol import ground_truth_paths, max_frames_for_protocol
from msloc.reporting.external_baselines import baseline_status_rows
from msloc.reporting.external_baselines import render_external_baseline_table
from msloc.reporting.external_baselines import write_external_baseline_results


def _manifest_sequences(manifest_path: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seqs: set[str] = set()
    for baseline in manifest.get("baselines", []):
        seqs.update(str(seq) for seq in baseline.get("sequences", {}))
    if not seqs:
        raise ValueError("manifest must contain at least one baseline sequence")
    return sorted(seqs)


def _ground_truth_for_sequences(root: Path, sequences: list[str]) -> dict[str, Path]:
    gt_rel = ground_truth_paths(tuple(sequences))
    return {seq: root / rel for seq, rel in gt_rel.items()}


def _frame_caps_for_sequences(protocol: str, sequences: list[str]) -> dict[str, int]:
    caps = max_frames_for_protocol(protocol, tuple(sequences))
    return {seq: int(caps[seq]) for seq in sequences}


def _write_table(output_json: Path, protocol: str) -> Path:
    rows = baseline_status_rows(output_json, protocol=protocol)
    table_dir = REPO / "outputs" / "tables" / protocol
    table_dir.mkdir(parents=True, exist_ok=True)
    out = table_dir / "table_external_strong_baselines.tex"
    out.write_text(render_external_baseline_table(rows), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="External baseline import manifest JSON.")
    parser.add_argument("--protocol", choices=("short", "full"), default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path. Defaults to outputs/external_baselines/strong_baselines_<protocol>.json.",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=Path,
        default=REPO,
        help="Root containing KITTI ground truth paths such as 'ground truth/00.txt'.",
    )
    parser.add_argument("--no-table", action="store_true", help="Do not regenerate the LaTeX strong-baseline table.")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    protocol = args.protocol or str(manifest.get("protocol", "short"))
    sequences = _manifest_sequences(args.manifest)
    output = args.output or REPO / "outputs" / "external_baselines" / f"strong_baselines_{protocol}.json"
    payload = write_external_baseline_results(
        args.manifest,
        output,
        ground_truth_paths=_ground_truth_for_sequences(args.ground_truth_root, sequences),
        frame_caps=_frame_caps_for_sequences(protocol, sequences),
    )
    print(output.relative_to(REPO) if output.is_relative_to(REPO) else output)
    if not args.no_table:
        table = _write_table(output, protocol)
        print(table.relative_to(REPO))
    return 0 if payload.get("baselines") else 1


if __name__ == "__main__":
    raise SystemExit(main())
