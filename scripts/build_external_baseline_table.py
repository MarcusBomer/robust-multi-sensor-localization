#!/usr/bin/env python3
"""Build the strong external-baseline protocol table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.reporting.external_baselines import baseline_status_rows
from msloc.reporting.external_baselines import render_external_baseline_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("short", "full"), default="short")
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO / "outputs" / "external_baselines" / "strong_baselines_short.json",
        help="Optional JSON file with independently run strong-baseline results.",
    )
    args = parser.parse_args()

    rows = baseline_status_rows(args.input, protocol=args.protocol)
    table_dir = REPO / "outputs" / "tables" / args.protocol
    table_dir.mkdir(parents=True, exist_ok=True)
    out = table_dir / "table_external_strong_baselines.tex"
    out.write_text(render_external_baseline_table(rows), encoding="utf-8")
    print(out.relative_to(REPO))


if __name__ == "__main__":
    main()
