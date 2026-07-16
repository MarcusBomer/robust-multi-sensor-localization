#!/usr/bin/env python3
"""Generate risk-protection summary tables for DA-OGF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from msloc.reporting.risk_metrics import compute_risk_protection_summary
from msloc.reporting.risk_metrics import render_dropout_episode_table
from msloc.reporting.risk_metrics import render_risk_summary_table
from msloc.reporting.risk_metrics import render_route_summary_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("short", "full"), default="short")
    parser.add_argument("--failure-threshold-m", type=float, default=2.0)
    args = parser.parse_args()

    input_path = REPO / "outputs" / f"kiss_daogf_results_{args.protocol}.json"
    results = json.loads(input_path.read_text(encoding="utf-8"))
    summary = compute_risk_protection_summary(results, failure_threshold_m=args.failure_threshold_m)

    out_json = REPO / "outputs" / f"risk_protection_summary_{args.protocol}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    table_dir = REPO / "outputs" / "tables" / args.protocol
    table_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / "table_risk_protection_summary.tex").write_text(
        render_risk_summary_table(summary),
        encoding="utf-8",
    )
    (table_dir / "table_risk_route_summary.tex").write_text(
        render_route_summary_table(summary),
        encoding="utf-8",
    )
    (table_dir / "table_dropout_episode_guard.tex").write_text(
        render_dropout_episode_table(summary),
        encoding="utf-8",
    )

    print(out_json.relative_to(REPO))
    print((table_dir / "table_risk_protection_summary.tex").relative_to(REPO))
    print((table_dir / "table_risk_route_summary.tex").relative_to(REPO))
    print((table_dir / "table_dropout_episode_guard.tex").relative_to(REPO))


if __name__ == "__main__":
    main()
