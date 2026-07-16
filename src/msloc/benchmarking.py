"""Small helpers for runtime/accuracy benchmarking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any


def mark_pareto_front(
    rows: Sequence[Mapping[str, Any]],
    *,
    error_key: str,
    runtime_key: str,
) -> list[dict[str, Any]]:
    """Mark non-dominated methods for lower error and lower runtime.

    A row is Pareto-optimal if no other row is at least as good in both
    dimensions and strictly better in one of them.
    """
    marked = [dict(row) for row in rows]
    values: list[tuple[float, float]] = []
    for row in marked:
        err = float(row[error_key])
        runtime = float(row[runtime_key])
        if not (isfinite(err) and isfinite(runtime)):
            raise ValueError("Pareto rows must contain finite error/runtime values")
        values.append((err, runtime))

    for i, (err_i, runtime_i) in enumerate(values):
        dominated = False
        for j, (err_j, runtime_j) in enumerate(values):
            if i == j:
                continue
            no_worse = err_j <= err_i and runtime_j <= runtime_i
            strictly_better = err_j < err_i or runtime_j < runtime_i
            if no_worse and strictly_better:
                dominated = True
                break
        marked[i]["pareto"] = not dominated
    return marked
