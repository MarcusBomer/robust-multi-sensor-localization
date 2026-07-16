"""Risk-protection metrics for DA-OGF reporting.

These summaries complement average ATE tables with worst-case and failure-rate
views, which better match the paper's risk-protection claim.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence


DEFAULT_METHODS = (
    "KISS-ICP LiDAR",
    "KISS-DAOGF/Robust MLP",
    "KISS-DAOGF",
)


def _ate_values_for_clean(results: Mapping[str, object], method: str) -> list[float]:
    values: list[float] = []
    for by_method in results.get("clean", {}).values():
        if method in by_method:
            values.append(float(by_method[method]["ate_sim3"]))
    return values


def _ate_values_for_degradation(results: Mapping[str, object], method: str) -> list[float]:
    values: list[float] = []
    for levels in results.get("degradation", {}).values():
        for by_seq in levels.values():
            for by_method in by_seq.values():
                if method in by_method:
                    values.append(float(by_method[method]["ate_sim3"]))
    return values


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _worst(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return max(values)


def _failure_rate(values: Sequence[float], threshold: float) -> float:
    if not values:
        return 0.0
    return sum(1 for value in values if value > threshold) / len(values) * 100.0


def _route_rows(results: Mapping[str, object]) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for row in results.get("detection_quality_summary", []) or []:
        scenario = str(row["scenario"])
        rows[scenario] = {
            "known_dropout_recall_pct": float(row.get("known_dropout_recall_pct", 0.0)),
            "dropout_misfallback_pct": float(row.get("fallback_on_known_dropout_pct", 0.0)),
            "non_dropout_protected_pct": float(row.get("false_fallback_pct", 0.0)),
            "protected_pct": float(row.get("fallback_pct", 0.0)),
        }
    return rows


def _decision_sequences(node: object) -> Iterable[list[Mapping[str, object]]]:
    if isinstance(node, list):
        if all(isinstance(item, Mapping) for item in node):
            yield [item for item in node if isinstance(item, Mapping)]
        else:
            for item in node:
                yield from _decision_sequences(item)
    elif isinstance(node, Mapping):
        if "truth" in node and ("decision" in node or "degradation" in node):
            yield [node]
        else:
            for child in node.values():
                yield from _decision_sequences(child)


def _is_dropout_frame(item: Mapping[str, object]) -> bool:
    truth = str(item.get("truth", ""))
    degradation_truth = str(item.get("degradation_truth", ""))
    return truth in {"dropout", "navigation_dropout"} or degradation_truth == "navigation_dropout"


def _decision_name(item: Mapping[str, object]) -> str:
    return str(item.get("decision", item.get("degradation", "")))


def _max_wrong_run(episode: Sequence[Mapping[str, object]]) -> int:
    longest = 0
    current = 0
    for item in episode:
        if _decision_name(item) == "known_dropout":
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def summarize_dropout_episodes(decisions: Mapping[str, object]) -> list[dict[str, float | str]]:
    """Summarize contiguous GPS/OXTS dropout protection episodes.

    Frame-level recall is useful but can hide long unprotected runs.  This
    groups consecutive dropout frames within each decision sequence so the paper
    can report whether complete dropout intervals are protected.
    """
    rows: list[dict[str, float | str]] = []
    for scenario, scenario_decisions in decisions.items():
        frames = 0
        dropout_frames = 0
        guarded_frames = 0
        fallback_frames = 0
        mlp_frames = 0
        episode_count = 0
        fully_guarded_episodes = 0
        max_wrong = 0

        for sequence in _decision_sequences(scenario_decisions):
            frames += len(sequence)
            active_episode: list[Mapping[str, object]] = []

            def close_episode() -> None:
                nonlocal episode_count, fully_guarded_episodes, max_wrong
                if not active_episode:
                    return
                episode_count += 1
                if all(_decision_name(item) == "known_dropout" for item in active_episode):
                    fully_guarded_episodes += 1
                max_wrong = max(max_wrong, _max_wrong_run(active_episode))
                active_episode.clear()

            for item in sequence:
                if _is_dropout_frame(item):
                    active_episode.append(item)
                    dropout_frames += 1
                    decision = _decision_name(item)
                    if decision == "known_dropout":
                        guarded_frames += 1
                    elif decision == "fallback":
                        fallback_frames += 1
                    elif decision == "mlp":
                        mlp_frames += 1
                else:
                    close_episode()
            close_episode()

        dropout_denom = max(dropout_frames, 1)
        episode_denom = max(episode_count, 1)
        rows.append(
            {
                "scenario": str(scenario),
                "frames": float(frames),
                "dropout_frames": float(dropout_frames),
                "episode_count": float(episode_count),
                "fully_guarded_episodes": float(fully_guarded_episodes),
                "mean_episode_len_frames": float(dropout_frames / episode_denom),
                "frame_recall_pct": 100.0 * guarded_frames / dropout_denom,
                "episode_recall_pct": 100.0 * fully_guarded_episodes / episode_denom,
                "misfallback_pct": 100.0 * fallback_frames / dropout_denom,
                "mlp_leak_pct": 100.0 * mlp_frames / dropout_denom,
                "max_misrouted_run_frames": float(max_wrong),
            }
        )
    return rows


def compute_risk_protection_summary(
    results: Mapping[str, object],
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    failure_threshold_m: float = 2.0,
) -> dict[str, object]:
    """Compute worst-case and failure-rate summaries from DA-OGF JSON results."""
    kiss_degradation = _ate_values_for_degradation(results, "KISS-ICP LiDAR")
    kiss_worst_degradation = _worst(kiss_degradation)
    method_rows: list[dict[str, float | str]] = []
    for method in methods:
        clean_values = _ate_values_for_clean(results, method)
        degradation_values = _ate_values_for_degradation(results, method)
        worst_degradation = _worst(degradation_values)
        if kiss_worst_degradation > 0:
            delta_worst = (worst_degradation - kiss_worst_degradation) / kiss_worst_degradation * 100.0
        else:
            delta_worst = 0.0
        method_rows.append(
            {
                "method": method,
                "mean_clean_ate": _mean(clean_values),
                "worst_clean_ate": _worst(clean_values),
                "clean_failure_rate_pct": _failure_rate(clean_values, failure_threshold_m),
                "mean_degradation_ate": _mean(degradation_values),
                "worst_degradation_ate": worst_degradation,
                "degradation_failure_rate_pct": _failure_rate(degradation_values, failure_threshold_m),
                "delta_worst_vs_kiss_pct": delta_worst,
            }
        )
    return {
        "failure_threshold_m": float(failure_threshold_m),
        "method_rows": method_rows,
        "route_rows": _route_rows(results),
        "dropout_episode_rows": summarize_dropout_episodes(
            results.get("detection_decisions", {}) or {}
        ),
    }


def render_risk_summary_table(summary: Mapping[str, object]) -> str:
    """Render the method-level risk summary as a LaTeX table."""
    threshold = float(summary["failure_threshold_m"])
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Risk-protection summary under the KISS-ICP + DA-OGF protocol. Failure rate counts ATE(Sim3) values above {threshold:.1f} m.}}",
        r"\label{tab:risk_protection_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Mean clean} & \textbf{Worst clean} & \textbf{Mean degradation} & \textbf{Worst degradation} & \textbf{Failure rate \%} & \textbf{$\Delta$ worst vs KISS \%} \\",
        r"\midrule",
    ]
    for row in summary["method_rows"]:
        lines.append(
            "  {method} & {mean_clean_ate:.2f} & {worst_clean_ate:.2f} & "
            "{mean_degradation_ate:.2f} & {worst_degradation_ate:.2f} & "
            "{degradation_failure_rate_pct:.1f} & {delta_worst_vs_kiss_pct:+.1f} \\\\".format(**row)
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_route_summary_table(summary: Mapping[str, object]) -> str:
    """Render route-quality metrics as a compact LaTeX table."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Risk-routing summary for DA-OGF. Dropout recall measures known navigation-dropout routing; protected rate measures frames routed away from the ordinary MLP branch.}",
        r"\label{tab:risk_route_summary}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Dropout recall \%} & \textbf{Dropout misfallback \%} & \textbf{Non-dropout protected \%} & \textbf{Protected \%} \\",
        r"\midrule",
    ]
    for scenario, row in summary["route_rows"].items():
        lines.append(
            f"  {scenario} & {row['known_dropout_recall_pct']:.1f} & "
            f"{row['dropout_misfallback_pct']:.1f} & "
            f"{row['non_dropout_protected_pct']:.1f} & "
            f"{row['protected_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_dropout_episode_table(summary: Mapping[str, object]) -> str:
    """Render episode-level GPS/OXTS dropout guard statistics."""
    rows = [
        row
        for row in summary.get("dropout_episode_rows", [])
        if float(row.get("episode_count", 0.0)) > 0.0
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Dropout episode guard summary for DA-OGF. Episodes are contiguous GPS/OXTS dropout intervals; a fully guarded episode routes every dropout frame to the known-dropout branch.}",
        r"\label{tab:dropout_episode_guard}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Episodes} & \textbf{Dropout frames} & \textbf{Mean length} & \textbf{Frame recall \%} & \textbf{Episode recall \%} & \textbf{Misfallback \%} & \textbf{Max wrong-run} \\",
        r"\midrule",
    ]
    if not rows:
        lines.append(r"  No dropout episodes & 0 & 0 & 0.0 & 0.0 & 0.0 & 0.0 & 0 \\")
    for row in rows:
        lines.append(
            f"  {row['scenario']} & {row['episode_count']:.0f} & "
            f"{row['dropout_frames']:.0f} & {row['mean_episode_len_frames']:.1f} & "
            f"{row['frame_recall_pct']:.1f} & {row['episode_recall_pct']:.1f} & "
            f"{row['misfallback_pct']:.1f} & {row['max_misrouted_run_frames']:.0f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"
