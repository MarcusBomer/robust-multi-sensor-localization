from msloc.benchmarking import mark_pareto_front


def test_mark_pareto_front_prefers_lower_error_and_runtime():
    rows = [
        {"method": "fast_bad", "mean_ate": 2.0, "ms_per_frame": 1.0},
        {"method": "slow_good", "mean_ate": 0.8, "ms_per_frame": 5.0},
        {"method": "dominated", "mean_ate": 2.5, "ms_per_frame": 6.0},
        {"method": "balanced", "mean_ate": 1.2, "ms_per_frame": 2.0},
    ]

    marked = mark_pareto_front(rows, error_key="mean_ate", runtime_key="ms_per_frame")

    flags = {row["method"]: row["pareto"] for row in marked}
    assert flags == {
        "fast_bad": True,
        "slow_good": True,
        "dominated": False,
        "balanced": True,
    }
