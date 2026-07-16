from msloc.reporting.external_baselines import baseline_status_rows
from msloc.reporting.risk_metrics import compute_risk_protection_summary
from msloc.reporting.risk_metrics import render_dropout_episode_table
from msloc.reporting.risk_metrics import render_risk_summary_table
from msloc.reporting.risk_metrics import summarize_dropout_episodes


def _metric(ate):
    return {"ate_sim3": ate}


def test_compute_risk_protection_summary_reports_worst_case_and_failure_rates():
    results = {
        "clean": {
            "00": {
                "KISS-ICP LiDAR": _metric(0.6),
                "KISS-DAOGF": _metric(0.4),
                "KISS-DAOGF/Robust MLP": _metric(0.5),
            },
            "06": {
                "KISS-ICP LiDAR": _metric(1.5),
                "KISS-DAOGF": _metric(0.7),
                "KISS-DAOGF/Robust MLP": _metric(2.5),
            },
        },
        "degradation": {
            "Gyro Bias": {
                "b=0.05 rad/s": {
                    "00": {
                        "KISS-ICP LiDAR": _metric(0.6),
                        "KISS-DAOGF": _metric(0.6),
                        "KISS-DAOGF/Robust MLP": _metric(7.0),
                    },
                    "06": {
                        "KISS-ICP LiDAR": _metric(1.5),
                        "KISS-DAOGF": _metric(1.0),
                        "KISS-DAOGF/Robust MLP": _metric(12.0),
                    },
                }
            }
        },
        "detection_quality_summary": [
            {
                "scenario": "GPS Dropout",
                "known_dropout_recall_pct": 100.0,
                "fallback_on_known_dropout_pct": 0.0,
                "false_fallback_pct": 22.0,
                "fallback_pct": 19.0,
            },
            {
                "scenario": "Gyro Bias",
                "known_dropout_recall_pct": 0.0,
                "fallback_on_known_dropout_pct": 0.0,
                "false_fallback_pct": 66.0,
                "fallback_pct": 66.0,
            },
        ],
    }

    summary = compute_risk_protection_summary(results, failure_threshold_m=2.0)
    daogf = next(row for row in summary["method_rows"] if row["method"] == "KISS-DAOGF")
    robust = next(row for row in summary["method_rows"] if row["method"] == "KISS-DAOGF/Robust MLP")

    assert daogf["worst_degradation_ate"] == 1.0
    assert daogf["degradation_failure_rate_pct"] == 0.0
    assert robust["worst_degradation_ate"] == 12.0
    assert robust["degradation_failure_rate_pct"] == 100.0
    assert summary["route_rows"]["GPS Dropout"]["known_dropout_recall_pct"] == 100.0
    assert summary["route_rows"]["Gyro Bias"]["protected_pct"] == 66.0


def test_summarize_dropout_episodes_tracks_contiguous_fault_protection():
    rows = summarize_dropout_episodes(
        {
            "GPS Dropout": {
                "30s/10s": {
                    "seq00": [
                        {"truth": "clean", "decision": "mlp"},
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "clean", "decision": "mlp"},
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "dropout", "decision": "fallback"},
                        {"truth": "dropout", "decision": "mlp"},
                    ],
                    "seq05": [
                        {"truth": "dropout", "decision": "known_dropout"},
                    ],
                }
            },
            "Clean": {
                "seq00": [
                    {"truth": "clean", "decision": "mlp"},
                    {"truth": "clean", "decision": "fallback"},
                ]
            },
        }
    )

    gps = next(row for row in rows if row["scenario"] == "GPS Dropout")
    clean = next(row for row in rows if row["scenario"] == "Clean")

    assert gps["episode_count"] == 3.0
    assert gps["dropout_frames"] == 6.0
    assert gps["fully_guarded_episodes"] == 2.0
    assert gps["episode_recall_pct"] == 100.0 * 2 / 3
    assert gps["frame_recall_pct"] == 100.0 * 4 / 6
    assert gps["misfallback_pct"] == 100.0 * 1 / 6
    assert gps["mlp_leak_pct"] == 100.0 * 1 / 6
    assert gps["max_misrouted_run_frames"] == 2.0
    assert clean["episode_count"] == 0.0
    assert clean["frame_recall_pct"] == 0.0


def test_render_risk_summary_table_contains_failure_rate_columns():
    summary = {
        "failure_threshold_m": 2.0,
        "method_rows": [
            {
                "method": "KISS-DAOGF",
                "mean_clean_ate": 0.49,
                "worst_clean_ate": 0.64,
                "mean_degradation_ate": 0.52,
                "worst_degradation_ate": 0.64,
                "degradation_failure_rate_pct": 0.0,
                "delta_worst_vs_kiss_pct": -10.0,
            }
        ],
    }

    table = render_risk_summary_table(summary)

    assert "Failure rate" in table
    assert "KISS-DAOGF" in table
    assert "-10.0" in table


def test_compute_summary_and_render_dropout_episode_table():
    results = {
        "clean": {},
        "degradation": {},
        "detection_quality_summary": [],
        "detection_decisions": {
            "GPS Dropout": {
                "30s/5s": {
                    "seq00": [
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "clean", "decision": "mlp"},
                    ]
                }
            }
        },
    }

    summary = compute_risk_protection_summary(results)
    table = render_dropout_episode_table(summary)

    assert summary["dropout_episode_rows"][0]["episode_count"] == 1.0
    assert "Dropout episode guard" in table
    assert "Frame recall" in table
    assert "Episode recall" in table
    assert "Max wrong-run" in table
    assert "100.0" in table


def test_baseline_status_rows_marks_missing_strong_baselines_as_pending():
    rows = baseline_status_rows(None)

    methods = {row["method"]: row for row in rows}
    assert methods["FAST-LIO2"]["status"] == "pending"
    assert methods["LIO-SAM"]["status"] == "pending"


def test_external_baseline_table_reports_mean_and_worst_ate():
    from msloc.reporting.external_baselines import render_external_baseline_table

    table = render_external_baseline_table(
        [
            {
                "method": "FAST-LIO2",
                "protocol": "short",
                "status": "reported",
                "mean_ate_sim3": 0.42,
                "worst_ate_sim3": 1.23,
                "notes": "imported",
            }
        ]
    )

    assert "Worst ATE(Sim3)" in table
    assert "0.42" in table
    assert "1.23" in table
