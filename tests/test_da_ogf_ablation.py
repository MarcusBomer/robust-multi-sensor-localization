import numpy as np

from msloc.imu_lidar.robust_training import is_velocity_dropout_signature
from msloc.imu_lidar.robust_training import summarize_ablation_results


def test_velocity_dropout_signature_requires_stopped_oxts_and_moving_icp():
    assert is_velocity_dropout_signature(np.array([0.01, 0.35, 0.4, 0.0, 0.01, 0.1]))
    assert not is_velocity_dropout_signature(np.array([0.20, 0.35, 0.4, 0.0, 0.01, 0.1]))
    assert not is_velocity_dropout_signature(np.array([0.01, 0.05, 0.4, 0.0, 0.01, 0.1]))
    assert not is_velocity_dropout_signature(np.array([0.01, 0.35, 0.4, 0.0, 0.20, 0.1]))


def test_summarize_ablation_results_averages_conditions_and_fallbacks():
    results = {
        "by_condition": {
            "Velocity Noise": {
                "Clean": {
                    "00": {
                        "clean_mlp": {"ate_sim3": 2.0},
                        "da_ogf": {"ate_sim3": 1.0, "fallback_rate": 0.25},
                    },
                    "05": {
                        "clean_mlp": {"ate_sim3": 4.0},
                        "da_ogf": {"ate_sim3": 3.0, "fallback_rate": 0.75},
                    },
                }
            }
        }
    }

    rows = summarize_ablation_results(
        results,
        scenario_groups={"Clean": [("Velocity Noise", "Clean")]},
        methods=["clean_mlp", "da_ogf"],
        sequences=["00", "05"],
        fallback_method="da_ogf",
    )

    assert rows == [
        {
            "scenario": "Clean",
            "clean_mlp": 3.0,
            "da_ogf": 2.0,
            "delta_vs_clean_pct": -33.33333333333333,
            "fallback_pct": 50.0,
        }
    ]
