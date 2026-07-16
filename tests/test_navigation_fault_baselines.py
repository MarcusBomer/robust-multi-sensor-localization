import numpy as np

from msloc.imu_lidar.navigation_fault import FaultMode
from msloc.imu_lidar.navigation_fault import classify_fault_mode
from msloc.imu_lidar.navigation_fault import measurement_noise_scale
from msloc.imu_lidar.navigation_fault import summarize_detection_classification_quality
from msloc.imu_lidar.navigation_fault import summarize_detection_quality


def test_classify_fault_mode_separates_oxts_dropout_from_icp_fault():
    dropout = np.array([0.01, 0.40, 0.3, 0.0, 0.01, 0.1])
    assert classify_fault_mode(dropout, icp_rmse=0.2) == FaultMode.IMU_DROPOUT

    icp_fault = np.array([0.40, 0.01, 3.0, 0.0, 0.40, 0.1])
    assert classify_fault_mode(icp_fault, icp_rmse=3.0) == FaultMode.ICP_FAULT

    nominal = np.array([0.40, 0.42, 0.2, 0.0, 0.40, 0.1])
    assert classify_fault_mode(nominal, icp_rmse=0.2) == FaultMode.NOMINAL


def test_measurement_noise_scale_is_continuous_and_fault_aware():
    nominal = np.array([0.40, 0.42, 0.2, 0.0, 0.40, 0.1])
    poor_icp = np.array([0.40, 0.42, 2.5, 0.0, 0.40, 0.1])
    dropout = np.array([0.01, 0.40, 0.2, 0.0, 0.01, 0.1])

    assert measurement_noise_scale(nominal, icp_rmse=0.2) == 1.0
    assert measurement_noise_scale(poor_icp, icp_rmse=2.5) > 1.0
    assert measurement_noise_scale(dropout, icp_rmse=0.2) < 1.0


def test_summarize_detection_quality_reports_dropouts_and_false_fallbacks():
    rows = summarize_detection_quality(
        {
            "Clean": {
                "seq00": [
                    {"truth": "clean", "decision": "mlp"},
                    {"truth": "clean", "decision": "fallback"},
                ]
            },
            "GPS Dropout": {
                "seq00": [
                    {"truth": "dropout", "decision": "known_dropout"},
                    {"truth": "dropout", "decision": "fallback"},
                ]
            },
        }
    )

    clean = next(row for row in rows if row["scenario"] == "Clean")
    dropout = next(row for row in rows if row["scenario"] == "GPS Dropout")

    assert clean["known_dropout_recall_pct"] == 0.0
    assert clean["false_fallback_pct"] == 50.0
    assert dropout["known_dropout_recall_pct"] == 50.0
    assert dropout["fallback_on_known_dropout_pct"] == 50.0


def test_summarize_detection_quality_accepts_condition_level_nesting():
    rows = summarize_detection_quality(
        {
            "GPS Dropout": {
                "30s/5s": {
                    "seq00": [
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "clean", "decision": "fallback"},
                    ],
                    "seq05": [
                        {"truth": "dropout", "decision": "known_dropout"},
                        {"truth": "dropout", "decision": "fallback"},
                    ],
                }
            }
        }
    )

    assert rows == [
        {
            "scenario": "GPS Dropout",
            "frames": 4.0,
            "known_dropout_recall_pct": 100.0 * 2 / 3,
            "fallback_on_known_dropout_pct": 100.0 * 1 / 3,
            "false_fallback_pct": 100.0,
            "fallback_pct": 50.0,
        }
    ]


def test_summarize_detection_classification_quality_reports_f1_confusion_and_auroc():
    summary = summarize_detection_classification_quality(
        {
            "Mixed": {
                "seq00": [
                    {
                        "truth": "gyro_bias",
                        "degradation": "gyro_bias",
                        "ood_score": 0.2,
                        "ood_threshold": 1.0,
                    },
                    {
                        "truth": "gyro_bias",
                        "degradation": "in_distribution",
                        "ood_score": 0.1,
                        "ood_threshold": 1.0,
                    },
                    {
                        "truth": "clean",
                        "degradation": "gyro_bias",
                        "ood_score": 0.3,
                        "ood_threshold": 1.0,
                    },
                    {
                        "truth": "clean",
                        "degradation": "in_distribution",
                        "ood_score": 0.1,
                        "ood_threshold": 1.0,
                    },
                    {
                        "truth": "unknown_ood",
                        "degradation": "unknown_ood",
                        "ood_score": 3.0,
                        "ood_threshold": 1.0,
                    },
                ]
            }
        },
        labels=["clean", "gyro_bias", "unknown_ood"],
    )

    gyro = next(row for row in summary["binary"] if row["label"] == "gyro_bias")
    assert gyro["precision_pct"] == 50.0
    assert gyro["recall_pct"] == 50.0
    assert gyro["f1_pct"] == 50.0
    assert summary["confusion_matrix"]["gyro_bias"]["gyro_bias"] == 1
    assert summary["confusion_matrix"]["clean"]["gyro_bias"] == 1
    assert summary["ood_auroc_pct"] == 100.0


def test_summarize_detection_classification_quality_keeps_dynamic_labels_unique():
    summary = summarize_detection_classification_quality(
        {
            "LiDAR": [
                {
                    "truth": "lidar_geometry_degraded",
                    "degradation": "lidar_geometry_degraded",
                }
            ]
        },
        labels=["clean"],
    )

    assert summary["labels"].count("lidar_geometry_degraded") == 1
    row = next(row for row in summary["binary"] if row["label"] == "lidar_geometry_degraded")
    assert row["precision_pct"] == 100.0
    assert row["recall_pct"] == 100.0
    assert row["f1_pct"] == 100.0
