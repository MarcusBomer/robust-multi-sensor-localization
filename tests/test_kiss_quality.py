import numpy as np

from msloc.imu_lidar.kiss_quality import KissRegistrationQuality
from msloc.imu_lidar.kiss_quality import estimate_registration_quality
from msloc.imu_lidar.kiss_quality import quality_records_to_arrays


def test_estimate_registration_quality_reports_full_fitness_for_aligned_points():
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    map_points = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    pose = np.eye(4)
    pose[0, 3] = 1.0

    quality = estimate_registration_quality(
        source,
        map_points,
        pose,
        max_correspondence_distance=0.2,
    )

    assert quality.registration_rmse == 0.0
    assert quality.fitness == 1.0
    assert quality.inlier_ratio == 1.0
    assert quality.correspondences == 2.0


def test_estimate_registration_quality_reports_partial_correspondence_ratio():
    source = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    map_points = np.array([[0.0, 0.0, 0.0]])

    quality = estimate_registration_quality(
        source,
        map_points,
        np.eye(4),
        max_correspondence_distance=0.5,
    )

    assert quality.registration_rmse == 0.0
    assert quality.fitness == 0.5
    assert quality.inlier_ratio == 0.5
    assert quality.correspondences == 1.0


def test_estimate_registration_quality_ignores_nonfinite_inputs():
    source = np.array([[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]])
    map_points = np.array([[0.0, 0.0, 0.0], [np.nan, 1.0, 0.0]])
    pose = np.eye(4)

    quality = estimate_registration_quality(
        source,
        map_points,
        pose,
        max_correspondence_distance=0.5,
    )

    assert quality.registration_rmse == 0.0
    assert quality.fitness == 1.0
    assert quality.correspondences == 1.0


def test_estimate_registration_quality_returns_empty_for_extreme_pose(recwarn):
    pose = np.eye(4) * 1.0e308

    quality = estimate_registration_quality(
        np.array([[1.0e308, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        pose,
        max_correspondence_distance=0.5,
    )

    assert np.isnan(quality.registration_rmse)
    assert quality.correspondences == 0.0
    assert len(recwarn) == 0


def test_quality_records_to_arrays_exports_expected_cache_fields():
    records = [
        KissRegistrationQuality.empty(),
        KissRegistrationQuality(
            registration_rmse=0.2,
            fitness=0.8,
            inlier_ratio=0.8,
            correspondences=40.0,
            condition_number=10.0,
            covariance_trace=0.01,
        ),
    ]

    arrays = quality_records_to_arrays(records)

    assert sorted(arrays) == [
        "condition_number",
        "correspondences",
        "covariance_trace",
        "fitness",
        "inlier_ratio",
        "registration_rmse",
    ]
    assert np.isnan(arrays["registration_rmse"][0])
    assert arrays["fitness"][1] == 0.8
