import numpy as np
import pytest

from msloc.imu_lidar.ood import MahalanobisOOD


def test_mahalanobis_ood_flags_far_point():
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 0.1, size=(64, 3))

    detector = MahalanobisOOD.fit(X, quantile=0.95)

    assert not detector.is_ood(np.array([0.02, -0.01, 0.03]))
    assert detector.is_ood(np.array([4.0, 4.0, 4.0]))


def test_mahalanobis_ood_rejects_bad_shapes():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    detector = MahalanobisOOD.fit(X)

    with pytest.raises(ValueError, match="expected feature dimension"):
        detector.score(np.array([1.0, 2.0, 3.0]))

    with pytest.raises(ValueError, match="expected shape"):
        detector.score_many(np.array([[1.0, 2.0, 3.0]]))
