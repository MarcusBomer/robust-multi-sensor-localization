import numpy as np

from msloc.imu_lidar.gyro_bias import GyroBiasState, rolling_gyro_bias_estimates
from msloc.imu_lidar.rotation import rotvec_to_matrix


def test_rolling_gyro_bias_estimates_detect_persistent_rotation_innovation():
    dt = 0.1
    bias = np.array([0.0, 0.0, 0.05])
    R_imu = [np.eye(3) for _ in range(6)]
    R_lidar = [rotvec_to_matrix(bias * dt) for _ in range(6)]

    estimates = rolling_gyro_bias_estimates(R_imu, R_lidar, [dt] * 6, window=4)

    assert estimates[-1].score_rad_s > 0.049
    assert np.allclose(estimates[-1].bias_rad_s, bias, atol=1e-6)


def test_gyro_bias_state_corrects_navigation_rotation_increment():
    dt = 0.1
    bias = np.array([0.0, 0.0, 0.05])
    state = GyroBiasState(update_gain=1.0)

    state.update(bias)
    corrected = state.correct_rotation(np.eye(3), dt)

    assert np.allclose(corrected, rotvec_to_matrix(bias * dt), atol=1e-9)
