"""
Unit tests for the Extended Kalman Filter.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.state_estimation.ekf import ExtendedKalmanFilter, quat_multiply, quat_to_rotation
from src.state_estimation.state import NavigationState

DEFAULT_CONFIG = {
    "ekf": {
        "initial_covariance": {"position": 10.0, "velocity": 1.0,
                                "orientation": 0.1, "gyro_bias": 0.01, "accel_bias": 0.1},
        "process_noise": {"position": 0.01, "velocity": 0.1, "orientation": 0.01,
                          "gyro_bias": 1e-4, "accel_bias": 1e-3},
        "measurement_noise": {"camera_pose": 0.5, "laser_altitude": 0.15,
                              "gps_position": 2.0, "barometer": 0.5},
    }
}


def make_ekf():
    ekf = ExtendedKalmanFilter(DEFAULT_CONFIG)
    ekf.initialise(np.array([0.0, 0.0, -30.0]))
    return ekf


class TestQuatUtils:
    def test_identity_multiply(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        result = quat_multiply(q, q)
        assert np.allclose(result, q, atol=1e-6)

    def test_rotation_matrix_identity(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        R = quat_to_rotation(q)
        assert np.allclose(R, np.eye(3), atol=1e-6)

    def test_rotation_matrix_orthogonal(self):
        q = np.array([0.7071, 0.7071, 0.0, 0.0])
        q /= np.linalg.norm(q)
        R = quat_to_rotation(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)


class TestEKFPropagation:
    def test_initialise(self):
        ekf = make_ekf()
        assert np.allclose(ekf.state.position, [0, 0, -30])
        assert np.allclose(ekf.state.velocity, [0, 0, 0], atol=1e-6)

    def test_propagate_zero_accel(self):
        import time
        ekf = make_ekf()
        t0 = time.monotonic()
        # Gravity-only accel (hover): drone should stay approximately in place
        for i in range(10):
            ekf.propagate(np.array([0.0, 0.0, -9.81]), np.zeros(3), t0 + i * 0.005)
        # Position should not drift much with balanced accel
        assert np.linalg.norm(ekf.state.velocity) < 1.0

    def test_covariance_positive_definite(self):
        import time
        ekf = make_ekf()
        t0 = time.monotonic()
        for i in range(20):
            ekf.propagate(np.array([0.0, 0.0, -9.81]), np.zeros(3), t0 + i * 0.005)
        eigvals = np.linalg.eigvals(ekf.state.covariance)
        assert np.all(eigvals > -1e-6), "Covariance not positive semi-definite"

    def test_covariance_grows_without_corrections(self):
        import time
        ekf = make_ekf()
        t0 = time.monotonic()
        initial_trace = np.trace(ekf.state.covariance)
        for i in range(100):
            ekf.propagate(np.array([0.0, 0.0, -9.81]), np.zeros(3), t0 + i * 0.005)
        final_trace = np.trace(ekf.state.covariance)
        assert final_trace >= initial_trace, "Covariance should grow without measurements"


class TestEKFCorrections:
    def test_laser_altitude_correction(self):
        import time
        ekf = make_ekf()
        ekf.state.position = np.array([0.0, 0.0, -25.0])   # 25 m alt
        ekf.correct_with_laser(30.0, time.monotonic())      # laser says 30 m
        # After correction, altitude should move toward 30 m
        new_alt = -ekf.state.position[2]
        assert new_alt > 25.0, "Altitude should increase toward measurement"
        assert new_alt <= 30.5, "Altitude should not overshoot"

    def test_camera_pose_correction(self):
        import time
        ekf = make_ekf()
        initial_pos = ekf.state.position.copy()
        target_pos = np.array([10.0, 5.0, -30.0])
        q = np.array([1.0, 0.0, 0.0, 0.0])
        ekf.correct_with_camera_pose(target_pos, q, time.monotonic())
        # Position should move toward target
        dist_after = np.linalg.norm(ekf.state.position - target_pos)
        dist_before = np.linalg.norm(initial_pos - target_pos)
        assert dist_after < dist_before, "Correction should move state toward measurement"


class TestNavigationState:
    def test_altitude_property(self):
        state = NavigationState()
        state.position = np.array([0.0, 0.0, -42.0])
        assert abs(state.altitude - 42.0) < 1e-9

    def test_vector_roundtrip(self):
        state = NavigationState()
        state.position = np.array([1.0, 2.0, 3.0])
        state.velocity = np.array([0.1, 0.2, 0.3])
        v = state.to_vector()
        state2 = NavigationState()
        state2.from_vector(v)
        assert np.allclose(state2.position, state.position)
        assert np.allclose(state2.velocity, state.velocity)

    def test_euler_angles(self):
        state = NavigationState()
        # Identity quaternion → zero euler angles
        rpy = state.euler_angles()
        assert np.allclose(rpy, [0, 0, 0], atol=1e-6)
