"""
ExtendedKalmanFilter: 15-DOF EKF for drone navigation.

State: [position(3), velocity(3), quaternion(4), gyro_bias(3), accel_bias(3)]

Propagation: IMU-based motion model
Correction measurements:
  - Camera pose (6-DOF)
  - Laser altitude (1-DOF)
  - GPS position + velocity (6-DOF)
  - Barometer altitude (1-DOF)
"""
import logging
import time
from typing import Optional

import numpy as np

from .state import NavigationState

logger = logging.getLogger(__name__)

GRAVITY = 9.81  # m/s^2


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to 3×3 rotation matrix (body→world)."""
    qw, qx, qy, qz = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(qy**2+qz**2),   2*(qx*qy-qw*qz),     2*(qx*qz+qw*qy)],
        [2*(qx*qy+qw*qz),       1 - 2*(qx**2+qz**2), 2*(qy*qz-qw*qx)],
        [2*(qx*qz-qw*qy),       2*(qy*qz+qw*qx),     1 - 2*(qx**2+qy**2)],
    ])


def skew(v: np.ndarray) -> np.ndarray:
    """3×3 skew-symmetric matrix from a 3-vector."""
    return np.array([
        [0,    -v[2],  v[1]],
        [v[2],  0,    -v[0]],
        [-v[1], v[0],  0   ],
    ])


class ExtendedKalmanFilter:
    """
    15-DOF EKF.  All operations are in NED (North-East-Down) frame.
    """

    STATE_DIM = 15

    def __init__(self, config: dict):
        self.config = config
        self.state = NavigationState()
        self._init_covariance(config)
        self._init_process_noise(config)
        self._init_measurement_noise(config)
        self._last_imu_time: Optional[float] = None
        logger.info("EKF initialised (15-DOF)")

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_covariance(self, config: dict):
        ic = config.get("ekf", {}).get("initial_covariance", {})
        P = np.zeros((self.STATE_DIM, self.STATE_DIM))
        P[0:3, 0:3] = np.eye(3) * ic.get("position", 10.0)
        P[3:6, 3:6] = np.eye(3) * ic.get("velocity", 1.0)
        P[6:10, 6:10] = np.eye(4) * ic.get("orientation", 0.1)
        P[10:13, 10:13] = np.eye(3) * ic.get("gyro_bias", 0.01)
        P[13:16, 13:16] = np.eye(3) * ic.get("accel_bias", 0.1)
        self.state.covariance = P

    def _init_process_noise(self, config: dict):
        pn = config.get("ekf", {}).get("process_noise", {})
        Q = np.zeros((self.STATE_DIM, self.STATE_DIM))
        Q[0:3, 0:3] = np.eye(3) * pn.get("position", 0.01)
        Q[3:6, 3:6] = np.eye(3) * pn.get("velocity", 0.1)
        Q[6:10, 6:10] = np.eye(4) * pn.get("orientation", 0.01)
        Q[10:13, 10:13] = np.eye(3) * pn.get("gyro_bias", 1e-4)
        Q[13:16, 13:16] = np.eye(3) * pn.get("accel_bias", 1e-3)
        self._Q = Q

    def _init_measurement_noise(self, config: dict):
        mn = config.get("ekf", {}).get("measurement_noise", {})
        self._R_camera = np.eye(6) * mn.get("camera_pose", 0.5)
        self._R_laser = np.array([[mn.get("laser_altitude", 0.15) ** 2]])
        self._R_gps_pos = np.eye(3) * mn.get("gps_position", 2.0) ** 2
        self._R_gps_vel = np.eye(3) * 0.1
        self._R_baro = np.array([[mn.get("barometer", 0.5) ** 2]])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialise(self, position: np.ndarray, quaternion: Optional[np.ndarray] = None):
        """Set initial position (and optionally orientation)."""
        self.state.position = position.copy()
        if quaternion is not None:
            self.state.quaternion = quaternion / np.linalg.norm(quaternion)
        self._last_imu_time = time.monotonic()
        logger.info(f"EKF initialised at position {position}")

    def propagate(self, accel_body: np.ndarray, gyro_body: np.ndarray, timestamp: float):
        """
        IMU propagation step.
        accel_body: accelerometer reading (m/s^2), body frame
        gyro_body:  gyroscope reading (rad/s), body frame
        """
        if self._last_imu_time is None:
            self._last_imu_time = timestamp
            return

        dt = timestamp - self._last_imu_time
        if dt <= 0 or dt > 0.1:   # reject stale / large gaps
            self._last_imu_time = timestamp
            return
        self._last_imu_time = timestamp

        # Remove estimated biases
        omega = gyro_body - self.state.gyro_bias
        accel = accel_body - self.state.accel_bias

        # Rotation matrix body → world
        R = quat_to_rotation(self.state.quaternion)

        # Specific force in world frame (subtract gravity)
        accel_world = R @ accel + np.array([0, 0, GRAVITY])   # NED: +Z is down

        # Integrate position and velocity
        self.state.position += self.state.velocity * dt + 0.5 * accel_world * dt**2
        self.state.velocity += accel_world * dt

        # Integrate quaternion (small angle approximation)
        omega_norm = np.linalg.norm(omega)
        if omega_norm > 1e-8:
            axis = omega / omega_norm
            angle = omega_norm * dt
            dq = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
        else:
            dq = np.array([1.0, 0.0, 0.0, 0.0])
        self.state.quaternion = quat_multiply(self.state.quaternion, dq)
        norm = np.linalg.norm(self.state.quaternion)
        self.state.quaternion /= norm

        # Propagate covariance: P = F P F^T + Q
        F = self._state_transition_jacobian(accel, omega, R, dt)
        P = self.state.covariance
        self.state.covariance = F @ P @ F.T + self._Q * dt
        self.state.timestamp = timestamp

    def correct_with_laser(self, altitude_m: float, timestamp: float):
        """
        Measurement update using laser altimeter.
        altitude_m: AGL altitude in metres.
        In NED, z = -altitude.
        """
        z_meas = np.array([-altitude_m])   # measured z
        z_pred = np.array([self.state.position[2]])

        H = np.zeros((1, self.STATE_DIM))
        H[0, 2] = 1.0   # dz/dz

        self._ekf_update(z_meas, z_pred, H, self._R_laser)

    def correct_with_camera_pose(self, position: np.ndarray, quaternion: np.ndarray,
                                  timestamp: float, noise_scale: float = 1.0):
        """
        Measurement update using 6-DOF pose from map matching.
        position:   [x,y,z] metres
        quaternion: [qw,qx,qy,qz]
        """
        # Position part
        z_meas_pos = position
        z_pred_pos = self.state.position

        H_pos = np.zeros((3, self.STATE_DIM))
        H_pos[0:3, 0:3] = np.eye(3)

        R_pos = self._R_camera[0:3, 0:3] * noise_scale
        self._ekf_update(z_meas_pos, z_pred_pos, H_pos, R_pos)

        # Orientation part (simplified: update via quaternion error)
        q_err = quat_multiply(quaternion, np.array([
            self.state.quaternion[0],
            -self.state.quaternion[1],
            -self.state.quaternion[2],
            -self.state.quaternion[3],
        ]))
        # Small angle: extract rotation vector from quaternion error
        z_meas_att = q_err[1:4] * 2   # approximate axis-angle
        z_pred_att = np.zeros(3)

        H_att = np.zeros((3, self.STATE_DIM))
        H_att[0:3, 6:9] = np.eye(3)   # approximate

        R_att = self._R_camera[3:6, 3:6] * noise_scale
        self._ekf_update(z_meas_att, z_pred_att, H_att, R_att)

    def correct_with_gps(self, position_ned: np.ndarray, velocity_ned: np.ndarray,
                          timestamp: float):
        """Measurement update using GPS position and velocity."""
        # Position
        H_pos = np.zeros((3, self.STATE_DIM))
        H_pos[0:3, 0:3] = np.eye(3)
        self._ekf_update(position_ned, self.state.position, H_pos, self._R_gps_pos)
        # Velocity
        H_vel = np.zeros((3, self.STATE_DIM))
        H_vel[0:3, 3:6] = np.eye(3)
        self._ekf_update(velocity_ned, self.state.velocity, H_vel, self._R_gps_vel)

    def correct_with_baro(self, altitude_m: float, timestamp: float):
        """Redundant altitude correction from barometer."""
        z_meas = np.array([-altitude_m])
        z_pred = np.array([self.state.position[2]])
        H = np.zeros((1, self.STATE_DIM))
        H[0, 2] = 1.0
        self._ekf_update(z_meas, z_pred, H, self._R_baro * 4)   # lower trust than laser

    @property
    def covariance_trace(self) -> float:
        return float(np.trace(self.state.covariance[0:9, 0:9]))

    # ------------------------------------------------------------------
    # Internal EKF mechanics
    # ------------------------------------------------------------------

    def _ekf_update(self, z: np.ndarray, h: np.ndarray, H: np.ndarray, R: np.ndarray):
        """Generic EKF measurement update."""
        P = self.state.covariance
        S = H @ P @ H.T + R
        try:
            K = P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            logger.warning("EKF: singular innovation covariance, skipping update")
            return

        innovation = z - h
        delta_x = K @ innovation

        # Apply correction to state
        self.state.position += delta_x[0:3]
        self.state.velocity += delta_x[3:6]
        dq = np.array([1.0, *delta_x[6:9]])
        dq /= np.linalg.norm(dq)
        self.state.quaternion = quat_multiply(self.state.quaternion, dq)
        self.state.quaternion /= np.linalg.norm(self.state.quaternion)
        self.state.gyro_bias += delta_x[10:13]
        self.state.accel_bias += delta_x[13:16]

        # Joseph form covariance update for numerical stability
        I_KH = np.eye(self.STATE_DIM) - K @ H
        self.state.covariance = I_KH @ P @ I_KH.T + K @ R @ K.T

    def _state_transition_jacobian(self, accel: np.ndarray, omega: np.ndarray,
                                    R: np.ndarray, dt: float) -> np.ndarray:
        """Approximate linearised state transition Jacobian F (15×15)."""
        F = np.eye(self.STATE_DIM)

        # d(position)/d(velocity)
        F[0:3, 3:6] = np.eye(3) * dt

        # d(velocity)/d(quaternion) — approximate via skew of accel
        F[3:6, 6:9] = -R @ skew(accel) * 2 * dt

        # d(velocity)/d(accel_bias)
        F[3:6, 13:16] = -R * dt

        # d(quaternion)/d(gyro_bias)
        F[6:9, 10:13] = -0.5 * np.eye(3) * dt

        return F
