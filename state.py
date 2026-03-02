"""
NavigationState: Full 15-DOF state vector and helpers.

State vector X (15):
  [0:3]   position     [x, y, z]  metres (local NED)
  [3:6]   velocity     [vx, vy, vz]  m/s
  [6:10]  quaternion   [qw, qx, qy, qz]
  [10:13] gyro bias    [bgx, bgy, bgz]  rad/s
  [13:16] accel bias   [bax, bay, baz]  m/s^2
"""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class NavigationState:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    covariance: np.ndarray = field(default_factory=lambda: np.eye(15) * 0.1)
    timestamp: float = 0.0
    mode: str = "dead_reckoning"   # 'map_based', 'dead_reckoning', 'relocalization'

    def to_vector(self) -> np.ndarray:
        return np.concatenate([
            self.position,
            self.velocity,
            self.quaternion,
            self.gyro_bias,
            self.accel_bias,
        ])

    def from_vector(self, x: np.ndarray):
        self.position = x[0:3].copy()
        self.velocity = x[3:6].copy()
        q = x[6:10].copy()
        norm = np.linalg.norm(q)
        self.quaternion = q / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
        self.gyro_bias = x[10:13].copy()
        self.accel_bias = x[13:16].copy()

    @property
    def altitude(self) -> float:
        """Return AGL altitude (negative Z in NED is up, positive Z is down)."""
        return -self.position[2]

    def euler_angles(self) -> np.ndarray:
        """Return [roll, pitch, yaw] in radians from quaternion."""
        qw, qx, qy, qz = self.quaternion
        roll = np.arctan2(2*(qw*qx + qy*qz), 1 - 2*(qx**2 + qy**2))
        pitch = np.arcsin(np.clip(2*(qw*qy - qz*qx), -1, 1))
        yaw = np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy**2 + qz**2))
        return np.array([roll, pitch, yaw])
