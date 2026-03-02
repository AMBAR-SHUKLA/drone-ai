"""
Sensor data container dataclasses shared across the navigation stack.
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class IMUData:
    timestamp: float                     # seconds (monotonic)
    accel: np.ndarray                    # [ax, ay, az] m/s^2 (body frame)
    gyro: np.ndarray                     # [gx, gy, gz] rad/s (body frame)
    temperature: float = 25.0           # °C


@dataclass
class CameraFrame:
    timestamp: float
    image: np.ndarray                    # HxWx3 uint8 BGR
    frame_id: int = 0


@dataclass
class LaserData:
    timestamp: float
    altitude_m: float                    # meters above ground (AGL)
    valid: bool = True


@dataclass
class BaroData:
    timestamp: float
    altitude_m: float                    # meters (absolute, MSL)
    pressure_pa: float = 101325.0


@dataclass
class MagData:
    timestamp: float
    field: np.ndarray                    # [mx, my, mz] normalised


@dataclass
class GPSData:
    timestamp: float
    lat: float                           # degrees
    lon: float                           # degrees
    alt: float                           # meters MSL
    velocity: np.ndarray                 # [vx, vy, vz] m/s NED
    fix_type: int = 3                    # 0=no fix, 3=3D fix
    hdop: float = 1.0


@dataclass
class PoseEstimate:
    timestamp: float
    position: np.ndarray                 # [x, y, z] meters (local NED or ENU)
    velocity: np.ndarray                 # [vx, vy, vz] m/s
    quaternion: np.ndarray               # [qw, qx, qy, qz]
    covariance: np.ndarray               # 9x9 or 15x15 covariance matrix
    source: str = "ekf"                  # 'ekf', 'map', 'gps'
