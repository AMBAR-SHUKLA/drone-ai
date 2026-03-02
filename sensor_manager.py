"""
SensorManager: Reads, synchronises, and distributes sensor data
to the rest of the navigation stack.

In a real deployment each driver runs in its own thread / ROS2 node.
Here we provide a clean interface that either calls real hardware
drivers or accepts injected data for simulation / unit tests.
"""
import logging
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Optional

from .sensor_data import IMUData, CameraFrame, LaserData, BaroData, MagData, GPSData
from .imu_driver import IMUDriver
from .camera_driver import CameraDriver
from .laser_driver import LaserDriver
from .baro_driver import BaroDriver
from .mag_driver import MagDriver
from .gps_driver import GPSDriver

logger = logging.getLogger(__name__)


class SensorManager:
    """
    Central hub that owns all sensor drivers and exposes:
      - Latest reading accessors (get_latest_imu, etc.)
      - Callback registration for real-time consumers
    """

    QUEUE_SIZE = 200

    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        self._lock = threading.Lock()

        # Circular buffers for each sensor
        self._imu_buf: Deque[IMUData] = deque(maxlen=self.QUEUE_SIZE)
        self._cam_buf: Deque[CameraFrame] = deque(maxlen=10)
        self._laser_buf: Deque[LaserData] = deque(maxlen=self.QUEUE_SIZE)
        self._baro_buf: Deque[BaroData] = deque(maxlen=self.QUEUE_SIZE)
        self._mag_buf: Deque[MagData] = deque(maxlen=self.QUEUE_SIZE)
        self._gps_buf: Deque[GPSData] = deque(maxlen=50)

        # Registered callbacks
        self._imu_callbacks: list[Callable] = []
        self._cam_callbacks: list[Callable] = []

        # Instantiate drivers
        sc = config.get("sensors", {})
        self._imu = IMUDriver(sc.get("imu", {}), simulation=simulation)
        self._camera = CameraDriver(sc.get("camera", {}), simulation=simulation)
        self._laser = LaserDriver(sc.get("laser", {}), simulation=simulation)
        self._baro = BaroDriver(sc.get("barometer", {}), simulation=simulation)
        self._mag = MagDriver(sc.get("magnetometer", {}), simulation=simulation)
        self._gps = GPSDriver(sc.get("gps", {}), simulation=simulation)

        self._running = False
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Start all sensor driver threads."""
        self._running = True
        self._imu.start(callback=self._on_imu)
        self._camera.start(callback=self._on_camera)
        self._laser.start(callback=self._on_laser)
        self._baro.start(callback=self._on_baro)
        self._mag.start(callback=self._on_mag)
        if self.config.get("sensors", {}).get("gps", {}).get("enabled", False):
            self._gps.start(callback=self._on_gps)
        logger.info("SensorManager started")

    def stop(self):
        """Stop all sensor driver threads."""
        self._running = False
        self._imu.stop()
        self._camera.stop()
        self._laser.stop()
        self._baro.stop()
        self._mag.stop()
        self._gps.stop()
        logger.info("SensorManager stopped")

    # ------------------------------------------------------------------
    # Internal callbacks (called from driver threads)
    # ------------------------------------------------------------------

    def _on_imu(self, data: IMUData):
        with self._lock:
            self._imu_buf.append(data)
        for cb in self._imu_callbacks:
            cb(data)

    def _on_camera(self, frame: CameraFrame):
        with self._lock:
            self._cam_buf.append(frame)
        for cb in self._cam_callbacks:
            cb(frame)

    def _on_laser(self, data: LaserData):
        with self._lock:
            self._laser_buf.append(data)

    def _on_baro(self, data: BaroData):
        with self._lock:
            self._baro_buf.append(data)

    def _on_mag(self, data: MagData):
        with self._lock:
            self._mag_buf.append(data)

    def _on_gps(self, data: GPSData):
        with self._lock:
            self._gps_buf.append(data)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_latest_imu(self) -> Optional[IMUData]:
        with self._lock:
            return self._imu_buf[-1] if self._imu_buf else None

    def get_latest_camera(self) -> Optional[CameraFrame]:
        with self._lock:
            return self._cam_buf[-1] if self._cam_buf else None

    def get_latest_laser(self) -> Optional[LaserData]:
        with self._lock:
            return self._laser_buf[-1] if self._laser_buf else None

    def get_latest_baro(self) -> Optional[BaroData]:
        with self._lock:
            return self._baro_buf[-1] if self._baro_buf else None

    def get_latest_mag(self) -> Optional[MagData]:
        with self._lock:
            return self._mag_buf[-1] if self._mag_buf else None

    def get_latest_gps(self) -> Optional[GPSData]:
        with self._lock:
            return self._gps_buf[-1] if self._gps_buf else None

    # ------------------------------------------------------------------
    # Callback registration
    # ------------------------------------------------------------------

    def register_imu_callback(self, cb: Callable):
        self._imu_callbacks.append(cb)

    def register_camera_callback(self, cb: Callable):
        self._cam_callbacks.append(cb)
