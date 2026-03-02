"""
IMUDriver: Interface to a physical or simulated IMU.

Real hardware: override _read_hardware() to call your SDK.
Simulation: injects synthetic data with configurable noise.
"""
import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

from .sensor_data import IMUData

logger = logging.getLogger(__name__)


class IMUDriver:
    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        self.rate_hz: float = config.get("rate_hz", 200)
        self.accel_noise: float = config.get("accel_noise_std", 0.01)
        self.gyro_noise: float = config.get("gyro_noise_std", 0.001)
        self._callback: Optional[Callable] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self, callback: Callable):
        self._callback = callback
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="imu_driver")
        self._thread.start()
        logger.info(f"IMUDriver started at {self.rate_hz} Hz (sim={self.simulation})")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self):
        dt = 1.0 / self.rate_hz
        while self._running:
            t0 = time.monotonic()
            data = self._read()
            if data and self._callback:
                self._callback(data)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read(self) -> Optional[IMUData]:
        if self.simulation:
            return self._simulate()
        return self._read_hardware()

    def _simulate(self) -> IMUData:
        """Generate synthetic IMU data (hover approximation + noise)."""
        accel = np.array([0.0, 0.0, -9.81]) + np.random.normal(0, self.accel_noise, 3)
        gyro = np.zeros(3) + np.random.normal(0, self.gyro_noise, 3)
        return IMUData(
            timestamp=time.monotonic(),
            accel=accel,
            gyro=gyro,
        )

    def _read_hardware(self) -> Optional[IMUData]:
        """
        Override this method for real hardware.
        Example: read from /dev/spidev or ROS2 topic.
        """
        raise NotImplementedError(
            "IMUDriver._read_hardware() must be implemented for real hardware. "
            "Use simulation=True for testing."
        )
