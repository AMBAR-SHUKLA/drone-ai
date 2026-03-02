"""
LaserDriver: Interface to a laser distance finder (altimeter).
"""
import logging
import threading
import time
from typing import Callable, Optional
import numpy as np
from .sensor_data import LaserData

logger = logging.getLogger(__name__)


class LaserDriver:
    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        self.rate_hz: float = config.get("rate_hz", 50)
        self.accuracy: float = config.get("accuracy_m", 0.15)
        self._true_altitude = 30.0       # metres (simulation ground truth)
        self._callback: Optional[Callable] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self, callback: Callable):
        self._callback = callback
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="laser_driver")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def set_simulated_altitude(self, alt: float):
        """Allow the simulator to update ground truth altitude."""
        self._true_altitude = alt

    def _loop(self):
        dt = 1.0 / self.rate_hz
        while self._running:
            t0 = time.monotonic()
            data = self._simulate() if self.simulation else self._read_hardware()
            if data and self._callback:
                self._callback(data)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _simulate(self) -> LaserData:
        noisy_alt = self._true_altitude + np.random.normal(0, self.accuracy)
        return LaserData(timestamp=time.monotonic(), altitude_m=max(0.0, noisy_alt))

    def _read_hardware(self) -> Optional[LaserData]:
        raise NotImplementedError("LaserDriver._read_hardware() not implemented")
