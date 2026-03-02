"""
GPSDriver: Optional GPS driver.
"""
import logging
import threading
import time
from typing import Callable, Optional
import numpy as np
from .sensor_data import GPSData

logger = logging.getLogger(__name__)

class GPSDriver:
    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        self.enabled: bool = config.get("enabled", False)
        self.rate_hz: float = config.get("rate_hz", 10)
        self.pos_noise: float = config.get("position_noise_std", 2.0)
        self._callback: Optional[Callable] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        # Simulated home position
        self._home_lat = 37.7749
        self._home_lon = -122.4194
        self._home_alt = 50.0

    def start(self, callback: Callable):
        if not self.enabled:
            logger.info("GPS disabled by config")
            return
        self._callback = callback
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gps_driver")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self):
        dt = 1.0 / self.rate_hz
        while self._running:
            t0 = time.monotonic()
            if self.simulation:
                noise = np.random.normal(0, self.pos_noise / 111_000)  # convert m → deg approx
                data = GPSData(
                    timestamp=time.monotonic(),
                    lat=self._home_lat + noise,
                    lon=self._home_lon + noise,
                    alt=self._home_alt + np.random.normal(0, self.pos_noise),
                    velocity=np.zeros(3),
                    fix_type=3,
                )
            else:
                data = self._read_hardware()
            if data and self._callback:
                self._callback(data)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read_hardware(self) -> Optional[GPSData]:
        raise NotImplementedError("GPSDriver._read_hardware() not implemented")
