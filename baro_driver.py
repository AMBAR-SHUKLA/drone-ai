"""
BaroDriver: Barometric altimeter driver.
"""
import logging
import threading
import time
from typing import Callable, Optional
import numpy as np
from .sensor_data import BaroData

logger = logging.getLogger(__name__)

class BaroDriver:
    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        self.rate_hz: float = config.get("rate_hz", 50)
        self.noise: float = config.get("noise_std", 0.5)
        self._true_alt = 30.0
        self._callback: Optional[Callable] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self, callback: Callable):
        self._callback = callback
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="baro_driver")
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
                noisy_alt = self._true_alt + np.random.normal(0, self.noise)
                data = BaroData(timestamp=time.monotonic(), altitude_m=noisy_alt)
            else:
                data = self._read_hardware()
            if data and self._callback:
                self._callback(data)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read_hardware(self) -> Optional[BaroData]:
        raise NotImplementedError("BaroDriver._read_hardware() not implemented")
