"""
CameraDriver: Interface to a physical or simulated camera.

Real hardware: override _read_hardware() or use OpenCV VideoCapture.
Simulation: provides synthetic checkerboard frames.
"""
import logging
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from .sensor_data import CameraFrame

logger = logging.getLogger(__name__)


class CameraDriver:
    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        self.fps: float = config.get("fps", 60)
        self.width: int = config.get("width", 1280)
        self.height: int = config.get("height", 720)
        self._callback: Optional[Callable] = None
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._frame_id = 0

    def start(self, callback: Callable):
        self._callback = callback
        if not self.simulation:
            device = self.config.get("device", 0)
            self._cap = cv2.VideoCapture(device)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera_driver")
        self._thread.start()
        logger.info(f"CameraDriver started at {self.fps} FPS (sim={self.simulation})")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()

    def _loop(self):
        dt = 1.0 / self.fps
        while self._running:
            t0 = time.monotonic()
            frame = self._read()
            if frame and self._callback:
                self._callback(frame)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read(self) -> Optional[CameraFrame]:
        if self.simulation:
            return self._simulate()
        return self._read_hardware()

    def _simulate(self) -> CameraFrame:
        """Generate a synthetic textured frame for testing feature extraction."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Draw a checkerboard + random blobs as fake terrain features
        square = 80
        for r in range(0, self.height, square):
            for c in range(0, self.width, square):
                if (r // square + c // square) % 2 == 0:
                    img[r:r+square, c:c+square] = 200
        # Add random noise blobs
        rng = np.random.default_rng(int(time.monotonic() * 1000) % 2**31)
        for _ in range(50):
            cx = rng.integers(0, self.width)
            cy = rng.integers(0, self.height)
            r = rng.integers(5, 20)
            color = rng.integers(50, 255, 3).tolist()
            cv2.circle(img, (cx, cy), r, color, -1)
        self._frame_id += 1
        return CameraFrame(
            timestamp=time.monotonic(),
            image=img,
            frame_id=self._frame_id,
        )

    def _read_hardware(self) -> Optional[CameraFrame]:
        """Read a frame from OpenCV VideoCapture."""
        if self._cap is None or not self._cap.isOpened():
            logger.error("Camera not opened")
            return None
        ret, frame = self._cap.read()
        if not ret:
            logger.warning("Camera frame grab failed")
            return None
        self._frame_id += 1
        return CameraFrame(
            timestamp=time.monotonic(),
            image=frame,
            frame_id=self._frame_id,
        )
