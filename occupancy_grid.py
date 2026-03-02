"""
OccupancyGrid: 2D grid map for path planning and obstacle tracking.

Convention:
  0   = free
  100 = occupied
  -1  = unknown
"""
import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class OccupancyGrid:
    def __init__(self, width_m: float = 500.0, height_m: float = 500.0,
                 resolution_m: float = 1.0, origin: Optional[np.ndarray] = None):
        """
        width_m, height_m: Physical size in metres
        resolution_m:      Metres per cell
        origin:            [x, y] world coordinate of grid[0, 0] cell
        """
        self.resolution = resolution_m
        self.origin = origin if origin is not None else np.array([0.0, 0.0])

        self.cols = int(np.ceil(width_m / resolution_m))
        self.rows = int(np.ceil(height_m / resolution_m))
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        logger.info(f"OccupancyGrid: {self.cols}×{self.rows} cells @ {resolution_m} m/cell")

    def world_to_grid(self, xy: np.ndarray) -> Tuple[int, int]:
        """Convert world [x, y] to (col, row) grid indices."""
        col = int((xy[0] - self.origin[0]) / self.resolution)
        row = int((xy[1] - self.origin[1]) / self.resolution)
        return col, row

    def grid_to_world(self, col: int, row: int) -> np.ndarray:
        """Convert grid (col, row) to world [x, y]."""
        x = col * self.resolution + self.origin[0]
        y = row * self.resolution + self.origin[1]
        return np.array([x, y])

    def is_free(self, col: int, row: int) -> bool:
        if not self._in_bounds(col, row):
            return False
        return self.grid[row, col] == 0

    def mark_obstacle(self, xy: np.ndarray, inflation_m: float = 2.0):
        """Mark a world position as occupied with optional inflation."""
        col, row = self.world_to_grid(xy)
        inflation_cells = int(inflation_m / self.resolution)
        for dc in range(-inflation_cells, inflation_cells + 1):
            for dr in range(-inflation_cells, inflation_cells + 1):
                c, r = col + dc, row + dr
                if self._in_bounds(c, r):
                    self.grid[r, c] = 100

    def mark_free(self, xy: np.ndarray):
        col, row = self.world_to_grid(xy)
        if self._in_bounds(col, row):
            self.grid[row, col] = 0

    def load_from_image(self, image: np.ndarray, occupied_threshold: int = 128):
        """Load occupancy from a grayscale image (dark = occupied)."""
        h, w = min(image.shape[0], self.rows), min(image.shape[1], self.cols)
        binary = (image[:h, :w] < occupied_threshold).astype(np.int8) * 100
        self.grid[:h, :w] = binary

    def _in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.cols and 0 <= row < self.rows
