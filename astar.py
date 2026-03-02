"""
AStarPlanner: A* search on a 2D OccupancyGrid.

Finds the shortest collision-free path from start to goal
in grid coordinates, then converts back to world coordinates.
"""
import heapq
import logging
from typing import List, Optional, Tuple

import numpy as np

from .occupancy_grid import OccupancyGrid

logger = logging.getLogger(__name__)

# 8-connected neighbourhood (dx, dy, cost)
_NEIGHBOURS = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
]


class AStarPlanner:
    def __init__(self, grid: OccupancyGrid, max_iterations: int = 5000):
        self.grid = grid
        self.max_iterations = max_iterations

    def plan(self, start_world: np.ndarray, goal_world: np.ndarray
             ) -> Optional[List[np.ndarray]]:
        """
        Plan a path from start to goal in world coordinates.
        Returns list of [x, y] waypoints or None if no path found.
        """
        start = self.grid.world_to_grid(start_world)
        goal = self.grid.world_to_grid(goal_world)

        if not self.grid.is_free(*start):
            logger.warning("A*: start position is occupied or out of bounds")
            # Try to find nearest free cell
            start = self._nearest_free(start)
            if start is None:
                return None

        if not self.grid.is_free(*goal):
            logger.warning("A*: goal position is occupied, finding nearest free")
            goal = self._nearest_free(goal)
            if goal is None:
                return None

        open_set: list = []
        heapq.heappush(open_set, (0.0, start))
        came_from: dict = {}
        g_score: dict = {start: 0.0}
        f_score: dict = {start: self._heuristic(start, goal)}

        iterations = 0
        while open_set and iterations < self.max_iterations:
            iterations += 1
            _, current = heapq.heappop(open_set)

            if current == goal:
                path_grid = self._reconstruct(came_from, current)
                path_world = [self.grid.grid_to_world(c, r) for c, r in path_grid]
                logger.info(f"A*: path found in {iterations} iterations, "
                            f"{len(path_world)} waypoints")
                return path_world

            for dc, dr, cost in _NEIGHBOURS:
                nb = (current[0] + dc, current[1] + dr)
                if not self.grid.is_free(*nb):
                    continue
                tentative_g = g_score[current] + cost
                if tentative_g < g_score.get(nb, float("inf")):
                    came_from[nb] = current
                    g_score[nb] = tentative_g
                    f_score[nb] = tentative_g + self._heuristic(nb, goal)
                    heapq.heappush(open_set, (f_score[nb], nb))

        logger.warning(f"A*: no path found after {iterations} iterations")
        return None

    # ------------------------------------------------------------------

    @staticmethod
    def _heuristic(a: Tuple, b: Tuple) -> float:
        """Euclidean heuristic."""
        return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    @staticmethod
    def _reconstruct(came_from: dict, current: Tuple) -> List[Tuple]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def _nearest_free(self, cell: Tuple, max_radius: int = 10
                      ) -> Optional[Tuple[int, int]]:
        """Find nearest free cell to a given grid cell."""
        for r in range(1, max_radius + 1):
            for dc in range(-r, r + 1):
                for dr in range(-r, r + 1):
                    nb = (cell[0] + dc, cell[1] + dr)
                    if self.grid.is_free(*nb):
                        return nb
        return None
