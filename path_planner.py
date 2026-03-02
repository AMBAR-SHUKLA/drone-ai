"""
PathPlanner: High-level path planning and mission management.

Wraps the A* / RRT* planner with:
  - Waypoint queue management
  - Obstacle injection from sensors
  - Waypoint acceptance check
  - Emergency replanning
"""
import logging
import threading
from typing import List, Optional

import numpy as np

from .occupancy_grid import OccupancyGrid
from .astar import AStarPlanner

logger = logging.getLogger(__name__)


class PathPlanner:
    def __init__(self, config: dict):
        pp = config.get("path_planning", {})
        mission = config.get("mission", {})

        self._acceptance_radius: float = pp.get("waypoint_acceptance_radius_m", 2.0)
        self._algorithm: str = pp.get("algorithm", "astar")
        resolution: float = pp.get("grid_resolution_m", 1.0)
        inflation: float = pp.get("obstacle_inflation_m", 2.0)

        self._grid = OccupancyGrid(
            width_m=2000.0, height_m=2000.0,
            resolution_m=resolution,
        )
        self._planner = AStarPlanner(
            self._grid,
            max_iterations=pp.get("max_planning_iterations", 5000),
        )
        self._inflation = inflation
        self._lock = threading.Lock()

        self._waypoints: List[np.ndarray] = []
        self._current_wp_idx: int = 0
        self._mission_waypoints: List[np.ndarray] = []

    # ------------------------------------------------------------------
    # Mission setup
    # ------------------------------------------------------------------

    def set_mission_waypoints(self, waypoints: List[np.ndarray]):
        """Load mission waypoints in world [x, y] or [x, y, z] coordinates."""
        with self._lock:
            self._mission_waypoints = [np.array(wp[:2], dtype=float) for wp in waypoints]
            self._waypoints = list(self._mission_waypoints)
            self._current_wp_idx = 0
        logger.info(f"PathPlanner: {len(waypoints)} mission waypoints loaded")

    def plan_to_goal(self, start: np.ndarray, goal: np.ndarray
                     ) -> Optional[List[np.ndarray]]:
        """Plan a collision-free path from start to goal."""
        path = self._planner.plan(start[:2], goal[:2])
        if path:
            with self._lock:
                self._waypoints = path
                self._current_wp_idx = 0
        return path

    # ------------------------------------------------------------------
    # Runtime
    # ------------------------------------------------------------------

    def current_waypoint(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._current_wp_idx < len(self._waypoints):
                return self._waypoints[self._current_wp_idx]
        return None

    def update(self, position: np.ndarray) -> Optional[np.ndarray]:
        """
        Call at each navigation tick.
        Advances waypoint index if close enough.
        Returns current target waypoint or None if mission complete.
        """
        with self._lock:
            if self._current_wp_idx >= len(self._waypoints):
                return None
            target = self._waypoints[self._current_wp_idx]
            dist = np.linalg.norm(position[:2] - target[:2])
            if dist < self._acceptance_radius:
                self._current_wp_idx += 1
                logger.info(f"PathPlanner: reached waypoint {self._current_wp_idx}, "
                            f"dist={dist:.2f} m")
                if self._current_wp_idx >= len(self._waypoints):
                    logger.info("PathPlanner: all waypoints reached, mission complete")
                    return None
                target = self._waypoints[self._current_wp_idx]
            return target

    @property
    def mission_complete(self) -> bool:
        with self._lock:
            return self._current_wp_idx >= len(self._waypoints)

    @property
    def progress(self) -> float:
        with self._lock:
            if not self._waypoints:
                return 1.0
            return self._current_wp_idx / len(self._waypoints)

    def add_obstacle(self, position: np.ndarray):
        """Register a detected obstacle in the occupancy grid."""
        with self._lock:
            self._grid.mark_obstacle(position[:2], self._inflation)

    def get_grid(self) -> OccupancyGrid:
        return self._grid
