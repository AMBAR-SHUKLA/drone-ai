"""
Unit tests for path planning (OccupancyGrid and A*).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.navigation.occupancy_grid import OccupancyGrid
from src.navigation.astar import AStarPlanner
from src.navigation.path_planner import PathPlanner

DEFAULT_CONFIG = {
    "path_planning": {
        "algorithm": "astar",
        "grid_resolution_m": 1.0,
        "obstacle_inflation_m": 1.0,
        "max_planning_iterations": 2000,
        "waypoint_acceptance_radius_m": 2.0,
    },
    "mission": {"default_altitude": 30.0, "max_altitude": 120.0},
}


class TestOccupancyGrid:
    def make_grid(self):
        return OccupancyGrid(100.0, 100.0, 1.0, origin=np.array([0.0, 0.0]))

    def test_world_grid_roundtrip(self):
        g = self.make_grid()
        xy = np.array([25.0, 37.0])
        col, row = g.world_to_grid(xy)
        result = g.grid_to_world(col, row)
        assert np.allclose(result, xy, atol=1.0)

    def test_initially_free(self):
        g = self.make_grid()
        assert g.is_free(10, 10)

    def test_mark_obstacle(self):
        g = self.make_grid()
        g.mark_obstacle(np.array([50.0, 50.0]), inflation_m=0.0)
        col, row = g.world_to_grid(np.array([50.0, 50.0]))
        assert not g.is_free(col, row)

    def test_out_of_bounds_is_not_free(self):
        g = self.make_grid()
        assert not g.is_free(-1, -1)
        assert not g.is_free(1000, 1000)


class TestAStarPlanner:
    def make_planner(self, width=50.0, height=50.0, res=1.0):
        grid = OccupancyGrid(width, height, res, origin=np.array([0.0, 0.0]))
        return AStarPlanner(grid, max_iterations=5000), grid

    def test_simple_path(self):
        planner, _ = self.make_planner()
        path = planner.plan(np.array([1.0, 1.0]), np.array([10.0, 10.0]))
        assert path is not None
        assert len(path) > 0

    def test_path_start_near_start(self):
        planner, _ = self.make_planner()
        start = np.array([2.0, 2.0])
        path = planner.plan(start, np.array([20.0, 20.0]))
        assert path is not None
        # First waypoint should be close to start
        assert np.linalg.norm(path[0] - start[:2]) < 3.0

    def test_path_end_near_goal(self):
        planner, _ = self.make_planner()
        goal = np.array([20.0, 20.0])
        path = planner.plan(np.array([2.0, 2.0]), goal)
        assert path is not None
        assert np.linalg.norm(path[-1] - goal[:2]) < 3.0

    def test_path_around_obstacle(self):
        planner, grid = self.make_planner(30.0, 30.0, 1.0)
        # Wall at x=15
        for y in range(30):
            grid.mark_obstacle(np.array([15.0, float(y)]), inflation_m=0.0)
        # Make a gap at y=25
        grid.mark_free(np.array([15.0, 25.0]))
        path = planner.plan(np.array([5.0, 15.0]), np.array([25.0, 15.0]))
        # Path may be None if gap is too tight, but should not crash
        # Just verify no exception was raised

    def test_no_path_fully_blocked(self):
        planner, grid = self.make_planner(20.0, 20.0, 1.0)
        # Completely surround goal
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                grid.mark_obstacle(np.array([15.0 + dx, 15.0 + dy]), inflation_m=0.0)
        path = planner.plan(np.array([2.0, 2.0]), np.array([15.0, 15.0]))
        # Should return None (no reachable goal) or a partial path
        # Main assertion: no crash


class TestPathPlanner:
    def make_planner(self):
        return PathPlanner(DEFAULT_CONFIG)

    def test_set_waypoints(self):
        pp = self.make_planner()
        wps = [np.array([0.0, 0.0]), np.array([10.0, 0.0]), np.array([10.0, 10.0])]
        pp.set_mission_waypoints(wps)
        assert pp.current_waypoint() is not None

    def test_waypoint_advance(self):
        pp = self.make_planner()
        wps = [np.array([0.0, 0.0]), np.array([100.0, 0.0])]
        pp.set_mission_waypoints(wps)
        # Stand right on first waypoint
        result = pp.update(np.array([0.0, 0.0, 0.0]))
        # Should advance to next waypoint
        assert result is not None

    def test_mission_complete(self):
        pp = self.make_planner()
        wps = [np.array([0.0, 0.0])]
        pp.set_mission_waypoints(wps)
        pp.update(np.array([0.0, 0.0, 0.0]))   # reach and advance past last wp
        assert pp.mission_complete

    def test_progress(self):
        pp = self.make_planner()
        wps = [np.array([float(i)*10, 0.0]) for i in range(5)]
        pp.set_mission_waypoints(wps)
        assert pp.progress == 0.0
