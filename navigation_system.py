"""
NavigationSystem: Top-level orchestrator that wires together
all modules and runs the main navigation loop.

Loop structure (runs at ~10-20 Hz):
  1. Get latest sensor data
  2. Propagate EKF with IMU
  3. Correct EKF with laser altitude
  4. (Every N frames) attempt map matching; correct EKF with pose
  5. Evaluate confidence
  6. Update altitude boost state
  7. Update path planner; get next waypoint
  8. Send flight command
"""
import logging
import time
import threading
from typing import List, Optional

import numpy as np

from src.sensor_interface import SensorManager
from src.state_estimation import ExtendedKalmanFilter
from src.map_matching import MapMatcher, TerrainMap
from src.confidence_control import ConfidenceMonitor, AltitudeBoostController
from src.navigation import PathPlanner
from src.flight_interface import FlightController

logger = logging.getLogger(__name__)


class NavigationSystem:
    """
    Central navigation system controller.
    """

    NAV_RATE_HZ = 10.0
    MAP_MATCH_EVERY_N = 6    # attempt map match every N nav ticks (~1-2 Hz)

    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation

        # Instantiate all modules
        self.sensors = SensorManager(config, simulation=simulation)
        self.ekf = ExtendedKalmanFilter(config)
        self.terrain_map = TerrainMap()
        self.matcher = MapMatcher(config, self.terrain_map)
        self.confidence = ConfidenceMonitor(config)
        self.altitude_boost = AltitudeBoostController(config)
        self.planner = PathPlanner(config)
        self.fc = FlightController(config, simulation=simulation)

        self._running = False
        self._nav_thread: Optional[threading.Thread] = None
        self._tick_count = 0

        # Register IMU callback for high-rate EKF propagation
        self.sensors.register_imu_callback(self._on_imu)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, map_path: Optional[str] = None,
                   initial_position: Optional[np.ndarray] = None) -> bool:
        """Load map, connect flight controller, initialize EKF."""
        # Load terrain map
        mp = map_path or self.config.get("map_matching", {}).get("map_file", "maps/terrain_map.npz")
        self.terrain_map.load(mp)

        # Connect to flight controller
        if not self.fc.connect():
            logger.error("Failed to connect to flight controller")
            return False

        # Initialize EKF
        pos = initial_position if initial_position is not None else np.zeros(3)
        self.ekf.initialise(pos)

        logger.info("NavigationSystem initialized")
        return True

    def start(self, waypoints: Optional[List[np.ndarray]] = None):
        """Start sensors, optionally load waypoints, begin nav loop."""
        self.sensors.start()

        if waypoints:
            self.planner.set_mission_waypoints(waypoints)

        self._running = True
        self._nav_thread = threading.Thread(
            target=self._nav_loop, daemon=True, name="nav_loop"
        )
        self._nav_thread.start()
        logger.info("NavigationSystem started")

    def stop(self):
        """Gracefully stop everything."""
        self._running = False
        if self._nav_thread:
            self._nav_thread.join(timeout=5.0)
        self.sensors.stop()
        self.fc.disconnect()
        logger.info("NavigationSystem stopped")

    # ------------------------------------------------------------------
    # High-rate IMU callback (runs in sensor thread)
    # ------------------------------------------------------------------

    def _on_imu(self, imu_data):
        """Propagate EKF at IMU rate."""
        self.ekf.propagate(imu_data.accel, imu_data.gyro, imu_data.timestamp)

        # Correct with laser if available
        laser = self.sensors.get_latest_laser()
        if laser and laser.valid:
            self.ekf.correct_with_laser(laser.altitude_m, laser.timestamp)

    # ------------------------------------------------------------------
    # Main navigation loop (~10 Hz)
    # ------------------------------------------------------------------

    def _nav_loop(self):
        dt = 1.0 / self.NAV_RATE_HZ
        while self._running:
            t0 = time.monotonic()
            try:
                self._nav_tick()
            except Exception as e:
                logger.error(f"Navigation tick error: {e}", exc_info=True)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _nav_tick(self):
        self._tick_count += 1
        state = self.ekf.state

        # --- 1. Map matching (lower rate) ---
        match_result = None
        if self._tick_count % self.MAP_MATCH_EVERY_N == 0:
            frame = self.sensors.get_latest_camera()
            if frame is not None:
                match_result = self.matcher.match(
                    frame.image,
                    approx_position=state.position,
                )
                if match_result.success:
                    self.ekf.correct_with_camera_pose(
                        match_result.position,
                        match_result.quaternion,
                        frame.timestamp,
                    )
                    state.mode = "map_based"
                else:
                    state.mode = "dead_reckoning"

        # --- 2. GPS correction (optional) ---
        gps = self.sensors.get_latest_gps()
        if gps and gps.fix_type >= 3:
            pos_ned = np.array([gps.lat, gps.lon, -gps.alt])   # simplified; use proper LLA→NED
            self.ekf.correct_with_gps(pos_ned, gps.velocity, gps.timestamp)

        # --- 3. Barometer correction ---
        baro = self.sensors.get_latest_baro()
        if baro:
            self.ekf.correct_with_baro(baro.altitude_m, baro.timestamp)

        # --- 4. Confidence evaluation ---
        n_matches = match_result.num_inliers if match_result else 0
        reproj_err = match_result.reprojection_error if match_result and match_result.success else None
        conf_report = self.confidence.update(
            num_features_matched=n_matches,
            reprojection_error=reproj_err,
            ekf_covariance_trace=self.ekf.covariance_trace,
        )

        # --- 5. Altitude boost ---
        current_alt = state.altitude
        new_alt = self.altitude_boost.update(
            current_altitude=current_alt,
            is_localized=conf_report.is_localized,
            trigger_boost=conf_report.trigger_boost,
        )
        if new_alt is not None:
            logger.info(f"NavLoop: adjusting altitude to {new_alt:.1f} m")
            self.fc.set_altitude(new_alt)

        # --- 6. Path planning & waypoint following ---
        target_wp = self.planner.update(state.position)
        if target_wp is not None:
            target_ned = np.array([target_wp[0], target_wp[1],
                                   -self.altitude_boost.target_altitude])
            self.fc.go_to_position(target_ned)
        elif self.planner.mission_complete:
            logger.info("NavLoop: mission complete")
            self._on_mission_complete()

        self._log_status(state, conf_report)

    def _log_status(self, state, conf):
        if self._tick_count % (self.NAV_RATE_HZ * 5) == 0:   # every 5 s
            rpy = np.degrees(state.euler_angles())
            logger.info(
                f"[NAV] pos=({state.position[0]:.1f},{state.position[1]:.1f},"
                f"{state.position[2]:.1f}) "
                f"alt={state.altitude:.1f}m "
                f"rpy=({rpy[0]:.1f},{rpy[1]:.1f},{rpy[2]:.1f})° "
                f"conf={conf.confidence:.2f} mode={state.mode} "
                f"progress={self.planner.progress*100:.0f}%"
            )

    def _on_mission_complete(self):
        """Called once when all waypoints have been reached."""
        logger.info("Mission complete — landing")
        self.fc.land()
        self._running = False
