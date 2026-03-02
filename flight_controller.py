"""
FlightController: High-level interface between the navigation stack
and the PX4 flight controller via MAVSDK.

In simulation mode all commands are logged but not sent to hardware.
In real mode, replace the stub methods with MAVSDK async calls and
run inside an asyncio event loop (e.g. via a dedicated thread).
"""
import asyncio
import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

from .command import FlightCommand, CommandType

logger = logging.getLogger(__name__)


class FlightController:
    def __init__(self, config: dict, simulation: bool = False):
        self.config = config
        self.simulation = simulation
        fc = config.get("flight", {})
        self._connection = fc.get("connection", "udp://:14540")
        self._max_vel = fc.get("max_velocity_ms", 10.0)
        self._command_rate = fc.get("command_rate_hz", 10)
        self._timeout = fc.get("timeout_s", 30)

        # Simulated state
        self._sim_position = np.array([0.0, 0.0, -30.0])   # NED, z=-30 → 30 m AGL
        self._sim_armed = False
        self._sim_airborne = False

        self._connected = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._system = None   # mavsdk.System instance (real hardware only)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Establish connection to PX4. Returns True on success."""
        if self.simulation:
            logger.info("FlightController: simulation mode, no hardware connection")
            self._connected = True
            return True
        return self._connect_real()

    def _connect_real(self) -> bool:
        """Connect via MAVSDK (real hardware path)."""
        try:
            import mavsdk
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever, daemon=True, name="mavsdk_loop"
            )
            self._thread.start()

            async def _do_connect():
                self._system = mavsdk.System()
                await self._system.connect(system_address=self._connection)
                logger.info(f"FlightController: waiting for drone @ {self._connection}")
                t0 = time.monotonic()
                async for state in self._system.core.connection_state():
                    if state.is_connected:
                        logger.info("FlightController: connected to PX4")
                        self._connected = True
                        return True
                    if time.monotonic() - t0 > self._timeout:
                        return False

            future = asyncio.run_coroutine_threadsafe(_do_connect(), self._loop)
            return future.result(timeout=self._timeout + 5)
        except ImportError:
            logger.error("mavsdk not installed. Run: pip install mavsdk")
            return False
        except Exception as e:
            logger.error(f"FlightController connection error: {e}")
            return False

    def disconnect(self):
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # ------------------------------------------------------------------
    # Command API
    # ------------------------------------------------------------------

    def send_command(self, cmd: FlightCommand):
        """Dispatch a flight command."""
        if not self._connected:
            logger.error("FlightController: not connected, ignoring command")
            return

        if self.simulation:
            self._handle_sim(cmd)
        else:
            self._dispatch_real(cmd)

    def arm(self):
        self.send_command(FlightCommand(CommandType.ARM, priority=1))

    def disarm(self):
        self.send_command(FlightCommand(CommandType.DISARM, priority=1))

    def takeoff(self, altitude_m: float):
        self.send_command(FlightCommand(CommandType.TAKEOFF, altitude=altitude_m, priority=1))

    def land(self):
        self.send_command(FlightCommand(CommandType.LAND, priority=1))

    def go_to_position(self, position_ned: np.ndarray, yaw: float = 0.0,
                        acceptance_radius: float = 2.0):
        self.send_command(FlightCommand(
            CommandType.GOTO_NED,
            position=position_ned,
            yaw=yaw,
            acceptance_radius=acceptance_radius,
        ))

    def set_altitude(self, altitude_m: float):
        """Change altitude (AGL). Translates to NED z."""
        pos = self._sim_position.copy()
        pos[2] = -altitude_m
        self.go_to_position(pos)

    def hold(self):
        self.send_command(FlightCommand(CommandType.HOLD, priority=2))

    @property
    def current_position(self) -> np.ndarray:
        if self.simulation:
            return self._sim_position.copy()
        return self._get_real_position()

    @property
    def current_altitude(self) -> float:
        return -self.current_position[2]

    @property
    def is_armed(self) -> bool:
        return self._sim_armed if self.simulation else self._get_real_armed()

    @property
    def is_airborne(self) -> bool:
        return self._sim_airborne

    # ------------------------------------------------------------------
    # Simulation handlers
    # ------------------------------------------------------------------

    def _handle_sim(self, cmd: FlightCommand):
        ctype = cmd.type
        if ctype == CommandType.ARM:
            self._sim_armed = True
            logger.info("[SIM] ARMED")
        elif ctype == CommandType.DISARM:
            self._sim_armed = False
            logger.info("[SIM] DISARMED")
        elif ctype == CommandType.TAKEOFF:
            alt = cmd.altitude or 10.0
            self._sim_position[2] = -alt
            self._sim_airborne = True
            logger.info(f"[SIM] TAKEOFF to {alt} m")
        elif ctype == CommandType.LAND:
            self._sim_position[2] = 0.0
            self._sim_airborne = False
            logger.info("[SIM] LAND")
        elif ctype == CommandType.GOTO_NED:
            if cmd.position is not None:
                self._sim_position = cmd.position.copy()
                logger.info(f"[SIM] GOTO {cmd.position}")
        elif ctype == CommandType.HOLD:
            logger.info(f"[SIM] HOLD at {self._sim_position}")
        else:
            logger.info(f"[SIM] Command {ctype.name}")

    # ------------------------------------------------------------------
    # Real hardware stubs (MAVSDK async)
    # ------------------------------------------------------------------

    def _dispatch_real(self, cmd: FlightCommand):
        """
        Real hardware command dispatch via MAVSDK.
        Extend this with proper async MAVSDK calls.
        """
        async def _exec():
            if cmd.type == CommandType.ARM:
                await self._system.action.arm()
            elif cmd.type == CommandType.DISARM:
                await self._system.action.disarm()
            elif cmd.type == CommandType.TAKEOFF:
                await self._system.action.set_takeoff_altitude(cmd.altitude or 10.0)
                await self._system.action.takeoff()
            elif cmd.type == CommandType.LAND:
                await self._system.action.land()
            elif cmd.type == CommandType.GOTO_NED:
                # Example: use offboard velocity or NED position setpoint
                pass
            elif cmd.type == CommandType.HOLD:
                await self._system.action.hold()

        if self._loop:
            asyncio.run_coroutine_threadsafe(_exec(), self._loop)

    def _get_real_position(self) -> np.ndarray:
        """Read telemetry from PX4 (stub — implement with MAVSDK)."""
        return np.zeros(3)

    def _get_real_armed(self) -> bool:
        return False
