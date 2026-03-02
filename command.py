"""
FlightCommand: Structured command sent to the flight controller.
"""
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import numpy as np


class CommandType(Enum):
    ARM         = auto()
    DISARM      = auto()
    TAKEOFF     = auto()
    LAND        = auto()
    GOTO_NED    = auto()   # Go to NED position [x, y, z]
    GOTO_ALT    = auto()   # Change altitude only
    VELOCITY    = auto()   # Set body/NED velocity
    HOLD        = auto()   # Loiter at current position
    RETURN_HOME = auto()


@dataclass
class FlightCommand:
    type: CommandType
    position: Optional[np.ndarray] = None       # [x, y, z] NED metres
    velocity: Optional[np.ndarray] = None       # [vx, vy, vz] m/s
    altitude: Optional[float] = None            # metres AGL
    yaw: Optional[float] = None                 # radians
    acceptance_radius: float = 2.0              # metres
    priority: int = 5                           # 1 = highest

    def __lt__(self, other):
        return self.priority < other.priority
