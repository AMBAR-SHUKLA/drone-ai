"""
AltitudeBoostController: Manages stepwise altitude increases when
localization confidence drops, then returns to mission altitude
once re-localized.

States:
  NORMAL    → at mission altitude
  BOOSTING  → climbing to improve camera coverage
  HOLDING   → at boosted altitude, retrying localization
  DESCENDING→ confidence restored, coming back down
"""
import logging
import time
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)


class BoostState(Enum):
    NORMAL = auto()
    BOOSTING = auto()
    HOLDING = auto()
    DESCENDING = auto()


class AltitudeBoostController:
    def __init__(self, config: dict):
        bc = config.get("altitude_boost", {})
        mc = config.get("mission", {})

        self._step_m: float = bc.get("step_m", 5.0)
        self._max_boost_m: float = bc.get("max_boost_m", 40.0)
        self._retry_interval_s: float = bc.get("retry_interval_s", 2.0)
        self._descent_step_m: float = bc.get("descent_step_m", 2.0)
        self._mission_alt: float = mc.get("default_altitude", 30.0)
        self._max_alt: float = mc.get("max_altitude", 120.0)

        self._state = BoostState.NORMAL
        self._current_target_alt: float = self._mission_alt
        self._boost_total: float = 0.0
        self._last_retry_time: float = 0.0

    @property
    def state(self) -> BoostState:
        return self._state

    @property
    def target_altitude(self) -> float:
        return self._current_target_alt

    def update(self, current_altitude: float, is_localized: bool,
               trigger_boost: bool) -> Optional[float]:
        """
        Call this at each navigation tick.

        Returns the new target altitude if it changed, else None.
        """
        now = time.monotonic()

        if self._state == BoostState.NORMAL:
            if trigger_boost and not is_localized:
                logger.info("AltitudeBoost: entering BOOSTING state")
                self._state = BoostState.BOOSTING
                return self._do_boost()

        elif self._state == BoostState.BOOSTING:
            # Keep boosting until we reach max or localize
            if is_localized:
                logger.info("AltitudeBoost: re-localized, entering DESCENDING")
                self._state = BoostState.DESCENDING
                return None
            if abs(current_altitude - self._current_target_alt) < 1.5:
                # Reached the target altitude, hold and retry
                self._state = BoostState.HOLDING
                self._last_retry_time = now
                logger.info(f"AltitudeBoost: HOLDING at {self._current_target_alt:.1f} m")

        elif self._state == BoostState.HOLDING:
            if is_localized:
                logger.info("AltitudeBoost: re-localized from hold, DESCENDING")
                self._state = BoostState.DESCENDING
                return None
            if now - self._last_retry_time > self._retry_interval_s:
                self._last_retry_time = now
                if self._boost_total < self._max_boost_m:
                    logger.info("AltitudeBoost: retry failed, boosting more")
                    self._state = BoostState.BOOSTING
                    return self._do_boost()
                else:
                    logger.warning("AltitudeBoost: max boost altitude reached, continuing dead reckoning")
                    self._state = BoostState.HOLDING  # stay here

        elif self._state == BoostState.DESCENDING:
            if abs(current_altitude - self._mission_alt) < 1.0:
                logger.info("AltitudeBoost: returned to mission altitude, NORMAL")
                self._state = BoostState.NORMAL
                self._boost_total = 0.0
                return None
            # Stepwise descent
            new_target = max(self._mission_alt, self._current_target_alt - self._descent_step_m)
            if abs(new_target - self._current_target_alt) > 0.1:
                self._current_target_alt = new_target
                return new_target

        return None

    def _do_boost(self) -> float:
        new_target = min(
            self._current_target_alt + self._step_m,
            self._mission_alt + self._max_boost_m,
            self._max_alt,
        )
        added = new_target - self._current_target_alt
        self._boost_total += added
        self._current_target_alt = new_target
        logger.info(f"AltitudeBoost: new target = {new_target:.1f} m "
                    f"(total boost = {self._boost_total:.1f} m)")
        return new_target

    def reset(self, mission_altitude: Optional[float] = None):
        """Reset to normal state (e.g. at start of new mission leg)."""
        if mission_altitude is not None:
            self._mission_alt = mission_altitude
        self._state = BoostState.NORMAL
        self._current_target_alt = self._mission_alt
        self._boost_total = 0.0
