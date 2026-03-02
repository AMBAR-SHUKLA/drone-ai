"""
Unit tests for ConfidenceMonitor and AltitudeBoostController.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.confidence_control.confidence_monitor import ConfidenceMonitor
from src.confidence_control.altitude_boost import AltitudeBoostController, BoostState

CONFIG = {
    "confidence": {
        "threshold": 0.4,
        "min_features_matched": 15,
        "max_reprojection_error": 8.0,
        "max_ekf_covariance_trace": 50.0,
    },
    "altitude_boost": {
        "step_m": 5.0,
        "max_boost_m": 40.0,
        "retry_interval_s": 0.1,
        "descent_step_m": 2.0,
    },
    "mission": {"default_altitude": 30.0, "max_altitude": 120.0},
}


class TestConfidenceMonitor:
    def test_high_confidence_with_good_matches(self):
        cm = ConfidenceMonitor(CONFIG)
        report = cm.update(50, 1.0, 5.0)
        assert report.confidence > 0.4
        assert report.is_localized

    def test_low_confidence_with_no_matches(self):
        cm = ConfidenceMonitor(CONFIG)
        for _ in range(5):
            report = cm.update(0, None, 100.0)
        assert report.confidence < 0.4

    def test_trigger_boost_on_very_low_confidence(self):
        cm = ConfidenceMonitor(CONFIG)
        for _ in range(5):
            report = cm.update(0, None, 200.0)
        assert report.trigger_boost

    def test_smoothing(self):
        cm = ConfidenceMonitor(CONFIG)
        # First good, then bad — confidence should not drop instantly
        cm.update(50, 1.0, 5.0)
        cm.update(50, 1.0, 5.0)
        report = cm.update(0, None, 200.0)  # sudden drop
        # Should still be moderate due to smoothing
        assert report.confidence > 0.0


class TestAltitudeBoostController:
    def make_ctrl(self):
        return AltitudeBoostController(CONFIG)

    def test_initial_state_is_normal(self):
        ctrl = self.make_ctrl()
        assert ctrl.state == BoostState.NORMAL

    def test_boost_triggered(self):
        ctrl = self.make_ctrl()
        new_alt = ctrl.update(30.0, is_localized=False, trigger_boost=True)
        assert new_alt is not None
        assert new_alt > 30.0
        assert ctrl.state == BoostState.BOOSTING

    def test_no_boost_when_localized(self):
        ctrl = self.make_ctrl()
        new_alt = ctrl.update(30.0, is_localized=True, trigger_boost=True)
        assert new_alt is None
        assert ctrl.state == BoostState.NORMAL

    def test_descend_after_relocalization(self):
        ctrl = self.make_ctrl()
        # Trigger boost
        ctrl.update(30.0, is_localized=False, trigger_boost=True)
        assert ctrl.state == BoostState.BOOSTING
        # Simulate reaching boost altitude
        ctrl.update(35.0, is_localized=False, trigger_boost=False)
        # Re-localize
        ctrl.update(35.0, is_localized=True, trigger_boost=False)
        assert ctrl.state == BoostState.DESCENDING

    def test_target_altitude_respects_max(self):
        ctrl = self.make_ctrl()
        # Trigger many boosts
        for _ in range(20):
            ctrl.update(30.0, is_localized=False, trigger_boost=True)
            ctrl.update(ctrl.target_altitude, is_localized=False, trigger_boost=False)
        assert ctrl.target_altitude <= CONFIG["mission"]["max_altitude"]

    def test_reset(self):
        ctrl = self.make_ctrl()
        ctrl.update(30.0, is_localized=False, trigger_boost=True)
        ctrl.reset()
        assert ctrl.state == BoostState.NORMAL
        assert ctrl.target_altitude == 30.0
