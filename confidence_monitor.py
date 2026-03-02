"""
ConfidenceMonitor: Aggregates signals from map matching and EKF
to produce a single localization confidence score [0, 1].

Inputs:
  - Number of matched map features
  - Mean reprojection error
  - EKF covariance trace

Output:
  - confidence: float [0, 1]
  - is_localized: bool
"""
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceReport:
    confidence: float            # [0, 1]
    is_localized: bool
    feature_score: float
    reprojection_score: float
    covariance_score: float
    trigger_boost: bool          # True if altitude boost should be triggered


class ConfidenceMonitor:
    def __init__(self, config: dict):
        cc = config.get("confidence", {})
        self._threshold: float = cc.get("threshold", 0.4)
        self._min_features: int = cc.get("min_features_matched", 15)
        self._max_reproj: float = cc.get("max_reprojection_error", 8.0)
        self._max_cov_trace: float = cc.get("max_ekf_covariance_trace", 50.0)

        # Rolling average (last N estimates)
        self._window: list = []
        self._window_size = 5

    def update(
        self,
        num_features_matched: int,
        reprojection_error: Optional[float],
        ekf_covariance_trace: float,
    ) -> ConfidenceReport:
        """
        Compute confidence from current measurement signals.
        """
        # Feature score: saturates at min_features
        feat_score = min(1.0, num_features_matched / max(self._min_features, 1))

        # Reprojection score: 1 at 0 error, 0 at max_reproj
        if reprojection_error is not None and reprojection_error < float("inf"):
            reproj_score = max(0.0, 1.0 - reprojection_error / self._max_reproj)
        else:
            reproj_score = 0.0

        # Covariance score: low covariance = high score
        cov_score = max(0.0, 1.0 - ekf_covariance_trace / self._max_cov_trace)

        # Weighted combination
        if num_features_matched >= self._min_features and reprojection_error is not None:
            # Map-based mode: emphasize feature quality
            confidence = 0.5 * feat_score + 0.3 * reproj_score + 0.2 * cov_score
        else:
            # Dead reckoning: only EKF covariance matters
            confidence = 0.3 * cov_score

        # Smooth with rolling window
        self._window.append(confidence)
        if len(self._window) > self._window_size:
            self._window.pop(0)
        smoothed = float(np.mean(self._window))

        is_localized = smoothed >= self._threshold
        trigger_boost = smoothed < self._threshold * 0.7   # deeper drop → boost

        if trigger_boost:
            logger.info(f"Confidence {smoothed:.2f} below boost threshold → altitude boost")

        return ConfidenceReport(
            confidence=smoothed,
            is_localized=is_localized,
            feature_score=feat_score,
            reprojection_score=reproj_score,
            covariance_score=cov_score,
            trigger_boost=trigger_boost,
        )
