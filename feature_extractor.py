"""
FeatureExtractor: Extracts keypoints and descriptors from camera frames.
Supports ORB (fast, embedded-friendly) and SIFT (more robust, slower).
"""
import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FeatureExtractor:
    def __init__(self, config: dict):
        detector_type = config.get("map_matching", {}).get("feature_detector", "ORB").upper()
        max_features = config.get("map_matching", {}).get("max_features", 2000)

        if detector_type == "SIFT":
            self._detector = cv2.SIFT_create(nfeatures=max_features)
            self._norm = cv2.NORM_L2
            logger.info(f"FeatureExtractor: SIFT, max {max_features} features")
        else:   # default ORB
            self._detector = cv2.ORB_create(nfeatures=max_features)
            self._norm = cv2.NORM_HAMMING
            logger.info(f"FeatureExtractor: ORB, max {max_features} features")

        self._matcher = cv2.BFMatcher(self._norm, crossCheck=False)
        self._ratio_thresh = config.get("map_matching", {}).get("match_ratio_threshold", 0.75)

    def extract(self, image: np.ndarray) -> Tuple[list, Optional[np.ndarray]]:
        """
        Extract keypoints and descriptors from a BGR image.
        Returns (keypoints, descriptors) where descriptors is (N, D) or None.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kpts, descs = self._detector.detectAndCompute(gray, None)
        if descs is None:
            return [], None
        return kpts, descs

    def match(self, desc_query: np.ndarray, desc_map: np.ndarray
              ) -> Tuple[list, list]:
        """
        Match query descriptors against map descriptors using Lowe's ratio test.
        Returns (good_query_indices, good_map_indices).
        """
        if desc_query is None or desc_map is None:
            return [], []
        if len(desc_query) < 2 or len(desc_map) < 2:
            return [], []

        try:
            matches_knn = self._matcher.knnMatch(desc_query, desc_map, k=2)
        except cv2.error as e:
            logger.warning(f"Feature matching error: {e}")
            return [], []

        good_q, good_m = [], []
        for pair in matches_knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self._ratio_thresh * n.distance:
                good_q.append(m.queryIdx)
                good_m.append(m.trainIdx)

        return good_q, good_m

    def draw_keypoints(self, image: np.ndarray, keypoints: list) -> np.ndarray:
        """Debug helper: draw keypoints on image."""
        return cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0))
