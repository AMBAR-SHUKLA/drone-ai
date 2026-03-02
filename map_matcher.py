"""
MapMatcher: Matches camera features against the terrain map,
solves the Perspective-n-Point (PnP) problem to obtain a
6-DOF pose, and returns a confidence score.

References:
  [R, t] = argmin || F_camera - R·F_map - t ||^2
  Implemented via cv2.solvePnPRansac
"""
import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .feature_extractor import FeatureExtractor
from .terrain_map import TerrainMap

logger = logging.getLogger(__name__)


@dataclass
class MapMatchResult:
    success: bool
    position: Optional[np.ndarray] = None          # [x, y, z] metres
    quaternion: Optional[np.ndarray] = None        # [qw, qx, qy, qz]
    num_matches: int = 0
    num_inliers: int = 0
    reprojection_error: float = float("inf")
    confidence: float = 0.0
    timestamp: float = 0.0


class MapMatcher:
    def __init__(self, config: dict, terrain_map: TerrainMap):
        self.config = config
        self.terrain_map = terrain_map
        self.extractor = FeatureExtractor(config)

        mc = config.get("map_matching", {})
        self._min_matches = mc.get("min_matches_for_pose", 20)
        self._reproj_thresh = mc.get("reprojection_error_threshold", 5.0)

        # Camera intrinsics
        cc = config.get("sensors", {}).get("camera", {})
        fx = cc.get("fx", 640.0)
        fy = cc.get("fy", 640.0)
        cx = cc.get("cx", 640.0)
        cy = cc.get("cy", 360.0)
        dist = cc.get("distortion", [0]*5)
        self._K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self._dist = np.array(dist, dtype=np.float64)

    def match(self, image: np.ndarray, approx_position: Optional[np.ndarray] = None,
              search_radius: float = 200.0) -> MapMatchResult:
        """
        Attempt to estimate drone pose from camera image and map.

        image:             BGR camera frame (H×W×3)
        approx_position:   [x,y,z] metres — used to restrict map search
        search_radius:     metres — radius for map feature query
        """
        t_start = time.monotonic()

        # 1. Extract features from camera frame
        kpts, descs = self.extractor.extract(image)
        if descs is None or len(kpts) < self._min_matches:
            return MapMatchResult(success=False, timestamp=time.monotonic())

        # 2. Query nearby map features
        center = approx_position if approx_position is not None else np.zeros(3)
        map_kpts3d, map_descs = self.terrain_map.query_region(center, search_radius)
        if len(map_kpts3d) < self._min_matches:
            return MapMatchResult(success=False, num_matches=len(kpts),
                                  timestamp=time.monotonic())

        # 3. Match descriptors
        q_idx, m_idx = self.extractor.match(descs, map_descs)
        if len(q_idx) < self._min_matches:
            return MapMatchResult(success=False, num_matches=len(q_idx),
                                  timestamp=time.monotonic())

        # 4. Build 2D-3D correspondences
        pts_2d = np.array([kpts[i].pt for i in q_idx], dtype=np.float32)
        pts_3d = map_kpts3d[m_idx].astype(np.float32)

        # 5. Solve PnP with RANSAC
        try:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts_3d, pts_2d, self._K, self._dist,
                reprojectionError=self._reproj_thresh,
                confidence=0.99,
                iterationsCount=200,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error as e:
            logger.warning(f"PnP solve failed: {e}")
            return MapMatchResult(success=False, num_matches=len(q_idx),
                                  timestamp=time.monotonic())

        if not success or inliers is None or len(inliers) < self._min_matches:
            return MapMatchResult(success=False, num_matches=len(q_idx),
                                  timestamp=time.monotonic())

        # 6. Compute reprojection error
        inlier_3d = pts_3d[inliers.flatten()]
        inlier_2d = pts_2d[inliers.flatten()]
        proj, _ = cv2.projectPoints(inlier_3d, rvec, tvec, self._K, self._dist)
        proj = proj.reshape(-1, 2)
        reproj_err = float(np.mean(np.linalg.norm(inlier_2d - proj, axis=1)))

        # 7. Convert rvec/tvec to position + quaternion
        R_mat, _ = cv2.Rodrigues(rvec)
        position = (-R_mat.T @ tvec).flatten()
        quaternion = self._rotation_to_quat(R_mat.T)

        # 8. Compute confidence [0,1]
        n_inliers = len(inliers)
        confidence = min(1.0, (
            0.5 * min(n_inliers / 50.0, 1.0) +
            0.5 * max(0.0, 1.0 - reproj_err / (self._reproj_thresh * 3))
        ))

        logger.debug(
            f"MapMatch: {n_inliers} inliers, reproj={reproj_err:.2f}px, "
            f"conf={confidence:.2f}, dt={1000*(time.monotonic()-t_start):.1f}ms"
        )

        return MapMatchResult(
            success=True,
            position=position,
            quaternion=quaternion,
            num_matches=len(q_idx),
            num_inliers=n_inliers,
            reprojection_error=reproj_err,
            confidence=confidence,
            timestamp=time.monotonic(),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rotation_to_quat(R: np.ndarray) -> np.ndarray:
        """Convert 3×3 rotation matrix to [qw, qx, qy, qz]."""
        trace = R[0,0] + R[1,1] + R[2,2]
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2,1] - R[1,2]) * s
            y = (R[0,2] - R[2,0]) * s
            z = (R[1,0] - R[0,1]) * s
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            w = (R[2,1] - R[1,2]) / s
            x = 0.25 * s
            y = (R[0,1] + R[1,0]) / s
            z = (R[0,2] + R[2,0]) / s
        elif R[1,1] > R[2,2]:
            s = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            w = (R[0,2] - R[2,0]) / s
            x = (R[0,1] + R[1,0]) / s
            y = 0.25 * s
            z = (R[1,2] + R[2,1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            w = (R[1,0] - R[0,1]) / s
            x = (R[0,2] + R[2,0]) / s
            y = (R[1,2] + R[2,1]) / s
            z = 0.25 * s
        q = np.array([w, x, y, z])
        return q / np.linalg.norm(q)
