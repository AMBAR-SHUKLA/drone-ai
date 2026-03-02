"""
TerrainMap: Loads, stores, and queries the preloaded 3D terrain map.

Map format (NPZ file):
  keypoints_3d  : (N, 3) float32  — 3D world coordinates of map features
  descriptors   : (N, D) uint8    — ORB/SIFT descriptors
  metadata      : dict            — origin, resolution, creation date
"""
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class TerrainMap:
    def __init__(self):
        self.keypoints_3d: Optional[np.ndarray] = None   # (N, 3)
        self.descriptors: Optional[np.ndarray] = None    # (N, D)
        self.origin_lat: float = 0.0
        self.origin_lon: float = 0.0
        self.origin_alt: float = 0.0
        self.loaded: bool = False

    def load(self, path: str) -> bool:
        """Load map from .npz file. Returns True on success."""
        if not os.path.exists(path):
            logger.warning(f"TerrainMap: file not found: {path}. Using empty map.")
            self._create_dummy_map()
            return False

        try:
            data = np.load(path, allow_pickle=True)
            self.keypoints_3d = data["keypoints_3d"].astype(np.float32)
            self.descriptors = data["descriptors"]
            if "origin" in data:
                meta = data["origin"].item()
                self.origin_lat = meta.get("lat", 0.0)
                self.origin_lon = meta.get("lon", 0.0)
                self.origin_alt = meta.get("alt", 0.0)
            self.loaded = True
            logger.info(f"TerrainMap loaded: {len(self.keypoints_3d)} features from {path}")
            return True
        except Exception as e:
            logger.error(f"TerrainMap load failed: {e}")
            self._create_dummy_map()
            return False

    def save(self, path: str, keypoints_3d: np.ndarray, descriptors: np.ndarray,
             origin: dict = None):
        """Save a map to .npz file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            keypoints_3d=keypoints_3d.astype(np.float32),
            descriptors=descriptors,
            origin=origin or {},
        )
        logger.info(f"TerrainMap saved: {len(keypoints_3d)} features → {path}")

    def query_region(self, center: np.ndarray, radius: float
                     ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return map features within `radius` metres of `center` [x,y,z].
        Returns (keypoints_3d, descriptors) subsets.
        """
        if self.keypoints_3d is None or len(self.keypoints_3d) == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.uint8)

        dists = np.linalg.norm(self.keypoints_3d[:, :2] - center[:2], axis=1)
        mask = dists < radius
        return self.keypoints_3d[mask], self.descriptors[mask]

    def _create_dummy_map(self):
        """Create a small synthetic map for simulation / unit testing."""
        N = 500
        rng = np.random.default_rng(42)
        self.keypoints_3d = rng.uniform(-100, 100, (N, 3)).astype(np.float32)
        self.keypoints_3d[:, 2] = 0.0   # flat terrain
        # Random ORB-like descriptors (32 bytes each)
        self.descriptors = rng.integers(0, 256, (N, 32), dtype=np.uint8)
        self.loaded = True
        logger.info("TerrainMap: using synthetic dummy map (500 features)")
