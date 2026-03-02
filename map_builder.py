#!/usr/bin/env python3
"""
map_builder.py — Build a terrain feature map from a set of images.

Usage:
  python tools/map_builder.py --images /path/to/images/*.jpg \
         --output maps/terrain_map.npz --detector ORB

The tool:
  1. Loads each image
  2. Extracts ORB/SIFT features
  3. Assigns synthetic 3D positions based on image metadata or a flat-terrain assumption
  4. Saves the combined map to NPZ format

In a real deployment, 3D positions come from SfM (e.g. COLMAP) or
by reprojecting features using known camera altitude + laser altimeter data.
"""
import argparse
import glob
import logging
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.map_matching.terrain_map import TerrainMap

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("map_builder")


def extract_features(image_path: str, detector, max_features: int = 2000):
    img = cv2.imread(image_path)
    if img is None:
        logger.warning(f"Could not read {image_path}")
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kpts, descs = detector.detectAndCompute(gray, None)
    return kpts, descs


def assign_3d_positions(kpts, image_width: int, image_height: int,
                         camera_altitude: float, fx: float, fy: float,
                         image_offset_x: float = 0.0, image_offset_y: float = 0.0):
    """
    Back-project 2D keypoints to 3D world positions using a flat-terrain model.

    Assumes camera is pointing straight down at known altitude,
    and images are stitched in a grid defined by image_offset_x/y.
    """
    cx, cy = image_width / 2.0, image_height / 2.0
    positions = []
    for kp in kpts:
        u, v = kp.pt
        # Back-project: X = (u - cx) * Z / fx
        x = (u - cx) * camera_altitude / fx + image_offset_x
        y = (v - cy) * camera_altitude / fy + image_offset_y
        z = 0.0   # flat terrain
        positions.append([x, y, z])
    return np.array(positions, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Drone terrain map builder")
    parser.add_argument("--images", nargs="+", required=True, help="Input image paths or glob")
    parser.add_argument("--output", default="maps/terrain_map.npz", help="Output map path")
    parser.add_argument("--detector", default="ORB", choices=["ORB", "SIFT"],
                        help="Feature detector type")
    parser.add_argument("--max-features", type=int, default=1000,
                        help="Max features per image")
    parser.add_argument("--altitude", type=float, default=50.0,
                        help="Camera altitude above ground during capture (metres)")
    parser.add_argument("--fx", type=float, default=640.0, help="Camera focal length fx")
    parser.add_argument("--fy", type=float, default=640.0, help="Camera focal length fy")
    parser.add_argument("--grid-spacing", type=float, default=100.0,
                        help="Physical spacing between images (metres)")
    args = parser.parse_args()

    # Expand globs
    image_paths = []
    for pattern in args.images:
        expanded = glob.glob(pattern)
        image_paths.extend(expanded if expanded else [pattern])

    if not image_paths:
        logger.error("No images found")
        sys.exit(1)

    logger.info(f"Processing {len(image_paths)} images with {args.detector}")

    # Create detector
    if args.detector == "SIFT":
        detector = cv2.SIFT_create(nfeatures=args.max_features)
    else:
        detector = cv2.ORB_create(nfeatures=args.max_features)

    all_kpts3d = []
    all_descs = []

    for i, path in enumerate(image_paths):
        # Compute grid offset (simple row-major layout)
        n_cols = max(1, int(np.sqrt(len(image_paths))))
        row = i // n_cols
        col = i % n_cols
        offset_x = col * args.grid_spacing
        offset_y = row * args.grid_spacing

        logger.info(f"  [{i+1}/{len(image_paths)}] {os.path.basename(path)} "
                    f"offset=({offset_x:.0f},{offset_y:.0f})")

        img = cv2.imread(path)
        if img is None:
            logger.warning(f"  Skipping unreadable image: {path}")
            continue

        h, w = img.shape[:2]
        kpts, descs = extract_features(path, detector, args.max_features)
        if kpts is None or descs is None or len(kpts) == 0:
            logger.warning(f"  No features extracted from {path}")
            continue

        kpts3d = assign_3d_positions(
            kpts, w, h, args.altitude, args.fx, args.fy, offset_x, offset_y
        )
        all_kpts3d.append(kpts3d)
        all_descs.append(descs)

    if not all_kpts3d:
        logger.error("No features extracted from any image")
        sys.exit(1)

    combined_kpts = np.vstack(all_kpts3d)
    combined_descs = np.vstack(all_descs)
    logger.info(f"Total features: {len(combined_kpts)}")

    # Save
    terrain_map = TerrainMap()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    terrain_map.save(
        args.output,
        combined_kpts,
        combined_descs,
        origin={"lat": 0.0, "lon": 0.0, "alt": 0.0},
    )
    logger.info(f"Map saved to {args.output}")


if __name__ == "__main__":
    main()
