# Maps Directory

Place your terrain feature map files here.

## Expected Format

Files should be `.npz` archives containing:

| Key | Shape | dtype | Description |
|-----|-------|-------|-------------|
| `keypoints_3d` | (N, 3) | float32 | 3D world coordinates of map features |
| `descriptors` | (N, D) | uint8 | ORB (D=32) or SIFT (D=128) descriptors |
| `origin` | dict | — | `{lat, lon, alt}` of local coordinate origin |

## Creating a Map

Use the map builder tool:

```bash
python tools/map_builder.py \
  --images /path/to/aerial/images/*.jpg \
  --output maps/terrain_map.npz \
  --detector ORB \
  --altitude 50.0 \
  --grid-spacing 100.0
```

For production maps, use a proper Structure-from-Motion pipeline (e.g. COLMAP)
to get accurate 3D positions, then export in the format above.

## Default Config

The default map path is `maps/terrain_map.npz` — configurable via `config/default.yaml`:

```yaml
map_matching:
  map_file: "maps/terrain_map.npz"
```

If no map file exists, the system automatically uses a **synthetic dummy map**
for simulation / testing purposes.
