"""Face shading for the voxel mesh.

Shading is baked into vertex colours (a fixed light from above/front-left), so
the voxel mesh looks identical on every GPU/driver and needs no shaders or
scene lights.  This module has no engine imports and is unit-testable.
"""
from __future__ import annotations

# brightness multiplier per face normal: (+x, -x, +y, -y, +z, -z)
FACE_SHADES = (0.80, 0.68, 1.00, 0.50, 0.74, 0.62)
AMBIENT_FLOOR = 0.35


def shade(face_index: int) -> float:
    return max(AMBIENT_FLOOR, FACE_SHADES[face_index])
