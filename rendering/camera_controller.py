"""Scene (orbit/zoom/pan) state and mouse interaction.

The camera itself never moves: it sits at the origin and matches the webcam
view, so the 3D cursor can be placed exactly under a fingertip.  "Orbiting"
rotates the voxel scene about its pivot instead, which is mathematically
equivalent to orbiting the camera around the scene.
"""
from __future__ import annotations

import numpy as np

from config import SceneConfig, VoxelConfig
from core.geometry import SceneTransform


class SceneController:
    def __init__(self, scene_cfg: SceneConfig, voxel_cfg: VoxelConfig):
        self.scene_cfg = scene_cfg
        self.voxel_cfg = voxel_cfg
        self.transform = SceneTransform(pivot_depth=scene_cfg.pivot_depth, voxel_size=voxel_cfg.voxel_size)
        self.version = 0     # bumps when the pose changes (renderer syncs lazily)

    # -- state -------------------------------------------------------------------
    def reset(self) -> None:
        t = self.transform
        t.yaw = t.pitch = 0.0
        t.zoom = 1.0
        t.pan = np.zeros(3)
        self.version += 1

    def orbit(self, d_yaw: float, d_pitch: float) -> None:
        t = self.transform
        t.yaw = (t.yaw + d_yaw + 180.0) % 360.0 - 180.0
        t.pitch = float(np.clip(t.pitch + d_pitch, -89.0, 89.0))
        self.version += 1

    def zoom_by(self, factor: float) -> None:
        t = self.transform
        t.zoom = float(np.clip(t.zoom * factor, self.scene_cfg.zoom_min, self.scene_cfg.zoom_max))
        self.version += 1

    def pan_by(self, dx: float, dy: float, dz: float = 0.0) -> None:
        self.transform.pan = self.transform.pan + np.array([dx, dy, dz])
        self.version += 1

    def set_voxel_size(self, size: float) -> float:
        size = float(np.clip(size, self.voxel_cfg.voxel_size_min, self.voxel_cfg.voxel_size_max))
        self.transform.voxel_size = size
        self.version += 1
        return size

    def set_center_offset(self, offset) -> None:
        self.transform.center_offset = np.asarray(offset, dtype=float)
        self.version += 1
