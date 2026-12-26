"""Ursina scene: video background, voxel mesh, grid, cursor and placement preview.

Rendering cost model: all voxels are ONE mesh entity rebuilt (vectorised, hidden
faces culled) only when the voxel data changes, and at most ~20 Hz while
drawing.  The video is ONE texture whose pixels are replaced in place each frame.
"""
from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import numpy as np
from ursina import Entity, Mesh, Texture, camera, color

from config import AppConfig
from core.geometry import SceneTransform, tan_half_fov, unproject
from rendering.camera_controller import SceneController
from ui.layout import Layout, fit_rect
from voxel.voxel_engine import VoxelEngine, build_mesh_arrays
from voxel.voxel_materials import color_rgb_float

MESH_REBUILD_MIN_INTERVAL = 0.05


class SceneManager:
    def __init__(self, cfg: AppConfig, engine: VoxelEngine, controller: SceneController):
        self.cfg, self.engine, self.ctl = cfg, engine, controller
        # The projection maths assumes the camera sits at the origin looking down +z.
        # (Ursina's default camera is at z = -20, which silently shifts every depth by 20.)
        camera.position = (0, 0, 0)
        camera.rotation = (0, 0, 0)
        camera.fov = cfg.scene.camera_hfov_deg
        self.layout: Optional[Layout] = None
        self.video_opacity = cfg.scene.video_opacity
        self.video_visible = True
        self._frame_aspect = 16 / 9
        self._tex: Optional[Texture] = None
        self._tex_size = (0, 0)

        # video plane (child of the camera, far behind everything)
        self.video = Entity(parent=camera, model="quad", z=cfg.scene.video_depth, color=color.rgba(1, 1, 1, self.video_opacity), visible=False)

        # voxel root: its transform mirrors SceneTransform (position/rotation/scale)
        self.root = Entity()
        self.voxel_entity = Entity(parent=self.root, model=None, double_sided=False)
        self.grid_entity = Entity(parent=self.root)
        self._build_grid()

        self.preview = Entity(parent=self.root, model="cube", color=color.rgba(1, 1, 1, 0.28), scale=1.0, visible=False)
        self.preview_edges = Entity(parent=self.preview, model="wireframe_cube", color=color.rgba(1, 1, 1, 0.9), scale=1.0)
        self.cursor = Entity(model="sphere", color=color.rgba(1, 1, 1, 0.55), scale=0.2, visible=False)
        self.cursor_ring = Entity(parent=self.cursor, model="circle", color=color.rgba(1, 1, 1, 0.0), scale=1.0, visible=False)

        self._mesh_version = -1
        self._last_rebuild = 0.0
        self._pose_version = -1
        self._applied_size = engine.grid.half

    # ---------------------------------------------------------------- lens helpers
    @staticmethod
    def lens_tans() -> Tuple[float, float]:
        h, v = camera.perspective_lens.get_fov()
        return tan_half_fov(h, v)

    # ---------------------------------------------------------------------- layout
    def set_layout(self, layout: Layout) -> None:
        self.layout = layout
        self._fit_video()
        cu, cv, _fw, _fh = layout.workspace_fractions()
        tan_h, tan_v = self.lens_tans()
        # put the pivot under the workspace centre (not the window centre)
        off = unproject(cu, cv, self.cfg.scene.pivot_depth, tan_h, tan_v)
        self.ctl.set_center_offset([off[0], off[1], 0.0])

    def _fit_video(self) -> None:
        if not self.layout:
            return
        rect = fit_rect(self._frame_aspect, self.layout.workspace)
        tan_h, tan_v = self.lens_tans()
        d = self.cfg.scene.video_depth
        half_w, half_h = self.layout.aspect / 2.0, 0.5
        cx = (rect[0] + rect[2]) / 2.0 / half_w     # -1..1 across the window
        cy = (rect[1] + rect[3]) / 2.0 / half_h
        w = (rect[2] - rect[0]) / (2 * half_w)
        h = (rect[3] - rect[1]) / (2 * half_h)
        self.video.position = (cx * d * tan_h, cy * d * tan_v, d)
        self.video.scale = (w * 2 * d * tan_h, h * 2 * d * tan_v, 1)
        self._video_rect_uv = ((rect[0] + half_w) / self.layout.aspect, 0.5 - rect[3],
                               (rect[2] - rect[0]) / self.layout.aspect, rect[3] - rect[1])

    def video_uv_to_window_uv(self, u: float, v: float) -> Tuple[float, float]:
        """Map a point in the *camera image* (u, v in [0,1]) to window fractions.

        The video is letterboxed into the workspace, so an image point sits at
        ``rect_origin + (u, v) * rect_size`` of the window.
        """
        x0, y0, w, h = getattr(self, "_video_rect_uv", (0.0, 0.0, 1.0, 1.0))
        return x0 + u * w, y0 + v * h

    # ----------------------------------------------------------------------- video
    def update_video(self, rgb: np.ndarray, aspect: Optional[float] = None) -> None:
        h, w = rgb.shape[:2]
        if (w, h) != self._tex_size:
            from PIL import Image
            self._tex = Texture(Image.new("RGB", (w, h), (0, 0, 0)))
            self._tex_size = (w, h)
            # Reused upload buffer. Uploading 3-channel data into Ursina's RGBA texture makes Panda
            # write alpha = 0 (an invisible quad), so we upload RGBA with alpha pre-filled to 255.
            self._rgba = np.full((h, w, 4), 255, dtype=np.uint8)
            self.video.texture = self._tex
            self._frame_aspect = w / h
            self._fit_video()
        # OpenGL texture rows start at the bottom -> upload vertically flipped; reuse the same texture.
        self._rgba[:, :, :3] = rgb[::-1]
        self._tex._texture.set_ram_image_as(self._rgba, "RGBA")
        if not self.video.visible and self.video_visible:
            self.video.visible = True

    def set_video_opacity(self, a: float) -> None:
        self.video_opacity = float(np.clip(a, 0.0, 1.0))
        self.video.color = color.rgba(1, 1, 1, self.video_opacity)

    def set_video_visible(self, v: bool) -> None:
        self.video_visible = v
        self.video.visible = v and self._tex is not None

    # ------------------------------------------------------------------------ grid
    def _build_grid(self) -> None:
        h = self.engine.grid.half
        lo, hi = -h - 0.5, h - 0.5
        verts, cols, segs = [], [], []

        def seg(a, b, c):
            i = len(verts)
            verts.extend([a, b])
            cols.extend([c, c])
            segs.append((i, i + 1))

        faint = (1, 1, 1, 0.07)
        major = (1, 1, 1, 0.16)
        for k in range(h * 2 + 1):          # floor grid at the bottom of the volume
            v = lo + k
            c = major if k % 8 == 0 else faint
            seg((lo, lo, v), (hi, lo, v), c)
            seg((v, lo, lo), (v, lo, hi), c)
        box = (1, 1, 1, 0.22)                # bounding box edges
        corners = [(x, y, z) for x in (lo, hi) for y in (lo, hi) for z in (lo, hi)]
        for a in corners:
            for b in corners:
                if sum(1 for i in range(3) if a[i] != b[i]) == 1 and a < b:
                    seg(a, b, box)
        axis_len = hi
        seg((0, lo, 0), (axis_len, lo, 0), (0.9, 0.35, 0.35, 0.8))   # X
        seg((0, lo, 0), (0, axis_len, 0), (0.45, 0.85, 0.45, 0.8))   # Y
        seg((0, lo, 0), (0, lo, axis_len), (0.4, 0.55, 0.95, 0.8))   # Z
        self.grid_entity.model = Mesh(vertices=verts, triangles=segs, colors=[c for c in cols], mode="line", thickness=1, static=True)
        self.grid_entity.visible = self.engine.grid_visible

    def set_grid_visible(self, v: bool) -> None:
        self.engine.grid_visible = v
        self.grid_entity.visible = v

    # ------------------------------------------------------------------- transform
    def sync_pose(self, force: bool = False) -> None:
        t = self.ctl.transform
        if not force and self._pose_version == self.ctl.version:
            return
        self._pose_version = self.ctl.version
        self.root.position = tuple(t.pivot)
        self.root.rotation = (t.pitch, t.yaw, 0)
        self.root.scale = t.scale

    # ------------------------------------------------------------------------ mesh
    def sync_mesh(self, force: bool = False) -> bool:
        ver = self.engine.manager.version
        if ver == self._mesh_version and not force:
            return False
        now = time.perf_counter()
        if not force and now - self._last_rebuild < MESH_REBUILD_MIN_INTERVAL:
            return False                       # throttle while drawing; picked up next frame
        self._last_rebuild = now
        self._mesh_version = ver
        v, t, c, n = build_mesh_arrays(self.engine.grid, inset=0.03)
        if len(v) == 0:
            self.voxel_entity.model = None
            return True
        self.voxel_entity.model = Mesh(
            vertices=v.ravel(), triangles=t.astype(np.uint32).ravel(), colors=c.ravel(),
            normals=n.ravel(), static=False)
        return True

    # ---------------------------------------------------------------------- cursor
    def cursor_world_from_image(self, u: float, v: float, depth: float) -> np.ndarray:
        """Camera-image point (u, v) at forward distance ``depth`` -> world point (exact inverse of projection)."""
        wu, wv = self.video_uv_to_window_uv(u, v)
        tan_h, tan_v = self.lens_tans()
        return unproject(wu, wv, depth, tan_h, tan_v)

    def window_uv_to_world(self, wu: float, wv: float, depth: float) -> np.ndarray:
        tan_h, tan_v = self.lens_tans()
        return unproject(wu, wv, depth, tan_h, tan_v)

    def show_cursor(self, world: Optional[np.ndarray], mode: str, active: bool) -> None:
        if world is None:
            self.cursor.visible = False
            return
        self.cursor.visible = True
        self.cursor.position = tuple(world)
        s = 0.16 * float(world[2]) / self.cfg.scene.pivot_depth * 1.0   # constant apparent size at any depth
        self.cursor.scale = max(0.05, s)
        if mode == "erase":
            col = (0.95, 0.35, 0.38)
        elif mode == "cursor":
            col = (1, 1, 1)
        else:
            col = color_rgb_float(self.engine.color_index)
        self.cursor.color = color.rgba(*col, 0.95 if active else 0.55)

    def show_preview(self, cell: Optional[Tuple[int, int, int]], mode: str) -> None:
        if cell is None or not self.engine.grid.in_bounds(cell):
            self.preview.visible = False
            return
        self.preview.visible = True
        self.preview.position = cell
        if mode == "erase":
            col = (0.95, 0.35, 0.38)
        elif mode == "cursor":
            col = (1, 1, 1)
        else:
            col = color_rgb_float(self.engine.color_index)
        self.preview.color = color.rgba(*col, 0.30)
        self.preview_edges.color = color.rgba(*col, 1.0)

    def destroy(self) -> None:
        from ursina import destroy
        for e in (self.video, self.root, self.cursor):
            destroy(e)
