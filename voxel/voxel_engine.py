"""High-level voxel tools: pen/eraser/paint strokes and mesh generation."""
from __future__ import annotations

import enum
import math
from typing import List, Optional, Tuple

import numpy as np

from rendering.lighting import shade
from voxel.voxel_grid import Cell, VoxelGrid
from voxel.voxel_manager import VoxelManager
from voxel.voxel_materials import DEFAULT_COLOR_INDEX, PALETTE, color_count


class Tool(enum.Enum):
    CURSOR = "cursor"   # pointing; pinch recolours the voxel under the cursor
    DRAW = "draw"
    ERASER = "eraser"
    ROTATE = "rotate"   # scene manipulation only; never edits voxels


def traverse_cells(p0, p1, max_cells: int = 64) -> List[Cell]:
    """Face-connected cells crossed by the segment p0 -> p1 (continuous cell coords).

    Amanatides & Woo voxel traversal.  Consecutive cells differ by exactly one
    unit along one axis, so a drawn line never has diagonal gaps.  Cells are
    centred on integers (boundaries at i +- 0.5).  The result always contains
    the start and end cells and is truncated to ``max_cells`` (the *end* is
    kept, so the pen still arrives at the cursor after a huge jump).
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    cell = [int(math.floor(x + 0.5)) for x in p0]
    end = [int(math.floor(x + 0.5)) for x in p1]
    cells = [tuple(cell)]
    d = p1 - p0
    step = [0, 0, 0]
    t_max = [math.inf] * 3
    t_delta = [math.inf] * 3
    for a in range(3):
        if d[a] > 0:
            step[a] = 1
            t_max[a] = (cell[a] + 0.5 - p0[a]) / d[a]
            t_delta[a] = 1.0 / d[a]
        elif d[a] < 0:
            step[a] = -1
            t_max[a] = (cell[a] - 0.5 - p0[a]) / d[a]
            t_delta[a] = -1.0 / d[a]
    guard = int(sum(abs(end[a] - cell[a]) for a in range(3))) + 3
    while cell != end and guard > 0:
        guard -= 1
        a = min(range(3), key=lambda i: t_max[i])
        if t_max[a] > 1.0 + 1e-9 or step[a] == 0:
            break
        cell[a] += step[a]
        t_max[a] += t_delta[a]
        cells.append(tuple(cell))
    if tuple(cell) != tuple(end):  # numerical edge case: finish axis by axis
        for a in range(3):
            while cell[a] != end[a]:
                cell[a] += 1 if end[a] > cell[a] else -1
                cells.append(tuple(cell))
    if len(cells) > max_cells:
        cells = cells[-max_cells:]
    return cells


class VoxelEngine:
    """Owns the grid, history and the current tool/colour."""

    def __init__(self, half_extent: int = 16, max_voxels: int = 20000,
                 history_limit: int = 300, max_cells_per_update: int = 64):
        self.grid = VoxelGrid(half_extent)
        self.manager = VoxelManager(self.grid, max_voxels, history_limit)
        self.tool = Tool.DRAW
        self.color_index = DEFAULT_COLOR_INDEX
        self.grid_visible = True
        self.max_cells_per_update = max_cells_per_update
        self._last: Optional[np.ndarray] = None   # last continuous cell position of the pen

    # -- colour ----------------------------------------------------------
    def set_color(self, index: int) -> None:
        if not 0 <= index < color_count():
            raise ValueError(f"colour index {index} out of range")
        self.color_index = index

    def cycle_color(self, step: int = 1) -> int:
        self.color_index = (self.color_index + step) % color_count()
        return self.color_index

    # -- strokes -----------------------------------------------------------
    @property
    def stroke_active(self) -> bool:
        return self._last is not None

    def begin_stroke(self) -> None:
        self.manager.begin_stroke()
        self._last = None

    def stroke_to(self, local_pos, mode: Optional[Tool] = None) -> int:
        """Advance the pen to ``local_pos`` (continuous cell coords). Returns #cells changed."""
        mode = mode or self.tool
        p = np.asarray(local_pos, dtype=float)
        if not self.manager.stroke_open:
            self.manager.begin_stroke()
        if self._last is None:
            cells = [VoxelGrid.snap(p)]
        else:
            cells = traverse_cells(self._last, p, self.max_cells_per_update)
        self._last = p
        changed = 0
        for c in cells:
            if mode is Tool.DRAW:
                changed += self.manager.place(c, self.color_index)
            elif mode is Tool.ERASER:
                changed += self.manager.erase(c)
            elif mode is Tool.CURSOR:
                changed += self.manager.recolor(c, self.color_index)
        return changed

    def end_stroke(self) -> bool:
        self._last = None
        return self.manager.end_stroke()

    # -- convenience passthroughs -------------------------------------------
    def undo(self) -> bool:
        self._last = None
        return self.manager.undo()

    def redo(self) -> bool:
        return self.manager.redo()

    def clear(self) -> int:
        self._last = None
        return self.manager.clear()

    @property
    def count(self) -> int:
        return self.manager.count


# ---------------------------------------------------------------------------
# Mesh generation (pure numpy; the renderer just uploads the arrays)
# ---------------------------------------------------------------------------
_FACES = [  # (normal, four corner offsets in CCW order seen from outside)
    ((1, 0, 0), [(0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5)]),
    ((-1, 0, 0), [(-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5), (-0.5, -0.5, -0.5)]),
    ((0, 1, 0), [(-0.5, 0.5, -0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5)]),
    ((0, -1, 0), [(-0.5, -0.5, 0.5), (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5)]),
    ((0, 0, 1), [(0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ((0, 0, -1), [(-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.5, -0.5, -0.5)]),
]
_PALETTE_RGB = np.array([c for _n, c in PALETTE], dtype=np.float32) / 255.0


def build_mesh_arrays(grid: VoxelGrid, inset: float = 0.0):
    """Return ``(vertices, triangles, colors, normals)`` for the exposed faces of ``grid``.

    Only faces not hidden by a neighbour are emitted (hidden-face culling), so a
    solid 10x10x10 block costs 600 quads instead of 6000.  Vertices are in cell
    units (cell centres on integers).  ``inset`` shrinks each cube slightly to
    leave a visible seam between neighbours.
    """
    occ = grid.data != 0
    h = grid.half
    verts: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    norms: List[np.ndarray] = []
    for fi, (n, corners) in enumerate(_FACES):
        axis = int(np.argmax(np.abs(n)))
        sign = n[axis]
        nb = np.zeros_like(occ)
        sl_dst = [slice(None)] * 3
        sl_src = [slice(None)] * 3
        if sign > 0:
            sl_dst[axis], sl_src[axis] = slice(0, -1), slice(1, None)
        else:
            sl_dst[axis], sl_src[axis] = slice(1, None), slice(0, -1)
        nb[tuple(sl_dst)] = occ[tuple(sl_src)]       # neighbour occupancy in the face direction
        exposed = occ & ~nb
        idx = np.argwhere(exposed)
        if idx.size == 0:
            continue
        centres = (idx - h).astype(np.float32)
        corner_arr = np.array(corners, dtype=np.float32) * (1.0 - inset)
        v = centres[:, None, :] + corner_arr[None, :, :]            # (m, 4, 3)
        verts.append(v.reshape(-1, 3))
        rgb = _PALETTE_RGB[grid.data[exposed] - 1] * shade(fi)       # (m, 3)
        c = np.concatenate([rgb, np.ones((rgb.shape[0], 1), np.float32)], axis=1)
        cols.append(np.repeat(c, 4, axis=0))
        norms.append(np.repeat(np.array([n], np.float32), v.shape[0] * 4, axis=0))
    if not verts:
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32),
                np.zeros((0, 4), np.float32), np.zeros((0, 3), np.float32))
    vertices = np.concatenate(verts)
    colors = np.concatenate(cols)
    normals = np.concatenate(norms)
    quads = vertices.shape[0] // 4
    base = (np.arange(quads, dtype=np.int32) * 4)[:, None]
    tris = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], axis=1).reshape(-1, 3).astype(np.int32)
    return vertices, tris, colors, normals
