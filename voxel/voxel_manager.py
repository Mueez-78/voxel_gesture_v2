"""Voxel editing with grouped undo/redo.

All mutations go through :class:`VoxelManager`.  A *stroke* (one pinch from
activation to release) is a single undo step, as is clear().
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from voxel.voxel_grid import Cell, VoxelGrid

Change = Tuple[Cell, int, int]  # (cell, old_raw, new_raw)


class VoxelManager:
    def __init__(self, grid: VoxelGrid, max_voxels: int = 20000, history_limit: int = 300):
        self.grid = grid
        self.max_voxels = max_voxels
        self.history_limit = history_limit
        self._undo: List[List[Change]] = []
        self._redo: List[List[Change]] = []
        self._open: Optional[List[Change]] = None
        self.version = 0          # bumps on every visible change -> renderer rebuilds its mesh
        self.limit_hit = False    # set when an add is refused because of max_voxels

    # -- stroke grouping -----------------------------------------------
    def begin_stroke(self) -> None:
        if self._open is None:
            self._open = []

    def end_stroke(self) -> bool:
        """Commit the open stroke as one undo step. Returns True if it changed anything."""
        changes, self._open = self._open, None
        if not changes:
            return False
        self._undo.append(changes)
        if len(self._undo) > self.history_limit:
            del self._undo[0]
        self._redo.clear()
        return True

    @property
    def stroke_open(self) -> bool:
        return self._open is not None

    def _record(self, change: Change) -> None:
        if self._open is not None:
            self._open.append(change)
        else:  # standalone edit = its own undo step
            self._undo.append([change])
            if len(self._undo) > self.history_limit:
                del self._undo[0]
            self._redo.clear()

    # -- edits -----------------------------------------------------------
    def place(self, cell: Cell, color: int, overwrite: bool = False) -> bool:
        """Add a voxel. Existing voxels are left untouched unless ``overwrite``.

        Returns True only if the grid changed (so duplicates return False).
        """
        old = self.grid.raw(cell)
        new = color + 1
        if not self.grid.in_bounds(cell) or old == new:
            return False
        if old and not overwrite:
            return False
        if not old and self.grid.count >= self.max_voxels:
            self.limit_hit = True
            return False
        self.grid.set_raw(cell, new)
        self._record((cell, old, new))
        self.version += 1
        return True

    def recolor(self, cell: Cell, color: int) -> bool:
        """Change the colour of an existing voxel (no-op on empty cells)."""
        if not self.grid.contains(cell):
            return False
        return self.place(cell, color, overwrite=True)

    def erase(self, cell: Cell) -> bool:
        old = self.grid.raw(cell)
        if not old:
            return False
        self.grid.set_raw(cell, 0)
        self._record((cell, old, 0))
        self.version += 1
        return True

    def clear(self) -> int:
        """Remove everything as a single undoable step. Returns how many were removed."""
        changes = [(c, v + 1, 0) for c, v in self.grid.cells()]
        if not changes:
            return 0
        self.grid.clear()
        self._open = None
        self._undo.append(changes)
        if len(self._undo) > self.history_limit:
            del self._undo[0]
        self._redo.clear()
        self.version += 1
        return len(changes)

    # -- history -----------------------------------------------------------
    def undo(self) -> bool:
        self.end_stroke()
        if not self._undo:
            return False
        changes = self._undo.pop()
        for cell, old, _new in reversed(changes):
            self.grid.set_raw(cell, old)
        self._redo.append(changes)
        self.version += 1
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        changes = self._redo.pop()
        for cell, _old, new in changes:
            self.grid.set_raw(cell, new)
        self._undo.append(changes)
        self.version += 1
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._undo) or bool(self._open)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def count(self) -> int:
        return self.grid.count
