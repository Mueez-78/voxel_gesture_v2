"""Dense, bounded 3D voxel storage.

A numpy ``uint8`` cube is the whole data structure: 0 means empty and
``k + 1`` means "palette colour k".  A 32^3 grid is 32 KiB, lookups are O(1),
duplicates are impossible by construction (a cell holds one value), and mesh
generation can be vectorised.
"""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np

Cell = Tuple[int, int, int]


class VoxelGrid:
    def __init__(self, half_extent: int = 16):
        if half_extent < 1:
            raise ValueError("half_extent must be >= 1")
        self.half = int(half_extent)
        self.size = 2 * self.half
        self.data = np.zeros((self.size,) * 3, dtype=np.uint8)
        self._count = 0

    # -- coordinates ---------------------------------------------------
    @staticmethod
    def snap(local_pos) -> Cell:
        """Continuous cell coordinates -> integer cell (cells are centred on integers)."""
        return (int(np.floor(local_pos[0] + 0.5)),
                int(np.floor(local_pos[1] + 0.5)),
                int(np.floor(local_pos[2] + 0.5)))

    def in_bounds(self, cell: Cell) -> bool:
        h = self.half
        return all(-h <= c < h for c in cell)

    def _idx(self, cell: Cell) -> Cell:
        h = self.half
        return (cell[0] + h, cell[1] + h, cell[2] + h)

    # -- access ----------------------------------------------------------
    def raw(self, cell: Cell) -> int:
        """Stored value (0 = empty, k+1 = colour k). Out-of-bounds reads as empty."""
        if not self.in_bounds(cell):
            return 0
        return int(self.data[self._idx(cell)])

    def get(self, cell: Cell) -> Optional[int]:
        v = self.raw(cell)
        return v - 1 if v else None

    def contains(self, cell: Cell) -> bool:
        return self.raw(cell) != 0

    def set_raw(self, cell: Cell, value: int) -> bool:
        """Store ``value`` (0 clears). Returns False if out of bounds."""
        if not self.in_bounds(cell):
            return False
        i = self._idx(cell)
        old = int(self.data[i])
        if old == value:
            return True
        self.data[i] = value
        self._count += (value != 0) - (old != 0)
        return True

    def clear(self) -> None:
        self.data.fill(0)
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def cells(self) -> Iterator[Tuple[Cell, int]]:
        h = self.half
        for idx in np.argwhere(self.data):
            i, j, k = (int(idx[0]), int(idx[1]), int(idx[2]))
            yield (i - h, j - h, k - h), int(self.data[i, j, k]) - 1
