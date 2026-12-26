"""Colour palette for voxels (pure data, no engine imports)."""
from __future__ import annotations

from typing import List, Tuple

RGB = Tuple[int, int, int]

# Order matters: index i is stored in the grid (as i + 1) and bound to key i + 1.
PALETTE: List[Tuple[str, RGB]] = [
    ("White", (240, 240, 244)),
    ("Red", (232, 64, 64)),
    ("Orange", (245, 148, 48)),
    ("Yellow", (246, 214, 62)),
    ("Green", (96, 216, 84)),
    ("Cyan", (64, 214, 226)),
    ("Blue", (66, 120, 240)),
    ("Purple", (156, 98, 232)),
    ("Pink", (242, 120, 184)),
]

DEFAULT_COLOR_INDEX = 5  # Cyan, like the reference recording


def color_count() -> int:
    return len(PALETTE)


def color_name(index: int) -> str:
    return PALETTE[index][0]


def color_rgb(index: int) -> RGB:
    return PALETTE[index][1]


def color_rgb_float(index: int) -> Tuple[float, float, float]:
    r, g, b = PALETTE[index][1]
    return r / 255.0, g / 255.0, b / 255.0
