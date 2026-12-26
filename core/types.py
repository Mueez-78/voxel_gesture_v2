"""Small immutable data types passed between threads and layers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class Frame:
    image: np.ndarray        # H x W x 3, uint8, RGB (already mirrored if configured)
    index: int               # monotonically increasing per source
    timestamp_ms: int        # monotonic, milliseconds since the source started


@dataclass(frozen=True)
class HandObservation:
    label: str                       # "left" | "right" as seen by the *user* (selfie view)
    landmarks: np.ndarray            # (21, 3) normalised image coords (x, y in [0,1], z relative)
    score: float = 1.0


@dataclass(frozen=True)
class TrackingResult:
    frame_index: int
    timestamp_ms: int
    aspect: float                    # frame width / height
    hands: Tuple[HandObservation, ...] = ()
    inference_ms: float = 0.0
