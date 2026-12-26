"""Landmark smoothing and hand-size geometry (pure numpy, no CV libraries)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20
NUM_LANDMARKS = 21

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


class OneEuroFilter:
    """One-Euro filter (Casiez et al. 2012) over numpy arrays of any shape.

    Slow movement is heavily smoothed (kills jitter); fast movement is barely
    smoothed (keeps lag low) because the cutoff rises with speed (``beta``).
    """

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.08, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: Optional[np.ndarray] = None
        self._dx: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None or self._t is None or t <= self._t:
            if self._x is None or self._t is None:
                self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return self._x.copy()
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x.copy()


class HandSmoother:
    """One filter per hand label; reset when that hand is lost."""

    def __init__(self, enabled: bool = True, min_cutoff: float = 1.5, beta: float = 0.08,
                 d_cutoff: float = 1.0):
        self.enabled = enabled
        self._params = (min_cutoff, beta, d_cutoff)
        self._filters: Dict[str, OneEuroFilter] = {}

    def smooth(self, label: str, landmarks: np.ndarray, t: float) -> np.ndarray:
        if not self.enabled:
            return landmarks
        f = self._filters.get(label)
        if f is None:
            f = self._filters[label] = OneEuroFilter(*self._params)
        return f(landmarks, t)

    def forget(self, label: str) -> None:
        f = self._filters.get(label)
        if f:
            f.reset()

    def configure(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            for f in self._filters.values():
                f.reset()


def to_image_units(landmarks: np.ndarray, aspect: float) -> np.ndarray:
    """Scale normalised landmarks so 1 unit is the same physical length in x, y and z.

    MediaPipe normalises x by image width and y by image height, so a 16:9
    frame stretches horizontal distances by 1/1.78 relative to vertical ones.
    The prototype compared raw normalised distances and was ~1.8x less
    sensitive vertically.  Multiplying x (and z, which shares x's scale) by the
    aspect ratio makes all axes comparable (units: image heights).
    """
    out = np.asarray(landmarks, dtype=np.float64).copy()
    out[:, 0] *= aspect
    out[:, 2] *= aspect
    return out


def dist2d(lm: np.ndarray, a: int, b: int) -> float:
    return float(math.hypot(lm[a, 0] - lm[b, 0], lm[a, 1] - lm[b, 1]))


def palm_size(lm: np.ndarray) -> float:
    """Apparent hand scale: mean wrist->(index, middle, ring) knuckle distance (2D, image units)."""
    return (dist2d(lm, WRIST, INDEX_MCP) + dist2d(lm, WRIST, MIDDLE_MCP) + dist2d(lm, WRIST, RING_MCP)) / 3.0


def pinch_ratio(lm: np.ndarray) -> float:
    """Thumb-tip to index-tip distance in units of palm size (scale invariant)."""
    size = palm_size(lm)
    if size < 1e-6:
        return float("inf")
    return dist2d(lm, THUMB_TIP, INDEX_TIP) / size
