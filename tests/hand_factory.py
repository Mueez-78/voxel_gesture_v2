"""Synthetic MediaPipe-style hands for tests (no camera, no MediaPipe needed).

The hand is a simple kinematic model in a palm frame (units of palm length P,
x toward the pinky side, y toward the fingertips).  Finger ``curl`` in [0, 1]
folds the finger toward the camera, which in a 2D projection shortens it by
cos(cumulative bend) - the same foreshortening a real camera sees.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

# (MCP position in palm frame, segment lengths prox/mid/dist)
_FINGERS = [
    ((-0.28, 0.96), (0.40, 0.22, 0.19)),   # index   5..8
    ((-0.02, 1.00), (0.44, 0.25, 0.20)),   # middle  9..12
    ((0.22, 0.97), (0.41, 0.23, 0.19)),    # ring    13..16
    ((0.45, 0.88), (0.32, 0.17, 0.16)),    # pinky   17..20
]
_THUMB_OUT = [(-0.25, 0.25), (-0.50, 0.50), (-0.70, 0.65), (-0.90, 0.80)]
_THUMB_TUCKED = [(-0.25, 0.25), (-0.30, 0.45), (-0.15, 0.52), (0.10, 0.55)]


def make_hand(curls: Sequence[float] = (0, 0, 0, 0), thumb: str = "out", pinch: float = None,
              center: Tuple[float, float] = (0.5, 0.7), size: float = 0.2, aspect: float = 16 / 9,
              rotation_deg: float = 0.0, pinch_dir: Tuple[float, float] = (-1.0, 0.0)) -> np.ndarray:
    """Return (21, 3) *normalised* landmarks.

    ``size`` is the palm length in image heights.  ``pinch`` (if given) is the
    thumb-tip/index-tip distance in palm lengths, applied along ``pinch_dir``
    (image units, so (-1,0) is horizontal and (0,-1) vertical).
    """
    pts = np.zeros((21, 2))
    pts[0] = (0.0, 0.0)

    def finger(base, lens, curl):
        out = [base]
        p = np.array(base, dtype=float)
        cum = 0.0
        for seg, (ln, bend) in enumerate(zip(lens, (90.0, 100.0, 60.0))):
            cum += bend * curl
            p = p + np.array([0.0, ln * math.cos(math.radians(cum))])
            out.append(tuple(p))
        return out

    for fi, (base, lens) in enumerate(_FINGERS):
        chain = finger(base, lens, curls[fi])
        pts[5 + 4 * fi: 9 + 4 * fi] = chain
    thumb_pts = _THUMB_OUT if thumb == "out" else _THUMB_TUCKED
    pts[1:5] = thumb_pts
    if pinch is not None:
        d = np.array(pinch_dir, dtype=float)
        d /= np.linalg.norm(d)
        # pinch distance is specified in palm lengths -> direction is already in image units
        pts[4] = pts[8] + d * pinch
        pts[3] = (pts[2] + pts[4]) / 2
    # palm-frame -> image units: scale, rotate, flip y (image y grows downward)
    th = math.radians(rotation_deg)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    img = (pts * size) @ rot.T
    img[:, 1] *= -1.0
    img += np.array([center[0] * aspect, center[1]])
    lm = np.zeros((21, 3))
    lm[:, 0] = img[:, 0] / aspect       # back to normalised x
    lm[:, 1] = img[:, 1]
    return lm


def open_palm(**kw):    return make_hand(curls=(0, 0, 0, 0), thumb="out", **kw)
def fist(**kw):         return make_hand(curls=(1, 1, 1, 1), thumb="tucked", **kw)
def two_fingers(**kw):  return make_hand(curls=(0, 0, 1, 1), thumb="tucked", **kw)
def point(**kw):        return make_hand(curls=(0, 1, 1, 1), thumb="tucked", **kw)
