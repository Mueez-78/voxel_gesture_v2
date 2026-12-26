"""Static hand-pose classification from landmark geometry.

Everything here is a pure function of a (21, 3) landmark array in *image
units* (see ``to_image_units``).  Nothing is time-dependent: hysteresis,
debouncing and tracking-loss handling live in ``gestures/gesture_state.py``.

Finger "extended" test (rotation invariant): the tip is further from the wrist
than the PIP joint by ``extension_ratio``.  A straight finger has
tip/pip wrist distance ~1.3-1.4; a curled finger < 1.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from vision import landmark_processor as L


class Pose(enum.Enum):
    UNKNOWN = "unknown"
    POINT = "point"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    TWO_FINGERS = "two_fingers"


@dataclass(frozen=True)
class PoseFeatures:
    pose: Pose
    pinch_ratio: float
    palm_size: float
    index_ext: bool
    middle_ext: bool
    ring_ext: bool
    pinky_ext: bool
    thumb_ext: bool
    fingers_curled: bool   # index+middle+ring+pinky all curled (fist-like), regardless of the thumb
    index_ext_ratio: float = 1.0   # wrist->tip / wrist->PIP for the index finger
    fist_like: bool = False        # index strongly curled AND middle/ring/pinky curled


_FINGERS = (
    (L.INDEX_PIP, L.INDEX_TIP),
    (L.MIDDLE_PIP, L.MIDDLE_TIP),
    (L.RING_PIP, L.RING_TIP),
    (L.PINKY_PIP, L.PINKY_TIP),
)


def finger_extended(lm: np.ndarray, pip: int, tip: int, ratio: float) -> bool:
    return L.dist2d(lm, L.WRIST, tip) > ratio * L.dist2d(lm, L.WRIST, pip)


def thumb_extended(lm: np.ndarray, ratio: float = 1.05) -> bool:
    """Thumb is out when its tip is clearly further from the pinky knuckle than its IP joint."""
    return L.dist2d(lm, L.THUMB_TIP, L.PINKY_MCP) > ratio * L.dist2d(lm, L.THUMB_IP, L.PINKY_MCP)


def analyse(lm: np.ndarray, extension_ratio: float = 1.10) -> PoseFeatures:
    idx, mid, ring, pinky = (finger_extended(lm, p, t, extension_ratio) for p, t in _FINGERS)
    thumb = thumb_extended(lm)
    if idx and mid and ring and pinky:
        pose = Pose.OPEN_PALM
    elif not (idx or mid or ring or pinky):
        pose = Pose.FIST
    elif idx and mid and not ring and not pinky:
        pose = Pose.TWO_FINGERS
    elif idx and not mid and not ring and not pinky:
        pose = Pose.POINT
    else:
        pose = Pose.UNKNOWN
    idx_e = L.dist2d(lm, L.WRIST, L.INDEX_TIP) / max(1e-9, L.dist2d(lm, L.WRIST, L.INDEX_PIP))
    return PoseFeatures(
        index_ext_ratio=idx_e,
        fist_like=(idx_e < 0.95 and not (mid or ring or pinky)),
        pose=pose, pinch_ratio=L.pinch_ratio(lm), palm_size=L.palm_size(lm),
        index_ext=idx, middle_ext=mid, ring_ext=ring, pinky_ext=pinky, thumb_ext=thumb,
        fingers_curled=not (idx or mid or ring or pinky),
    )


def cursor_point(lm: np.ndarray, features: PoseFeatures, pinch_on: float) -> Tuple[float, float]:
    """Image-space (x, y) in *image units* the 3D cursor should follow.

    * fist: the palm centre (a curled index fingertip is meaningless);
    * otherwise the index tip, blended toward the thumb/index midpoint as the
      fingers close, so the pinch point stays put when the pinch triggers
      instead of jumping by half a finger (the index tip moves toward the thumb).
    """
    if features.pose is Pose.FIST:
        c = (lm[L.WRIST] + lm[L.MIDDLE_MCP]) * 0.5
        return float(c[0]), float(c[1])
    idx, thumb = lm[L.INDEX_TIP], lm[L.THUMB_TIP]
    # w = 0 when the hand is open (ratio >= 1.0), 1 at/below the pinch threshold
    w = float(np.clip((1.0 - features.pinch_ratio) / max(1e-6, 1.0 - pinch_on), 0.0, 1.0))
    p = idx + 0.5 * w * (thumb - idx)
    return float(p[0]), float(p[1])
