"""Draw the hand skeleton onto a frame (OpenCV, in place)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from core.types import HandObservation
from vision.landmark_processor import HAND_CONNECTIONS

_COLORS = {"right": (255, 90, 220), "left": (80, 230, 255)}   # RGB


def draw_hands(image: np.ndarray, hands: Sequence[HandObservation]) -> None:
    import cv2
    h, w = image.shape[:2]
    r = max(2, w // 320)
    for hand in hands:
        col = _COLORS.get(hand.label, (255, 255, 255))
        pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], col, max(1, r // 2), cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, p, r, col, -1, cv2.LINE_AA)
