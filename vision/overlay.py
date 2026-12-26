"""Draw the hand-tracking skeleton onto a frame (OpenCV, in place).

Style rule: the overlay must never be mistaken for 3D content.  Voxels are solid, saturated, shaded cubes in
the 9-colour palette (which includes cyan and pink, the colours the first version used for the skeleton), so
the skeleton is thin, desaturated, semi-transparent and built from lines and hollow rings only.  The one
filled marker is a small dot on the drawing fingertip, which is also where the 3D cursor ring sits.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from core.types import HandObservation
from vision.landmark_processor import HAND_CONNECTIONS, INDEX_TIP

LINE_COLOR = (205, 214, 226)     # RGB, cool grey: not a palette colour
JOINT_COLOR = (230, 235, 242)
ALPHA = 0.55                     # blend factor of the whole overlay


def draw_hands(image: np.ndarray, hands: Sequence[HandObservation]) -> None:
    import cv2
    if not hands:
        return
    h, w = image.shape[:2]
    layer = image.copy()
    ring = max(2, w // 260)
    thick = max(1, w // 700)
    for hand in hands:
        pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(layer, pts[a], pts[b], LINE_COLOR, thick, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if i == INDEX_TIP:
                cv2.circle(layer, p, ring + 1, JOINT_COLOR, -1, cv2.LINE_AA)
            else:
                cv2.circle(layer, p, ring, JOINT_COLOR, thick, cv2.LINE_AA)    # hollow ring
    cv2.addWeighted(layer, ALPHA, image, 1.0 - ALPHA, 0.0, dst=image)
