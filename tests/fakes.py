"""Test doubles: a synthetic camera and a scripted hand tracker (no hardware, no MediaPipe)."""
from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from core.frame_source import FrameSource, SourceUnavailable
from core.types import HandObservation, TrackingResult
from tests.hand_factory import make_hand


class FakeSource(FrameSource):
    """Yields ``count`` synthetic RGB frames (``None`` = endless); optionally fails to open or mid-stream."""
    is_live = True

    def __init__(self, count: Optional[int] = None, size=(320, 180), fail_open: bool = False,
                 fail_after: Optional[int] = None, live: bool = True, fps: float = 0.0):
        super().__init__()
        self.count, self.size_wh, self.fail_open, self.fail_after = count, size, fail_open, fail_after
        self.is_live = live
        self.fps = fps
        self.n = 0
        self.opened = False
        self.closed = False
        self.size = size

    @property
    def description(self) -> str:
        return "Fake camera"

    def open(self) -> None:
        if self.fail_open:
            raise SourceUnavailable("fake device missing")
        self.opened = True

    def read(self):
        if self.fail_after is not None and self.n >= self.fail_after:
            return None                      # transient failure: no frame, not ended
        if self.count is not None and self.n >= self.count:
            self.ended = True
            return None
        w, h = self.size_wh
        img = np.zeros((h, w, 3), np.uint8)
        img[:, :, 0] = (self.n * 7) % 256
        img[:, : w // 2, 1] = 120            # left half green: makes mirroring observable
        self.n += 1
        time.sleep(0.002)
        return img

    def close(self) -> None:
        self.closed = True


class ScriptedTracker:
    """``script(t_seconds) -> [(label, landmarks), ...]``; mimics HandTracker.detect / close."""

    def __init__(self, script: Callable[[float], Sequence[Tuple[str, np.ndarray]]], aspect: float = 16 / 9):
        self.script, self.aspect = script, aspect
        self.t0 = None
        self.closed = False
        self.calls = 0

    def detect(self, rgb, timestamp_ms: int, frame_index: int = 0) -> TrackingResult:
        self.calls += 1
        if self.t0 is None:
            self.t0 = time.monotonic()
        t = time.monotonic() - self.t0
        hands = tuple(HandObservation(l, lm, 0.99) for l, lm in self.script(t))
        h, w = rgb.shape[:2]
        return TrackingResult(frame_index, timestamp_ms, w / h, hands, 1.0)

    def close(self) -> None:
        self.closed = True


def drawing_script(t: float):
    """Right hand: point (0-0.6 s), pinch & sweep right (0.6-2.0 s), open palm after; left hand pinch-drags at 2.5-3.5 s."""
    hands: List[Tuple[str, np.ndarray]] = []
    asp = 16 / 9
    if t < 0.6:
        hands.append(("right", make_hand(curls=(0, 1, 1, 1), thumb="tucked", center=(0.40, 0.5), aspect=asp)))
    elif t < 2.0:
        x = 0.40 + (t - 0.6) * 0.12
        hands.append(("right", make_hand(curls=(0.25, 1, 1, 1), pinch=0.06, center=(x, 0.5), aspect=asp)))
    else:
        hands.append(("right", make_hand(curls=(0, 0, 0, 0), center=(0.55, 0.5), aspect=asp)))
    if 2.5 <= t < 3.6:
        x = 0.30 + (t - 2.5) * 0.12
        hands.append(("left", make_hand(curls=(0.25, 1, 1, 1), pinch=0.06, center=(x, 0.5), aspect=asp)))
    return hands
