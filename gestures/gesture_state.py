"""Per-hand gesture state machine: hysteresis, debouncing, tracking-loss handling.

The recogniser (``vision.gesture_recognizer``) is stateless.  This class turns
its noisy per-frame answers into stable gestures:

* **Pinch hysteresis** - separate on/off thresholds (``pinch_on`` < ``pinch_off``)
  so a hand hovering at the threshold does not flicker.
* **Debouncing** - a new gesture must be seen for N consecutive frames.
* **Tracking loss** - if the hand disappears, its last state is held for
  ``tracking_loss_grace_s`` (bridges 1-3 dropped frames) and then dropped to
  ``NONE``, which the controller treats as a release.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

from config import GestureConfig
from vision.gesture_recognizer import Pose, PoseFeatures


class Gesture(enum.Enum):
    NONE = "none"                # hand not tracked
    UNKNOWN = "unknown"          # tracked, no specific pose (relaxed hand)
    POINT = "point"
    PINCH = "pinch"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    TWO_FINGERS = "two_fingers"


_POSE_TO_GESTURE = {
    Pose.UNKNOWN: Gesture.UNKNOWN, Pose.POINT: Gesture.POINT, Pose.OPEN_PALM: Gesture.OPEN_PALM,
    Pose.FIST: Gesture.FIST, Pose.TWO_FINGERS: Gesture.TWO_FINGERS,
}


@dataclass(frozen=True)
class HandState:
    label: str
    gesture: Gesture
    tracked: bool                    # False while bridging a short dropout or when lost
    entered_at: float                # time the current gesture became active
    held_s: float                    # how long it has been active
    changed: bool                    # gesture changed on this update
    previous: Gesture                # gesture before this update (valid when changed)
    features: Optional[PoseFeatures] = None


class HandGestureTracker:
    def __init__(self, label: str, cfg: GestureConfig):
        self.label = label
        self.cfg = cfg
        self._gesture = Gesture.NONE
        self._entered = 0.0
        self._pinched = False
        self._pinch_on_frames = 0
        self._pinch_off_frames = 0
        self._cand: Gesture = Gesture.NONE
        self._cand_frames = 0
        self._last_seen = -1e9
        self._last_features: Optional[PoseFeatures] = None

    @property
    def gesture(self) -> Gesture:
        return self._gesture

    def reset(self) -> None:
        self._gesture, self._pinched = Gesture.NONE, False
        self._pinch_on_frames = self._pinch_off_frames = self._cand_frames = 0
        self._cand = Gesture.NONE
        self._last_features = None

    # ------------------------------------------------------------------
    def update(self, features: Optional[PoseFeatures], t: float) -> HandState:
        prev = self._gesture
        tracked = features is not None
        if features is None:
            if t - self._last_seen > self.cfg.tracking_loss_grace_s and self._gesture is not Gesture.NONE:
                self.reset()
                self._entered = t
            features_out = self._last_features
        else:
            self._last_seen = t
            self._last_features = features
            features_out = features
            self._step(features, t)
        return HandState(
            label=self.label, gesture=self._gesture, tracked=tracked,
            entered_at=self._entered, held_s=max(0.0, t - self._entered),
            changed=self._gesture is not prev, previous=prev, features=features_out,
        )

    # ------------------------------------------------------------------
    def _step(self, f: PoseFeatures, t: float) -> None:
        c = self.cfg
        # --- pinch with hysteresis + confirmation ------------------------
        if self._pinched:
            if f.pinch_ratio > c.pinch_off:
                self._pinch_off_frames += 1
                if self._pinch_off_frames >= c.release_confirm_frames:
                    self._pinched = False
                    self._pinch_off_frames = 0
            else:
                self._pinch_off_frames = 0
        else:
            can_start = f.pinch_ratio < c.pinch_on and not f.fist_like
            self._pinch_on_frames = self._pinch_on_frames + 1 if can_start else 0
            if self._pinch_on_frames >= c.pinch_confirm_frames:
                self._pinched = True
                self._pinch_on_frames = 0
        if self._pinched:
            self._set(Gesture.PINCH, t)
            self._cand_frames = 0
            return
        # --- static poses with debouncing --------------------------------
        target = _POSE_TO_GESTURE[f.pose]
        if target is self._gesture:
            self._cand_frames = 0
            return
        if target is self._cand:
            self._cand_frames += 1
        else:
            self._cand, self._cand_frames = target, 1
        need = 1 if self._gesture in (Gesture.NONE, Gesture.PINCH) else c.pose_confirm_frames
        if self._cand_frames >= need:
            self._set(target, t)
            self._cand_frames = 0

    def _set(self, g: Gesture, t: float) -> None:
        if g is not self._gesture:
            self._gesture = g
            self._entered = t
