"""Maps stable hand gestures to application actions (configurable)."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import GestureConfig
from core.geometry import DepthFilter, depth_from_scale
from core.types import TrackingResult
from gestures.gesture_state import Gesture, HandGestureTracker, HandState
from vision import gesture_recognizer as recog
from vision.landmark_processor import HandSmoother, to_image_units


class Action(enum.Enum):
    NONE = "none"
    MOVE_CURSOR = "move_cursor"
    DRAW = "draw"            # primary action of the current tool (place / erase / recolour)
    ERASE = "erase"          # force-erase regardless of tool (fist)
    ROTATE = "rotate"
    STOP = "stop"
    CYCLE_TOOL = "cycle_tool"
    CYCLE_COLOR = "cycle_color"


def parse_action(name: str) -> Action:
    try:
        return Action(name)
    except ValueError:
        raise ValueError(f"unknown action {name!r}; valid: {[a.value for a in Action]}") from None


@dataclass
class ControllerOutput:
    cursor_uv: Optional[Tuple[float, float]] = None   # image coords (0..1, y down) of the cursor
    depth_offset: float = 0.0                          # world units from the pivot plane
    drawing: bool = False                              # primary action held (right hand)
    erasing: bool = False                              # eraser forced (fist)
    stop: bool = False                                 # hand says "stop drawing"
    rotate_delta: Tuple[float, float] = (0.0, 0.0)     # (d_yaw, d_pitch) degrees this update
    rotating: bool = False
    events: List[Action] = field(default_factory=list) # one-shot actions fired this update
    states: Dict[str, HandState] = field(default_factory=dict)
    hands_visible: int = 0
    hand_size: float = 0.0
    # False while the drawing hand is not actually being tracked (cursor_uv then only *bridges* a dropout,
    # so nothing may be drawn from it).  ``reacquired`` is True on the first valid update after a dropout:
    # the pen must restart there instead of drawing a line from where the hand disappeared.
    draw_hand_valid: bool = False
    reacquired: bool = False
    depth_held: bool = False          # depth is frozen for the stroke in progress


class GestureController:
    def __init__(self, cfg: GestureConfig, smoother: Optional[HandSmoother] = None,
                 draw_hand: str = "right", rotate_hand: str = "left"):
        self.cfg = cfg
        self.smoother = smoother or HandSmoother(enabled=False)
        self.trackers = {"left": HandGestureTracker("left", cfg), "right": HandGestureTracker("right", cfg)}
        self._ref_scale: Optional[float] = None
        self._rotate_prev: Optional[Tuple[float, float]] = None
        self._last_trigger = {"left": -1e9, "right": -1e9}
        self._fired_this_hold = {"left": False, "right": False}
        self._cursor_uv: Optional[Tuple[float, float]] = None
        self.draw_hand, self.rotate_hand = draw_hand, rotate_hand
        self._depth = DepthFilter(cfg.depth_deadband, cfg.depth_smoothing_hz)
        self._held_depth: Optional[float] = None
        self._draw_missing = False

    # -- public helpers -------------------------------------------------------
    def reset(self) -> None:
        """Forget all per-hand state (gesture machines, smoothing filters, anchors, depth origin)."""
        for label, t in self.trackers.items():
            t.reset()
            self.smoother.forget(label)
        self._ref_scale = None
        self._rotate_prev = None
        self._cursor_uv = None
        self._fired_this_hold = {"left": False, "right": False}
        self._depth.reset()
        self._held_depth = None
        self._draw_missing = False

    def recenter_depth(self) -> None:
        """Use the right hand's *next* apparent size as the depth reference."""
        self._ref_scale = None
        self._depth.reset()
        self._held_depth = None

    def action_for(self, hand: str, gesture: Gesture) -> Action:
        g = Gesture.POINT if gesture is Gesture.UNKNOWN else gesture
        if g is Gesture.NONE:
            return Action.NONE
        return parse_action(self.cfg.action_map.get((hand, g.value), "none"))

    # -- main update ------------------------------------------------------------
    def update(self, result: Optional[TrackingResult], now: float, pivot_depth: float = 14.0,
               half_range: float = 6.0) -> ControllerOutput:
        out = ControllerOutput()
        by_label: Dict[str, Tuple[np.ndarray, float]] = {}
        aspect = result.aspect if result else 1.0
        if result:
            for h in result.hands:  # arbitration: highest score wins if a label appears twice
                if h.label not in by_label or h.score > by_label[h.label][1]:
                    by_label[h.label] = (h.landmarks, h.score)
        # ``result is None`` means "no new data": time still advances so the tracking-loss
        # grace period and hold timers keep running.
        for label, tracker in self.trackers.items():
            feats = None
            lm_img = None
            if label in by_label:
                lm = self.smoother.smooth(label, by_label[label][0], now)
                lm_img = to_image_units(lm, aspect)
                feats = recog.analyse(lm_img, self.cfg.extension_ratio)
            state = tracker.update(feats, now)
            if state.gesture is Gesture.NONE and state.changed:
                self.smoother.forget(label)
            out.states[label] = state
            if feats is not None:
                out.hands_visible += 1
            if label == self.draw_hand:
                out.draw_hand_valid = feats is not None
                out.reacquired = feats is not None and self._draw_missing
                self._draw_missing = feats is None
            self._apply(label, state, feats, lm_img, aspect, out, now, pivot_depth, half_range)
        if out.cursor_uv is None and out.states[self.draw_hand].gesture is not Gesture.NONE:
            out.cursor_uv = self._cursor_uv   # bridging a short dropout: hold the last position
        return out

    # -- per hand ----------------------------------------------------------------
    def _apply(self, label, state: HandState, feats, lm_img, aspect, out: ControllerOutput,
               now, pivot_depth, half_range) -> None:
        action = self.action_for(label, state.gesture)
        # leaving the rotate gesture / losing the hand drops the rotation anchor
        if label == self.rotate_hand and action is not Action.ROTATE:
            self._rotate_prev = None
        if state.changed:
            self._fired_this_hold[label] = False
        # While a release is being confirmed (fingers already opened past ``pinch_off`` but the
        # debounce has not fired yet) the cursor point slides from the pinch point back to the
        # fingertip.  Freeze it, otherwise fast releases leave a stray voxel next to the stroke.
        releasing = (state.gesture is Gesture.PINCH and feats is not None
                     and feats.pinch_ratio > self.cfg.pinch_off)

        if label == self.draw_hand:
            if feats is not None and not releasing and action in (Action.MOVE_CURSOR, Action.DRAW, Action.ERASE, Action.NONE):
                x, y = recog.cursor_point(lm_img, feats, self.cfg.pinch_on)
                self._cursor_uv = (x / aspect, y)
                out.cursor_uv = self._cursor_uv
                out.hand_size = feats.palm_size
                mode = self.cfg.depth_mode
                if self.cfg.depth_from_hand_size and mode != "off":
                    if self._ref_scale is None:
                        self._ref_scale = feats.palm_size
                    raw = depth_from_scale(feats.palm_size, self._ref_scale, pivot_depth, self.cfg.depth_gain, half_range)
                    self._depth.deadband = self.cfg.depth_deadband * pivot_depth * self.cfg.depth_gain
                    self._depth.smoothing_hz = self.cfg.depth_smoothing_hz
                    depth = self._depth.update(raw, now)
                    if mode == "hold" and action in (Action.DRAW, Action.ERASE):
                        if self._held_depth is None:
                            self._held_depth = depth          # depth at the moment the stroke began
                        depth = self._held_depth
                        out.depth_held = True
                    else:
                        self._held_depth = None
                    out.depth_offset = depth
            if action not in (Action.DRAW, Action.ERASE):
                self._held_depth = None
            if action is Action.DRAW:   # held through short dropouts (grace period)
                out.drawing = True
            elif action is Action.ERASE and state.held_s >= self.cfg.fist_hold_s:
                out.erasing = True
            elif action is Action.STOP:
                out.stop = True

        if action is Action.ROTATE and feats is not None and not releasing:
            x, y = recog.cursor_point(lm_img, feats, self.cfg.pinch_on)
            uv = (x / aspect, y)
            if self._rotate_prev is not None:
                du, dv = uv[0] - self._rotate_prev[0], uv[1] - self._rotate_prev[1]
                k = self.cfg.rotate_degrees_per_frame_width
                # dragging right brings the near side right (yaw -), dragging down brings it down (pitch -)
                out.rotate_delta = (-du * k, -dv * k)
            self._rotate_prev = uv
            out.rotating = True

        if action in (Action.CYCLE_TOOL, Action.CYCLE_COLOR):
            if (state.tracked and state.held_s >= self.cfg.tool_hold_s
                    and not self._fired_this_hold[label]
                    and now - self._last_trigger[label] >= self.cfg.tool_cooldown_s):
                out.events.append(action)
                self._fired_this_hold[label] = True
                self._last_trigger[label] = now
