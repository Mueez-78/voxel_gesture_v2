"""Central configuration for Voxel Gesture.

Every tunable number lives here so that behaviour can be changed (or
exposed in the UI) without hunting through the code base.  The dataclasses
are plain and mutable on purpose: the settings panel edits them live.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
# SHA-256 of the official float16 model that ships in assets/.
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True              # selfie view; also what MediaPipe's handedness expects
    open_timeout_s: float = 5.0      # give up opening a device after this long
    read_failures_before_reconnect: int = 30
    reconnect_attempts: int = 5
    reconnect_delay_s: float = 1.0


@dataclass
class TrackingConfig:
    num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    inference_max_side: int = 640    # frames are downscaled to this before inference
    smoothing: bool = True
    # One-Euro filter: lower min_cutoff = smoother/laggier, higher beta = less lag when moving fast.
    smoothing_min_cutoff: float = 1.5
    smoothing_beta: float = 0.08
    smoothing_d_cutoff: float = 1.0


@dataclass
class GestureConfig:
    # Pinch = thumb tip to index tip distance divided by hand size (palm length).
    pinch_on: float = 0.30           # below this a pinch starts
    pinch_off: float = 0.48          # above this a pinch ends (hysteresis gap)
    pinch_confirm_frames: int = 2    # frames the condition must hold before it fires
    pose_confirm_frames: int = 3     # same, for open palm / fist / two fingers
    release_confirm_frames: int = 2
    tracking_loss_grace_s: float = 0.25   # a hand missing longer than this ends its gesture
    tool_hold_s: float = 0.40        # two-finger pose must be held this long ...
    tool_cooldown_s: float = 1.00    # ... and cannot re-trigger for this long
    fist_hold_s: float = 0.25        # fist must be held before eraser engages
    # Finger is "extended" when tip is this much further from the wrist than its PIP joint.
    extension_ratio: float = 1.10
    # Rotation: degrees of yaw/pitch for moving the left pinch across the full frame.
    rotate_degrees_per_frame_width: float = 240.0
    # Cursor depth from apparent hand size (see core/geometry.py: depth_from_scale).
    depth_from_hand_size: bool = True
    depth_gain: float = 1.0          # 1.0 maps hand distance 1:1 to scene depth
    # "hold": depth is frozen while a stroke is being drawn (planar strokes, immune to the palm-size
    # change a pinch itself causes); "free": depth follows the hand during a stroke; "off": no depth.
    depth_mode: str = "hold"
    # Hand-size noise of a few percent is normal; it must not turn into z jitter.  The cursor depth
    # only moves once the hand distance changes by more than this fraction of the pivot depth.
    depth_deadband: float = 0.04
    depth_smoothing_hz: float = 8.0  # low-pass on the depth after the dead band
    # (hand, gesture) -> action.  Strings are validated against gestures.gesture_controller.Action.
    action_map: Dict[Tuple[str, str], str] = field(default_factory=lambda: {
        ("right", "point"): "move_cursor",
        ("right", "pinch"): "draw",
        ("right", "open_palm"): "stop",
        ("right", "fist"): "erase",
        ("right", "two_fingers"): "cycle_tool",
        ("left", "pinch"): "rotate",
        ("left", "open_palm"): "stop",
        ("left", "two_fingers"): "cycle_color",
        ("left", "point"): "none",
        ("left", "fist"): "none",
    })


@dataclass
class VoxelConfig:
    voxel_size: float = 0.35         # world units per cell at zoom 1
    voxel_size_min: float = 0.15
    voxel_size_max: float = 0.60
    grid_half_extent: int = 12       # grid spans [-12, 11] cells on every axis (24^3)
    max_voxels: int = 20000
    history_limit: int = 300         # undo steps kept
    max_cells_per_update: int = 64   # safety cap on cells filled by one cursor jump
    brush_size: int = 1              # edge length in cells of the cube a pen/eraser update affects
    brush_max: int = 5
    # "connected": fill every cell between two cursor samples (no gaps); "off": only the sampled cell
    interpolation: str = "connected"
    # A cursor jump longer than this (cells, in one update) is a tracking glitch, not a movement:
    # nothing is drawn across it and the pen restarts at the new position once it is stable.
    max_jump_cells: int = 10


@dataclass
class SceneConfig:
    pivot_depth: float = 14.0        # distance of the grid centre in front of the camera
    camera_hfov_deg: float = 52.0    # horizontal field of view (Ursina's camera.fov is horizontal)
    zoom_min: float = 0.4
    zoom_max: float = 3.0
    zoom_step: float = 1.1
    cursor_smoothing_hz: float = 14.0   # exponential smoothing rate of the cursor (0 = off); drawing uses it too
    show_guides: bool = True            # depth guides (drop line and wall/floor shadows) around the preview
    video_opacity: float = 0.85
    video_depth: float = 60.0        # background plane distance (beyond any voxel)
    mouse_orbit_deg_per_px: float = 0.35


@dataclass
class UIConfig:
    window_width: int = 1536
    window_height: int = 800
    fit_to_screen: bool = True      # shrink the default window so it fits small desktops
    title: str = "VOXEL GESTURE"
    show_properties: bool = True


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    voxel: VoxelConfig = field(default_factory=VoxelConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    model_path: Path = MODEL_PATH
