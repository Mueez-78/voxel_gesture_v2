"""Application wiring: threads -> gesture controller -> voxel engine -> renderer/UI.

Threading model
---------------
* capture thread  (core.camera_manager)   - reads the source, mirrors, publishes the newest frame
* tracking thread (vision.hand_tracker)   - runs MediaPipe on the newest frame, publishes the newest result
* main thread     (this module, Ursina)   - renders, runs gestures->actions, handles input

The threads exchange data only through :class:`LatestSlot` mailboxes, so the
render loop never waits for the camera or for inference.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np
from ursina import Entity, Ursina, application, camera, held_keys, mouse, window
from ursina import time as utime

from config import AppConfig
from core.camera_manager import CameraManager, CaptureStatus
from core.frame_source import FrameSource, create_source
from gestures.gesture_controller import Action, ControllerOutput, GestureController
from gestures.gesture_state import Gesture
from rendering.camera_controller import SceneController
from rendering.scene_manager import SceneManager
from ui import theme
from ui.hud import HUD
from ui.layout import compute_layout, fit_window_size
from ui.status_panel import PropertiesPanel
from ui.toolbar import Toolbar
from ui.widgets import hexc
from vision.hand_tracker import HandTracker, TrackerError, TrackingThread, ensure_model
from vision.landmark_processor import HandSmoother
from vision.overlay import draw_hands
from voxel.voxel_engine import Tool, VoxelEngine
from voxel.voxel_materials import PALETTE

PINCH_PRESETS = {"Low": (0.22, 0.38), "Normal": (0.30, 0.48), "High": (0.38, 0.58)}
OVERLAY_STEPS = (("100%", 1.0), ("85%", 0.85), ("50%", 0.5), ("Off", 0.0))
# Stabilisation = exponential smoothing rate of the cursor that drives drawing (lower = steadier, laggier)
STABILISE_PRESETS = {"Off": 0.0, "Low": 24.0, "Medium": 14.0, "High": 7.0}
DEPTH_MODES = (("hold", "Hold"), ("free", "Free"), ("off", "Off"))
TOOL_ORDER = [Tool.CURSOR, Tool.DRAW, Tool.ERASER, Tool.ROTATE]
TOOL_LABEL = {Tool.CURSOR: "Cursor", Tool.DRAW: "Draw", Tool.ERASER: "Eraser", Tool.ROTATE: "Rotate"}


def _shorten(text: str, n: int) -> str:
    """Clip ``text`` to ``n`` characters with an ellipsis (keeps the top-bar chips from overlapping)."""
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


class _Driver(Entity):
    """Ursina calls update()/input() on entities; forward both to the app."""

    def __init__(self, app: "VoxelGestureApp"):
        super().__init__()
        self._app = app

    def update(self):
        self._app.tick()

    def input(self, key):
        self._app.on_input(key)


class VoxelGestureApp:
    def __init__(self, cfg: Optional[AppConfig] = None, source: object = 0, *, loop_video: bool = False,
                 use_camera: bool = True, use_tracking: bool = True,
                 source_factory: Optional[Callable[[], FrameSource]] = None,
                 tracker_factory: Optional[Callable[[], object]] = None):
        self.cfg = cfg or AppConfig()
        self.source_spec, self.loop_video = source, loop_video
        self.use_camera, self.use_tracking = use_camera, use_tracking
        self._source_factory, self._tracker_factory = source_factory, tracker_factory
        self.camera_mgr: Optional[CameraManager] = None
        self.tracking: Optional[TrackingThread] = None
        self._started = False
        self._shut = False

    # ================================================================== build
    def build(self) -> Ursina:
        cfg = self.cfg
        self.ursina = Ursina(title=cfg.ui.title, size=(cfg.ui.window_width, cfg.ui.window_height),
                             borderless=False, development_mode=False, vsync=True)
        window.color = hexc(theme.BG)
        self._fit_window_to_screen()
        for attr in ("exit_button", "fps_counter", "cog_button", "entity_counter", "collider_counter"):
            w = getattr(window, attr, None)
            if w is not None:
                w.enabled = False
                w.visible = False
        window.title = cfg.ui.title

        self.engine = VoxelEngine(cfg.voxel.grid_half_extent, cfg.voxel.max_voxels, cfg.voxel.history_limit,
                                  cfg.voxel.max_cells_per_update, cfg.voxel.brush_size, cfg.voxel.interpolation,
                                  cfg.voxel.max_jump_cells)
        self.scene_ctl = SceneController(cfg.scene, cfg.voxel)
        self.scene = SceneManager(cfg, self.engine, self.scene_ctl)
        self.smoother = HandSmoother(cfg.tracking.smoothing, cfg.tracking.smoothing_min_cutoff,
                                     cfg.tracking.smoothing_beta, cfg.tracking.smoothing_d_cutoff)
        self.controller = GestureController(cfg.gesture, self.smoother)

        self.show_properties = cfg.ui.show_properties
        self.skeleton = True
        self.overlay_idx = 1
        self.scene.set_video_opacity(OVERLAY_STEPS[self.overlay_idx][1])
        self.layout = compute_layout(window.aspect_ratio, self.show_properties)
        self._aspect = window.aspect_ratio
        self.hud, self.toolbar, self.props = HUD(self), Toolbar(self), PropertiesPanel(self)

        # runtime state
        self._fseq = self._rseq = 0
        self._last_result = None
        self._last_result_t = time.monotonic()
        self._out = ControllerOutput()
        self._hand_cursor_world: Optional[np.ndarray] = None
        self._cursor_world: Optional[np.ndarray] = None
        self._cursor_visible_hand = False
        self._mouse_depth = 0.0
        self._stroke_mode: Optional[Tool] = None
        self._last_rot_uv = None
        self._clear_until = 0.0
        self._ui_dirty = True
        self._last_ui = 0.0
        self._fps = 0.0
        self.mesh_ms = 0.0
        self._prev_tool_for_fist: Optional[Tool] = None
        self._status_note = ""
        self._cam_fail_toasted = False
        self._startup_error = ""
        self._mouse_in_workspace = False
        self._mouse_primary = False
        self._was_primary = False
        self.draw_state = "Idle"
        self.gesture_updates = 0     # number of tracking results the gesture controller has processed

        self._build_ui()
        self._start_pipeline()
        self._driver = _Driver(self)
        return self.ursina

    def _fit_window_to_screen(self) -> None:
        """Shrink the default window (keeping its aspect) when the desktop is smaller than it."""
        mon = getattr(window, "main_monitor", None)
        if not self.cfg.ui.fit_to_screen or mon is None:
            return
        w, h = self.cfg.ui.window_width, self.cfg.ui.window_height
        size = fit_window_size(w, h, int(mon.width), int(mon.height))
        if size != (w, h):
            window.size = size

    def _build_ui(self) -> None:
        self.scene.set_layout(self.layout)
        self.hud.build(self.layout)
        self.toolbar.build(self.layout)
        self.props.build(self.layout)
        self.scene.sync_pose(force=True)

    def _start_pipeline(self) -> None:
        cfg = self.cfg
        if self.use_camera:
            if self._source_factory is None:
                spec = self.source_spec
                self._source_factory = lambda: create_source(
                    spec, width=cfg.camera.width, height=cfg.camera.height,
                    open_timeout_s=cfg.camera.open_timeout_s, loop=self.loop_video)
            try:
                self._source_factory()    # fail fast (and clearly) for unsupported specs such as URLs
            except Exception as e:
                self.camera_mgr = None
                self._startup_error = str(e)
            else:
                self._startup_error = ""
                self.camera_mgr = CameraManager(
                    self._source_factory, mirror=cfg.camera.mirror,
                    reconnect_attempts=cfg.camera.reconnect_attempts,
                    reconnect_delay_s=cfg.camera.reconnect_delay_s,
                    read_failures_before_reconnect=cfg.camera.read_failures_before_reconnect)
                self.camera_mgr.start()
        else:
            self._startup_error = "Camera disabled (--no-camera)"
        if self.camera_mgr is not None and self.use_tracking:
            factory = self._tracker_factory or (lambda: HandTracker(
                ensure_model(cfg.model_path), cfg.tracking, invert_handedness=not cfg.camera.mirror))
            self.tracking = TrackingThread(self.camera_mgr, factory)
            self.tracking.start()
        self._started = True

    def run(self) -> None:
        self.build()
        try:
            self.ursina.run()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Stop threads and release the camera. Safe to call more than once."""
        if self._shut:
            return
        self._shut = True
        for part in (self.tracking, self.camera_mgr):
            if part is not None:
                try:
                    part.stop()
                except Exception:
                    pass

    # ================================================================== per frame
    def tick(self) -> None:
        now = time.monotonic()
        dt = max(1e-4, float(utime.dt))
        self._fps = 1.0 / dt if self._fps == 0 else 0.95 * self._fps + 0.05 * (1.0 / dt)
        if abs(window.aspect_ratio - self._aspect) > 1e-3:
            self._relayout()

        # ---- video frame -> texture (reused) with optional skeleton overlay
        if self.camera_mgr is not None:
            frame, self._fseq = self.camera_mgr.slot.get_if_newer(self._fseq)
            if frame is not None:
                img = frame.image
                if self.skeleton and self._last_result is not None and self._last_result.hands:
                    img = img.copy()                       # never draw on the shared buffer
                    draw_hands(img, self._last_result.hands)
                self.scene.update_video(img)

        # ---- tracking result -> gestures
        out = None
        if self.tracking is not None:
            res, self._rseq = self.tracking.slot.get_if_newer(self._rseq)
            if res is not None:
                self._last_result, self._last_result_t = res, now
                out = self.controller.update(res, now, self.cfg.scene.pivot_depth, self._depth_range())
            elif now - self._last_result_t > self.cfg.gesture.tracking_loss_grace_s:
                if self.controller.trackers["left"].gesture is not Gesture.NONE or \
                        self.controller.trackers["right"].gesture is not Gesture.NONE:
                    out = self.controller.update(None, now, self.cfg.scene.pivot_depth, self._depth_range())   # stale -> loss
        if out is not None:
            self._on_gesture_output(out)

        self._handle_mouse(dt)
        self._update_cursor_and_edit(dt)

        # ---- render sync
        self.scene.sync_pose()
        t0 = time.perf_counter()
        if self.scene.sync_mesh():
            self.mesh_ms = (time.perf_counter() - t0) * 1000.0
            self._ui_dirty = True
        if self.engine.manager.limit_hit:
            self.engine.manager.limit_hit = False
            self.hud.toast(f"Voxel limit reached ({self.cfg.voxel.max_voxels:,})", "warn")
        if self._clear_until and now > self._clear_until:
            self._clear_until = 0.0
            self._ui_dirty = True
        if self._ui_dirty or now - self._last_ui > 0.1:
            self._refresh_ui()
            self._last_ui, self._ui_dirty = now, False

    def _depth_range(self) -> float:
        """Largest cursor depth offset (world units): the grid's own half depth, so the pen cannot leave the volume."""
        return self.cfg.voxel.grid_half_extent * self.scene_ctl.transform.scale

    # ------------------------------------------------------------------ gestures
    def _on_gesture_output(self, out: ControllerOutput) -> None:
        self._out = out
        self.gesture_updates += 1
        eng = self.engine
        if out.cursor_uv is not None:
            depth = self.cfg.scene.pivot_depth + out.depth_offset
            self._hand_cursor_world = self.scene.cursor_world_from_image(out.cursor_uv[0], out.cursor_uv[1], depth)
        else:
            self._hand_cursor_world = None
        if out.rotating:
            self.scene_ctl.orbit(*out.rotate_delta)
        for ev in out.events:
            if ev is Action.CYCLE_TOOL:
                self.set_tool(TOOL_ORDER[(TOOL_ORDER.index(eng.tool) + 1) % len(TOOL_ORDER)], toast=True)
            elif ev is Action.CYCLE_COLOR:
                eng.cycle_color()
                self.hud.toast(f"Color: {PALETTE[eng.color_index][0]}")
                self._ui_dirty = True
        # right pinch with the Rotate tool orbits the scene (like a mouse drag)
        if eng.tool is Tool.ROTATE and out.drawing and out.cursor_uv is not None:
            if self._last_rot_uv is not None:
                k = self.cfg.gesture.rotate_degrees_per_frame_width
                self.scene_ctl.orbit(-(out.cursor_uv[0] - self._last_rot_uv[0]) * k,
                                     -(out.cursor_uv[1] - self._last_rot_uv[1]) * k)
            self._last_rot_uv = out.cursor_uv
        else:
            self._last_rot_uv = None

    # --------------------------------------------------------------------- mouse
    def _handle_mouse(self, dt: float) -> None:
        self._mouse_in_workspace = False
        self._mouse_primary = False
        if not mouse.enabled and not hasattr(mouse, "x"):
            return
        mx, my = float(mouse.x or 0.0), float(mouse.y or 0.0)
        inside = not self.layout.contains_ui(mx, my) and mouse.position is not None
        self._mouse_in_workspace = bool(inside)
        if not inside:
            return
        vx, vy = float(mouse.velocity[0]), float(mouse.velocity[1])
        px = self.cfg.scene.mouse_orbit_deg_per_px * window.size[1]
        if mouse.right:
            self.scene_ctl.orbit(-vx * px, vy * px)
        elif mouse.middle:
            s = self.scene_ctl.transform.pivot_depth * 2 * np.tan(np.radians(self.cfg.scene.camera_hfov_deg / 2)) / self.layout.aspect
            self.scene_ctl.pan_by(vx * s, vy * s)
        elif mouse.left:
            if self.engine.tool is Tool.ROTATE:
                self.scene_ctl.orbit(-vx * px, vy * px)
            else:
                self._mouse_primary = True
        if held_keys["w"]:
            self._mouse_depth = min(6.0, self._mouse_depth + 6.0 * dt)
        if held_keys["s"]:
            self._mouse_depth = max(-6.0, self._mouse_depth - 6.0 * dt)

    # ---------------------------------------------------------- cursor + editing
    def _update_cursor_and_edit(self, dt: float) -> None:
        target = None
        hand_active = self._hand_cursor_world is not None
        out = self._out
        hand_valid = hand_active and out.draw_hand_valid
        if hand_active:
            target = self._hand_cursor_world
        elif self._mouse_in_workspace:
            wu = mouse.x / self.layout.aspect + 0.5
            wv = 0.5 - mouse.y
            target = self.scene.window_uv_to_world(wu, wv, self.cfg.scene.pivot_depth + self._mouse_depth)
        hz = self.cfg.scene.cursor_smoothing_hz
        if target is None:
            self._cursor_world = None
        elif self._cursor_world is None or hz <= 0:
            self._cursor_world = target.copy()
        else:
            a = 1.0 - np.exp(-hz * dt)   # frame-rate independent smoothing
            self._cursor_world = self._cursor_world + a * (target - self._cursor_world)

        eng = self.engine
        # A cursor that is only bridging a tracking dropout must never draw: hold the pen until the hand is back.
        hand_primary = hand_active and (out.drawing or out.erasing)
        primary = hand_primary or (not hand_active and self._mouse_primary)
        drawable = primary and (hand_valid or not hand_active)
        if hand_active and out.reacquired:
            eng.break_path()                     # no line from where the hand vanished to where it reappeared
            if self._cursor_world is not None and target is not None:
                self._cursor_world = target.copy()   # and no visible cursor glide across the gap either
        if primary and not self._was_primary and target is not None:
            self._cursor_world = target.copy()    # first voxel lands exactly where the pinch happened
        self._was_primary = primary
        mode: Optional[Tool] = None
        if primary:
            if out.erasing and hand_active:
                mode = Tool.ERASER
            elif eng.tool in (Tool.DRAW, Tool.ERASER, Tool.CURSOR):
                mode = eng.tool
        show_mode = "erase" if (mode is Tool.ERASER or eng.tool is Tool.ERASER) else (
            "cursor" if eng.tool is Tool.CURSOR else "draw")
        self.draw_state = self._compute_draw_state(primary, hand_active, hand_valid, mode)

        if self._cursor_world is None:
            self.scene.show_cursor(None, show_mode, False)
            self.scene.show_preview(None, show_mode)
            self._end_stroke()
            return
        local = self.scene_ctl.transform.world_to_local(self._cursor_world)
        cell = eng.grid.snap(local)
        self.scene.show_cursor(self._cursor_world, show_mode, primary and drawable, valid=(hand_valid or not hand_active))
        self.scene.show_preview(cell if eng.tool is not Tool.ROTATE else None, show_mode, eng.brush_size)

        if mode is None:
            self._end_stroke()
            return
        if self._stroke_mode is not mode:
            self._end_stroke()
            eng.begin_stroke()
            self._stroke_mode = mode
        if drawable and eng.stroke_to(local, mode):
            self._ui_dirty = True

    def _compute_draw_state(self, primary: bool, hand_active: bool, hand_valid: bool, mode) -> str:
        if self._out.rotating:
            return "Rotating"
        if primary and hand_active and not hand_valid:
            return "Hand lost"
        if primary and mode is Tool.ERASER:
            return "Erasing"
        if primary and mode is Tool.CURSOR:
            return "Painting"
        if primary and mode is Tool.DRAW:
            return "Drawing"
        if hand_active or self._mouse_in_workspace_safe():
            return "Ready"
        return "Idle"

    def _end_stroke(self) -> None:
        if self._stroke_mode is not None or self.engine.stroke_active:
            self.engine.end_stroke()
            self._stroke_mode = None
            self._ui_dirty = True

    # ----------------------------------------------------------------- keyboard
    def on_input(self, key: str) -> None:
        ctrl = held_keys["control"] or held_keys["left control"] or held_keys["right control"]
        shift = held_keys["shift"] or held_keys["left shift"] or held_keys["right shift"]
        if key == "escape":
            application.quit()
        elif key == "scroll up" and self._mouse_in_workspace:
            self.zoom(1)
        elif key == "scroll down" and self._mouse_in_workspace:
            self.zoom(-1)
        elif ctrl and key == "z":
            self.redo() if shift else self.undo()
        elif ctrl and key == "y":
            self.redo()
        elif key in "123456789" and len(key) == 1:
            self.set_color(int(key) - 1)
        elif not ctrl:
            handlers = {"v": lambda: self.set_tool(Tool.CURSOR, True), "b": lambda: self.set_tool(Tool.DRAW, True),
                        "e": lambda: self.set_tool(Tool.ERASER, True), "r": lambda: self.set_tool(Tool.ROTATE, True),
                        "g": self.toggle_grid, "p": self.toggle_properties, "h": self.toggle_skeleton,
                        "f": self.cycle_overlay, "c": self.recenter_depth, "x": self.clear_scene,
                        "home": self.reset_view, "0": self.reset_view, "[": lambda: self.change_brush(-1),
                        "]": lambda: self.change_brush(1), "u": self.toggle_guides}
            fn = handlers.get(key)
            if fn:
                fn()

    # ======================================================== UI-facing actions
    def set_tool(self, tool: Tool, toast: bool = False) -> None:
        self._end_stroke()
        self.engine.tool = tool
        if toast:
            self.hud.toast(f"Tool: {TOOL_LABEL[tool]}")
        self._ui_dirty = True

    def set_color(self, index: int) -> None:
        self.engine.set_color(index)
        self._ui_dirty = True

    def toggle_grid(self) -> None:
        self.scene.set_grid_visible(not self.engine.grid_visible)
        self._ui_dirty = True

    def undo(self) -> None:
        self._end_stroke()
        if not self.engine.undo():
            self.hud.toast("Nothing to undo")
        self._ui_dirty = True

    def redo(self) -> None:
        if not self.engine.redo():
            self.hud.toast("Nothing to redo")
        self._ui_dirty = True

    def clear_scene(self) -> None:
        now = time.monotonic()
        if self.engine.count == 0:
            self.hud.toast("Scene is already empty")
        elif now < self._clear_until:
            n = self.engine.clear()
            self._clear_until = 0.0
            self.hud.toast(f"Cleared {n:,} voxels (Ctrl+Z restores)")
        else:
            self._clear_until = now + 3.0
            self.hud.toast("Press Clear again to confirm", "warn", 3.0)
        self._ui_dirty = True

    def change_voxel_size(self, direction: int) -> None:
        self.scene_ctl.set_voxel_size(self.scene_ctl.transform.voxel_size + 0.05 * direction)
        self._ui_dirty = True

    def zoom(self, direction: int) -> None:
        step = self.cfg.scene.zoom_step
        self.scene_ctl.zoom_by(step if direction > 0 else 1.0 / step)
        self._ui_dirty = True

    def reset_view(self) -> None:
        self.scene_ctl.reset()
        self._ui_dirty = True

    def cycle_overlay(self) -> None:
        self.overlay_idx = (self.overlay_idx + 1) % len(OVERLAY_STEPS)
        a = OVERLAY_STEPS[self.overlay_idx][1]
        self.scene.set_video_opacity(a)
        self.scene.set_video_visible(a > 0)
        self._ui_dirty = True

    def toggle_skeleton(self) -> None:
        self.skeleton = not self.skeleton
        self._ui_dirty = True

    def toggle_smoothing(self) -> None:
        self.cfg.tracking.smoothing = not self.cfg.tracking.smoothing
        self.smoother.configure(self.cfg.tracking.smoothing)
        self._ui_dirty = True

    def cycle_sensitivity(self) -> None:
        names = list(PINCH_PRESETS)
        cur = self._sensitivity_name()
        nxt = names[(names.index(cur) + 1) % len(names)] if cur in names else "Normal"
        self.cfg.gesture.pinch_on, self.cfg.gesture.pinch_off = PINCH_PRESETS[nxt]
        self.hud.toast(f"Pinch sensitivity: {nxt}")
        self._ui_dirty = True

    def _sensitivity_name(self) -> str:
        g = self.cfg.gesture
        for n, (on, off) in PINCH_PRESETS.items():
            if abs(g.pinch_on - on) < 1e-6 and abs(g.pinch_off - off) < 1e-6:
                return n
        return "Custom"

    def cycle_depth_mode(self) -> None:
        """Hold (depth frozen while a stroke is drawn) -> Free (follows the hand) -> Off (hand size ignored)."""
        g = self.cfg.gesture
        cur = g.depth_mode if g.depth_from_hand_size else "off"
        keys = [k for k, _ in DEPTH_MODES]
        nxt = keys[(keys.index(cur) + 1) % len(keys)] if cur in keys else "hold"
        g.depth_mode = nxt
        g.depth_from_hand_size = nxt != "off"
        self.controller.recenter_depth()
        self._ui_dirty = True

    toggle_depth = cycle_depth_mode      # the old name still works

    def _depth_mode_name(self) -> str:
        g = self.cfg.gesture
        key = g.depth_mode if g.depth_from_hand_size else "off"
        return dict(DEPTH_MODES).get(key, "Hold")

    def change_brush(self, direction: int) -> None:
        self._end_stroke()
        n = self.engine.set_brush(self.engine.brush_size + direction, self.cfg.voxel.brush_max)
        self.hud.toast(f"Brush size: {n}")
        self._ui_dirty = True

    def cycle_stabilise(self) -> None:
        names = list(STABILISE_PRESETS)
        cur = self._stabilise_name()
        nxt = names[(names.index(cur) + 1) % len(names)] if cur in names else "Medium"
        self.cfg.scene.cursor_smoothing_hz = STABILISE_PRESETS[nxt]
        self.hud.toast(f"Stabilisation: {nxt}")
        self._ui_dirty = True

    def _stabilise_name(self) -> str:
        hz = self.cfg.scene.cursor_smoothing_hz
        for n, v in STABILISE_PRESETS.items():
            if abs(hz - v) < 1e-6:
                return n
        return "Custom"

    def toggle_interpolation(self) -> None:
        e = self.engine
        e.interpolation = "off" if e.interpolation == "connected" else "connected"
        self.cfg.voxel.interpolation = e.interpolation
        e.break_path()
        self._ui_dirty = True

    def toggle_guides(self) -> None:
        self.scene.show_guides_enabled = not self.scene.show_guides_enabled
        self.cfg.scene.show_guides = self.scene.show_guides_enabled
        self.scene._guide_key = None
        if not self.scene.show_guides_enabled:
            self.scene.guides.visible = False
        self._ui_dirty = True

    def recenter_depth(self) -> None:
        self.controller.recenter_depth()
        self._mouse_depth = 0.0
        self.hud.toast("Depth origin set to the current hand distance")

    def swap_hands(self) -> None:
        c, g = self.controller, self.cfg.gesture
        flip = lambda h: "left" if h == "right" else "right"
        g.action_map = {(flip(h), gest): a for (h, gest), a in g.action_map.items()}
        c.reset()
        self._end_stroke()
        self._ui_dirty = True
        self.hud.toast(f"{self._draw_hand_name()} hand draws, the other rotates")

    def _draw_hand_name(self) -> str:
        return "Right" if self.cfg.gesture.action_map.get(("right", "pinch")) == "draw" else "Left"

    def toggle_properties(self) -> None:
        self.show_properties = not self.show_properties
        self._relayout()

    def _relayout(self) -> None:
        self._aspect = window.aspect_ratio
        self.layout = compute_layout(self._aspect, self.show_properties)
        self._build_ui()
        self._ui_dirty = True

    # =============================================================== UI snapshot
    def snapshot(self) -> dict:
        eng, g = self.engine, self.cfg.gesture
        cam = self.camera_mgr
        level, text = "idle", "Camera off"
        notice_t, notice_b = "", ""
        if cam is None:
            level, text = "error", "No camera"
            notice_t = "Camera unavailable"
            notice_b = f"{self._startup_error}\nMouse mode: left-drag draws, right-drag orbits, wheel zooms, W/S depth"
        else:
            st = cam.status
            if st is CaptureStatus.RUNNING:
                w, h = cam.frame_size
                level, text = "ok", f"{_shorten(cam.description, 20)}  {w}x{h}  {cam.fps:.0f} fps"
            elif st in (CaptureStatus.CONNECTING, CaptureStatus.IDLE):
                level, text = "warn", "Camera connecting"
            elif st is CaptureStatus.RECONNECTING:
                level, text = "warn", "Camera reconnecting"
                notice_t, notice_b = "Camera disconnected", f"{cam.error}\nTrying to reconnect"
            elif st is CaptureStatus.ENDED:
                level, text = "warn", "Video ended"
                notice_t, notice_b = "Video ended", "Drawing and the mouse still work"
            elif st is CaptureStatus.FAILED:
                level, text = "error", "Camera unavailable"
                notice_t = "Camera unavailable"
                notice_b = f"{cam.error}\nMouse mode: left-drag draws, right-drag orbits, wheel zooms, W/S depth"
            else:
                level, text = "idle", "Camera stopped"
        if self.tracking is not None and self.tracking.failed:
            notice_t = notice_t or "Hand tracking unavailable"
            notice_b = (notice_b + "\n" if notice_b else "") + self.tracking.error
        hands = self._out.hands_visible if self.tracking is not None else 0
        states = self._out.states
        parts, active = [], "-"
        for label in ("right", "left"):
            st = states.get(label)
            if st is not None and st.gesture is not Gesture.NONE:
                parts.append(f"{label[0].upper()}: {st.gesture.value.replace('_', ' ')}")
        if self._out.rotating:
            active = "Left" if self._draw_hand_name() == "Right" else "Right"
        elif self._hand_cursor_world is not None:
            active = self._draw_hand_name()
        elif self._mouse_in_workspace_safe():
            active = "Mouse"
        tool_label = TOOL_LABEL[eng.tool] + ("  (fist: erase)" if self._out.erasing else "")
        tr = self.tracking
        perf = f"Capture {cam.fps:.0f}/s" if cam else "Capture -"
        if tr is not None and tr.fps:
            perf += f"   Tracking {tr.fps:.0f}/s {tr.inference_ms:.0f} ms"
        perf += f"   Mesh {self.mesh_ms:.1f} ms"
        return {
            "tool": eng.tool, "tool_label": tool_label, "color_index": eng.color_index,
            "voxel_count": eng.count, "max_voxels": self.cfg.voxel.max_voxels,
            "can_undo": eng.manager.can_undo, "can_redo": eng.manager.can_redo,
            "undo_steps": len(eng.manager._undo), "redo_steps": len(eng.manager._redo),
            "grid_visible": eng.grid_visible, "grid_cells": eng.grid.size,
            "voxel_size": self.scene_ctl.transform.voxel_size, "zoom": self.scene_ctl.transform.zoom,
            "overlay_text": OVERLAY_STEPS[self.overlay_idx][0], "skeleton": self.skeleton,
            "smoothing": self.cfg.tracking.smoothing, "sensitivity": self._sensitivity_name(),
            "depth_on": g.depth_from_hand_size, "depth_text": self._depth_mode_name(),
            "brush": eng.brush_size, "stabilise": self._stabilise_name(),
            "interpolation": "Connected" if eng.interpolation == "connected" else "Off",
            "guides": self.scene.show_guides_enabled, "draw_state": self.draw_state,
            "draw_hand_text": self._draw_hand_name(),
            "clear_pending": bool(self._clear_until),
            "camera_level": level, "camera_text": text, "hands": hands,
            "hands_text": f"{hands} hand{'s' if hands != 1 else ''}" if hands else "No hands",
            "ui_fps": self._fps, "active_hand": active,
            "gesture_label": "  ".join(parts) if parts else "None", "perf_text": perf,
            "notice_title": notice_t, "notice_body": notice_b,
        }

    def _mouse_in_workspace_safe(self) -> bool:
        return bool(getattr(self, "_mouse_in_workspace", False))

    def _refresh_ui(self) -> None:
        s = self.snapshot()
        self.hud.refresh(s)
        self.toolbar.refresh(s)
        self.props.refresh(s)
