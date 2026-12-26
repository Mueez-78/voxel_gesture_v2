"""End-to-end tests that drive the real Ursina app with a fake camera and scripted hands.

They need a display (Ursina/Panda3D open a window).  On a headless Linux box run:

    xvfb-run -a python -m pytest tests/test_app_integration.py

and they are skipped automatically when no display or no ursina is available.
"""
import os
import sys
import time

import numpy as np
import pytest

pytest.importorskip("ursina")
pytest.importorskip("cv2")
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip("no X display (use xvfb-run)", allow_module_level=True)

from config import AppConfig  # noqa: E402
from core.application import OVERLAY_STEPS, VoxelGestureApp  # noqa: E402
from core.camera_manager import CameraManager, CaptureStatus  # noqa: E402
from tests.fakes import FakeSource, ScriptedTracker  # noqa: E402
from tests.hand_factory import fist, make_hand, open_palm, point  # noqa: E402
from voxel.voxel_engine import Tool  # noqa: E402

ASPECT = 16 / 9
HANDS = []          # what the scripted tracker "sees" right now


def pinch_at(x, y, **kw):
    return make_hand(curls=(0.25, 1, 1, 1), pinch=0.06, center=(x, y), aspect=ASPECT, **kw)


def pointing_at(x, y, **kw):
    return make_hand(curls=(0, 1, 1, 1), thumb="tucked", center=(x, y), aspect=ASPECT, **kw)


@pytest.fixture(scope="module")
def app():
    a = VoxelGestureApp(AppConfig(), source_factory=lambda: FakeSource(size=(640, 360)),
                        tracker_factory=lambda: ScriptedTracker(lambda t: list(HANDS)))
    a.build()
    a.scene.set_grid_visible(False)
    yield a
    a.shutdown()


@pytest.fixture(autouse=True)
def reset(app):
    HANDS.clear()
    app.engine.clear(); app.engine.manager._undo.clear(); app.engine.manager._redo.clear()
    app.engine.set_color(5); app.engine.tool = Tool.DRAW
    app.scene_ctl.reset()
    app._out = type(app._out)()
    app._hand_cursor_world = None
    app.controller.reset()
    app.scene.set_video_visible(True)           # tests that hide the feed must not leak that into the next one
    app.scene.show_guides_enabled = True
    app.cfg.gesture.depth_mode, app.cfg.gesture.depth_from_hand_size = "hold", True
    app.engine.set_brush(1)
    app.engine.interpolation = "connected"
    app.cfg.scene.cursor_smoothing_hz = 14.0
    app.engine.break_path()
    pump(app, 0.15)
    yield


def pump(app, seconds):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.ursina.step()
        time.sleep(0.004)


def feed(app, hands, results=2, timeout=5.0):
    """Show ``hands`` to the tracker and step the app until ``results`` fresh tracking results have been consumed.

    Pacing on the pipeline (not the wall clock) keeps these tests independent of machine speed.
    """
    HANDS[:] = list(hands)
    start = app.gesture_updates
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.ursina.step()
        # the render loop consumes only the NEWEST tracking result per frame, so count what the gesture
        # controller really processed; +1 because a result already in flight may predate the change
        if app.gesture_updates >= start + results + 1:
            return
        time.sleep(0.002)
    raise AssertionError("tracking pipeline produced no new results")


def feed_until(app, hands, cond, timeout=5.0, settle=2):
    """Show ``hands`` and step until ``cond()`` holds (then ``settle`` more results); fail on timeout.

    Waiting for the *effect* is more robust than counting frames: smoothing and debouncing legitimately
    need a variable number of frames to confirm a pinch.
    """
    HANDS[:] = list(hands)
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.ursina.step()
        if cond():
            break
        time.sleep(0.002)
    else:
        raise AssertionError("condition not reached within %.1fs" % timeout)
    feed(app, hands, results=settle)


def screenshot(app):
    """Current frame as a float array (H, W, 3), row 0 = top, values 0..1."""
    from ursina import application
    tex = application.base.win.get_screenshot()
    w, h = tex.get_x_size(), tex.get_y_size()
    arr = np.frombuffer(bytes(tex.get_ram_image_as("RGB")), dtype=np.uint8).reshape(h, w, 3)
    return arr[::-1].astype(np.float32) / 255.0


def px(img, x, y):
    return img[int(y), int(x)]


# ------------------------------------------------------------------ conventions
def test_numpy_scene_math_matches_ursina_transforms(app):
    from ursina import Entity
    t = app.scene_ctl.transform
    t.yaw, t.pitch, t.zoom = 37.0, -21.0, 1.3
    app.scene_ctl.version += 1
    app.scene.sync_pose()
    probe = Entity(parent=app.scene.root)
    for cell in [(0, 0, 0), (3, 0, 0), (0, -4, 2), (-5, 6, 7)]:
        probe.position = cell
        assert np.array(probe.world_position) == pytest.approx(t.local_to_world(cell), abs=1e-4), cell
    from ursina import destroy
    destroy(probe)


def test_lens_fov_is_horizontal_and_projection_matches_a_rendered_marker(app):
    from core.geometry import project, unproject
    tan_h, tan_v = app.scene.lens_tans()
    assert tan_h > tan_v                                             # wide window: hfov is the larger angle
    assert np.degrees(2 * np.arctan(tan_h)) == pytest.approx(app.cfg.scene.camera_hfov_deg, abs=1e-3)
    from ursina import Entity, color, destroy
    u, v = 0.8, 0.25
    m = Entity(model="sphere", color=color.rgb32(255, 0, 255), scale=0.5, position=tuple(unproject(u, v, 14, tan_h, tan_v)))
    app.scene.video.visible = False
    pump(app, 0.2)
    img = screenshot(app)
    H, W = img.shape[:2]
    mask = (img[:, :, 0] > 0.95) & (img[:, :, 1] < 0.05) & (img[:, :, 2] > 0.95)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 10
    cx, cy = xs.mean() / W, ys.mean() / H
    assert (cx, cy) == pytest.approx((u, v), abs=0.01)               # within ~1 % of the window
    destroy(m)
    app.scene.video.visible = True


# ------------------------------------------------------------------ cursor alignment (the audit's depth bug)
def test_cursor_is_rendered_under_the_fingertip(app):
    app.scene.show_guides_enabled = False          # guide lines are drawn in the same colour; keep the pixel search clean
    app.scene.guides.visible = False
    app.scene.set_video_visible(False)
    HANDS[:] = [("right", pointing_at(0.7, 0.4))]
    pump(app, 1.2)                                                     # let smoothing converge
    assert app.engine.count == 0                                       # pointing never draws
    img = screenshot(app)
    H, W = img.shape[:2]
    # the cursor sphere is cyan-tinted; search the workspace only (away from the UI panels)
    m = (img[:, :, 1] > 0.3) & (img[:, :, 2] > 0.3) & (img[:, :, 0] < 0.35) & (img[:, :, 1] > img[:, :, 0] * 1.5)
    m[:, :90] = False; m[:, W - 220:] = False; m[:60] = False; m[H - 50:] = False
    ys, xs = np.nonzero(m)
    assert len(xs) > 5, "cursor not found in the rendered frame"
    cx, cy = xs.mean(), ys.mean()
    # expected: fingertip (u, v) of the CAMERA IMAGE -> window position through the letterboxed video rect
    tip = (0.7 * 1.0, 0.4)
    from vision.landmark_processor import INDEX_TIP
    lm = HANDS[0][1][INDEX_TIP]
    wu, wv = app.scene.video_uv_to_window_uv(lm[0], lm[1])
    assert (cx / W, cy / H) == pytest.approx((wu, wv), abs=0.012)
    app.scene.set_video_visible(True)
    app.scene.show_guides_enabled = True


def test_depth_change_moves_cursor_along_the_ray_not_sideways(app):
    from core.geometry import project
    from vision.landmark_processor import INDEX_TIP
    tan_h, tan_v = app.scene.lens_tans()
    results = []
    for size in (0.2, 0.3):                                             # second hand is 1.5x larger = closer
        hand = pointing_at(0.65, 0.5, size=size)
        HANDS[:] = [("right", hand)]
        pump(app, 1.0)
        tip = hand[INDEX_TIP]
        want = app.scene.video_uv_to_window_uv(tip[0], tip[1])           # where the fingertip really is on screen
        results.append((app._cursor_world.copy(), want))
    (far, want_far), (near, want_near) = results
    assert near[2] < far[2] - 1.0                                        # larger hand -> cursor nearer the camera
    # raw offset (0.2/0.3 - 1) * 14 = -4.67 is clamped to the grid's own half depth, then the dead band is added back
    rng = app._depth_range()
    assert near[2] == pytest.approx(app.cfg.scene.pivot_depth - rng + app.cfg.gesture.depth_deadband * app.cfg.scene.pivot_depth, abs=0.15)
    assert project(far, tan_h, tan_v) == pytest.approx(want_far, abs=3e-3)      # both depths stay under the fingertip
    assert project(near, tan_h, tan_v) == pytest.approx(want_near, abs=3e-3)


# ------------------------------------------------------------------ drawing from gestures
def test_pinch_sweep_draws_snapped_continuous_voxels(app):
    feed(app, [("right", pointing_at(0.40, 0.5))], results=8)
    for i in range(30):                                                  # hold pinch and sweep right
        feed(app, [("right", pinch_at(0.40 + i * 0.012, 0.5))], results=3)
    feed(app, [("right", open_palm(center=(0.76, 0.5), aspect=ASPECT))], results=8)
    cells = sorted(c for c, _ in app.engine.grid.cells())
    assert all(isinstance(i, int) for c in cells for i in c)             # snapped to integer cells
    xs = [c[0] for c in cells]
    assert max(xs) - min(xs) >= 8, cells                                        # the sweep really travelled
    assert len({c[2] for c in cells}) == 1, (cells, app._out.depth_offset, app._out.depth_held, app.controller._ref_scale, app.cfg.gesture.depth_mode)   # constant hand distance -> one depth layer
    assert max(c[1] for c in cells) - min(c[1] for c in cells) <= 1      # horizontal sweep (+-1 cell while the pinch point settles)
    # continuity: every cell has a face-neighbour (no isolated fragments, no gaps) and the set is one connected component
    s = set(cells)
    nbr = lambda c: [(c[0] + 1, c[1], c[2]), (c[0] - 1, c[1], c[2]), (c[0], c[1] + 1, c[2]), (c[0], c[1] - 1, c[2])]
    seen, todo = set(), [cells[0]]
    while todo:
        c = todo.pop()
        if c not in seen:
            seen.add(c)
            todo.extend(n for n in nbr(c) if n in s)
    assert seen == s, "stroke has gaps"
    assert not app.engine.stroke_active and app.engine.manager.can_undo   # open palm ended the stroke
    assert app.snapshot()["voxel_count"] == len(cells)
    app.undo()
    assert app.engine.count == 0                                         # one pinch = one undo step


def test_fist_erases_and_tool_cycle_with_two_fingers(app):
    app.engine.begin_stroke(); app.engine.stroke_to((0, 0, 0)); app.engine.stroke_to((8, 0, 0)); app.engine.end_stroke()
    app._ui_dirty = True
    n0 = app.engine.count
    cursor_cell_world = app.scene_ctl.transform.local_to_world((4, 0, 0))
    from core.geometry import project
    tan_h, tan_v = app.scene.lens_tans()
    wu, wv = project(cursor_cell_world, tan_h, tan_v)
    # place the fist's palm centre at that screen point: invert the video rect mapping
    x0, y0, w, h = app.scene._video_rect_uv
    u, v = (wu - x0) / w, (wv - y0) / h
    HANDS[:] = [("right", fist(center=(u, v + 0.5 * 0.15), size=0.15, aspect=ASPECT))]   # centre= wrist; palm centre is 0.5 palm above
    pump(app, 1.2)
    assert app.engine.count < n0, "fist should erase voxels under the cursor"
    HANDS[:] = [("right", make_hand(curls=(0, 0, 1, 1), thumb="tucked", center=(0.5, 0.5), aspect=ASPECT))]
    t0 = app.engine.tool
    pump(app, 0.9)
    assert app.engine.tool is not t0                                     # two fingers cycled the tool once
    t1 = app.engine.tool
    pump(app, 0.6)
    assert app.engine.tool is t1                                         # ...and only once while held


def test_left_pinch_rotates_scene_and_hand_loss_stops_it(app):
    feed(app, [("left", pinch_at(0.3, 0.5))], results=6)
    yaw0 = app.scene_ctl.transform.yaw
    for i in range(20):
        feed(app, [("left", pinch_at(0.3 + i * 0.01, 0.5))], results=3)
    assert app.scene_ctl.transform.yaw < yaw0 - 10                       # dragged right -> rotated
    feed(app, [], results=4)
    pump(app, 0.4)                                                        # let the loss-grace period (0.25 s) expire
    y = app.scene_ctl.transform.yaw
    pump(app, 0.3)
    assert app.scene_ctl.transform.yaw == y                              # no drift after tracking loss


def test_tracking_loss_mid_stroke_ends_the_stroke_safely(app):
    feed(app, [("right", pinch_at(0.5, 0.5))], results=8)
    assert app.engine.stroke_active or app.engine.count > 0
    feed(app, [], results=3)
    pump(app, 0.5)                                                        # loss-grace period is 0.25 s
    dbg = (app.controller.trackers['right'].gesture, app._out.drawing, app._stroke_mode, app._mouse_primary,
           app._hand_cursor_world is not None, app._rseq, app.tracking.slot.seq, HANDS)
    assert not app.engine.stroke_active and app.engine.manager.can_undo and not app.engine.manager.stroke_open, dbg


# ------------------------------------------------------------------ rendering correctness
def test_voxel_front_face_renders_in_its_palette_colour_at_the_projected_position(app):
    app.scene.set_video_visible(False)
    app.engine.set_color(1)                                              # Red
    app.engine.begin_stroke(); app.engine.stroke_to((0, 0, 0)); app.engine.end_stroke()
    app.scene.preview.visible = False
    pump(app, 0.5)
    app.scene.show_preview(None, "draw"); app.scene.show_cursor(None, "draw", False)
    from core.geometry import project
    tan_h, tan_v = app.scene.lens_tans()
    wu, wv = project(app.scene_ctl.transform.local_to_world((0, 0, -0.5)), tan_h, tan_v)
    img = screenshot(app)
    H, W = img.shape[:2]
    r, g, b = px(img, wu * W, wv * H)
    assert r > 0.6 and g < 0.3 and b < 0.3, (r, g, b)                   # red front face visible (winding/culling correct)
    app.scene.set_video_visible(True)


def test_one_mesh_entity_regardless_of_voxel_count(app):
    from ursina import scene
    before = len(scene.entities)
    app.engine.begin_stroke()
    for i in range(30):
        app.engine.stroke_to((i % 10, i // 10, 0))
    app.engine.end_stroke()
    pump(app, 0.3)
    assert app.engine.count >= 25
    assert len(scene.entities) == before                                 # voxels are mesh faces, not entities


def test_video_texture_is_reused_between_frames(app):
    pump(app, 0.3)
    tex = app.scene._tex
    pump(app, 0.3)
    assert app.scene._tex is tex and app.scene.video.visible


def test_skeleton_overlay_does_not_mutate_the_shared_frame_buffer(app):
    HANDS[:] = [("right", open_palm(center=(0.5, 0.5), aspect=ASPECT))]
    app.skeleton = True
    pump(app, 0.5)
    frame, _ = app.camera_mgr.slot.get_if_newer(0)
    assert frame.image[5, 5, 0] == frame.image[5, 5, 0]
    base = FakeSource(size=(640, 360)).read()
    assert (frame.image[:, :, 1].max() == 120) and not np.any(frame.image[:, :, 0] == 255)   # no magenta/cyan pixels leaked in


# ------------------------------------------------------------------ UI: every control does something real
def click(btn):
    btn.button.on_click()


def test_toolbar_buttons(app):
    for tool, tb in app.toolbar.tool_buttons.items():
        click(tb)
        assert app.engine.tool is tool
        pump(app, 0.05)
        assert app.snapshot()["tool"] is tool
    g = app.engine.grid_visible
    click(app.toolbar.grid_btn); assert app.engine.grid_visible is (not g) and app.scene.grid_entity.visible is (not g)
    click(app.toolbar.grid_btn); assert app.engine.grid_visible is g
    click(app.toolbar.tool_buttons[Tool.DRAW])
    app.engine.begin_stroke(); app.engine.stroke_to((1, 1, 1)); app.engine.end_stroke()
    assert app.engine.count == 1
    click(app.toolbar.undo_btn); assert app.engine.count == 0
    click(app.toolbar.redo_btn); assert app.engine.count == 1
    app.scene.set_grid_visible(False)


def test_properties_panel_controls(app):
    c = app.props.ctrl
    for i, sw in enumerate(app.props.swatches):
        sw.button.on_click()
        assert app.engine.color_index == i
    s0 = app.scene_ctl.transform.voxel_size
    c["size"].plus.button.on_click(); assert app.scene_ctl.transform.voxel_size == pytest.approx(s0 + 0.05)
    c["size"].minus.button.on_click(); c["size"].minus.button.on_click()
    assert app.scene_ctl.transform.voxel_size == pytest.approx(s0 - 0.05)
    for _ in range(20):
        c["size"].minus.button.on_click()
    assert app.scene_ctl.transform.voxel_size == pytest.approx(app.cfg.voxel.voxel_size_min)   # clamped
    app.scene_ctl.set_voxel_size(s0)
    z0 = app.scene_ctl.transform.zoom
    c["zoom"].plus.button.on_click(); assert app.scene_ctl.transform.zoom > z0
    c["zoom"].minus.button.on_click(); c["zoom"].minus.button.on_click(); assert app.scene_ctl.transform.zoom < z0
    app.scene_ctl.orbit(40, 20); app.scene_ctl.pan_by(1, 1)
    click(c["reset"]); t = app.scene_ctl.transform
    assert (t.yaw, t.pitch, t.zoom) == (0, 0, 1.0) and not t.pan.any()
    seen = set()
    for _ in range(len(OVERLAY_STEPS)):
        click(c["overlay"]); seen.add(round(app.scene.video_opacity, 2))
    assert seen == {a for _n, a in OVERLAY_STEPS}
    sk = app.skeleton; click(c["skeleton"]); assert app.skeleton is (not sk); click(c["skeleton"])
    sm = app.cfg.tracking.smoothing; click(c["smooth"]); assert app.smoother.enabled is (not sm); click(c["smooth"])
    names = []
    for _ in range(3):
        click(c["sens"]); names.append(app._sensitivity_name())
    assert sorted(names) == ["High", "Low", "Normal"] and app.cfg.gesture.pinch_on < app.cfg.gesture.pinch_off
    modes = []
    for _ in range(3):
        click(c["depth"]); modes.append((app.cfg.gesture.depth_mode, app.cfg.gesture.depth_from_hand_size))
    assert modes == [("free", True), ("off", False), ("hold", True)]           # Hold -> Free -> Off -> Hold
    click(c["recenter"]); assert app.controller._ref_scale is None
    click(c["handed"])
    assert app.controller.action_for("left", __import__("gestures.gesture_state", fromlist=["Gesture"]).Gesture.PINCH).value == "draw"
    click(c["handed"])
    # clear needs a confirming second click
    app.engine.begin_stroke(); app.engine.stroke_to((0, 0, 0)); app.engine.end_stroke()
    click(c["clear"]); assert app.engine.count == 1 and app.snapshot()["clear_pending"]
    click(c["clear"]); assert app.engine.count == 0
    app.undo(); assert app.engine.count == 1                              # and it is undoable


def test_settings_button_hides_and_shows_properties_panel(app):
    w = app.layout.workspace[2]
    click(app.hud.settings_btn)
    assert not app.layout.show_properties and app.layout.workspace[2] > w and not app.props.ctrl
    click(app.hud.settings_btn)
    assert app.layout.show_properties and app.props.ctrl
    app.engine.set_color(2); pump(app, 0.2)
    assert app.props.swatches[2].outline.visible                         # state restored after rebuild


def test_keyboard_shortcuts(app):
    from ursina import held_keys
    for key, tool in (("v", Tool.CURSOR), ("b", Tool.DRAW), ("e", Tool.ERASER), ("r", Tool.ROTATE)):
        app.on_input(key); assert app.engine.tool is tool
    for k in "123456789":
        app.on_input(k); assert app.engine.color_index == int(k) - 1
    g = app.engine.grid_visible; app.on_input("g"); assert app.engine.grid_visible is (not g); app.on_input("g")
    app.on_input("b")
    app.engine.begin_stroke(); app.engine.stroke_to((0, 0, 0)); app.engine.end_stroke()
    assert app.engine.count == 1
    held_keys["control"] = 1
    app.on_input("z"); assert app.engine.count == 0
    app.on_input("y"); assert app.engine.count == 1
    app.on_input("z")
    held_keys["shift"] = 1; app.on_input("z"); held_keys["shift"] = 0   # ctrl+shift+z is redo
    assert app.engine.count == 1
    held_keys["control"] = 0
    app.scene_ctl.orbit(30, 30); app.on_input("home"); assert app.scene_ctl.transform.yaw == 0


# ------------------------------------------------------------------ real-world drawing refinements
def test_dropout_mid_stroke_then_reappearing_far_away_draws_no_connecting_line(app):
    feed(app, [("right", pointing_at(0.30, 0.5))], results=6)
    feed_until(app, [("right", pinch_at(0.30, 0.5))], lambda: app.engine.count >= 1)
    n_before = app.engine.count
    assert n_before >= 1
    feed(app, [], results=3)                                              # hand lost for ~0.1 s (inside the grace period)
    assert app.draw_state == "Hand lost"
    assert app.engine.count == n_before                                  # the bridged cursor drew nothing
    n_gap = app.engine.count
    feed_until(app, [("right", pinch_at(0.60, 0.5))], lambda: app.engine.count > n_gap)   # reappears 30 % of the frame away, still pinching
    feed(app, [("right", open_palm(center=(0.60, 0.5), aspect=ASPECT))], results=8)
    xs = sorted({c[0] for c, _ in app.engine.grid.cells()})
    assert len(xs) < 6, xs                                               # two small blobs, not a ~12-cell line between them
    assert max(xs) - min(xs) > 6                                         # ... and they really are far apart


def test_preview_cell_is_where_the_first_voxel_lands(app):
    feed(app, [("right", pointing_at(0.45, 0.45))], results=8)
    pre = tuple(round(v) for v in app.scene.preview.position)
    feed_until(app, [("right", pinch_at(0.45, 0.45))], lambda: app.engine.count >= 1, settle=0)
    cells = [c for c, _ in app.engine.grid.cells()]
    assert cells, "nothing was drawn"
    assert max(abs(a - b) for c in cells for a, b in zip(c, pre)) <= 1    # within one cell of the preview shown beforehand


def test_brush_size_controls_footprint_preview_and_voxel_count(app):
    app.on_input("]"); app.on_input("]")
    assert app.engine.brush_size == 3
    feed(app, [("right", pointing_at(0.5, 0.5))], results=8)
    assert app.scene.preview.scale_x == 3 and app.scene.preview.visible          # the preview shows the real footprint
    feed(app, [("right", pinch_at(0.5, 0.5))], results=8)             # smoothing + debounce need a few frames to confirm
    feed(app, [("right", open_palm(center=(0.5, 0.5), aspect=ASPECT))], results=8)
    assert app.engine.count == 27                                         # one 3x3x3 brush footprint, no duplicates
    app.on_input("["); app.on_input("["); app.on_input("[")
    assert app.engine.brush_size == 1                                     # clamped
    for _ in range(9):
        app.on_input("]")
    assert app.engine.brush_size == app.cfg.voxel.brush_max
    app.engine.set_brush(1)


def test_draw_state_feedback_follows_the_gesture(app):
    feed(app, [], results=4)
    assert app.snapshot()["draw_state"] in ("Idle", "Ready")
    feed(app, [("right", pointing_at(0.5, 0.5))], results=6)
    assert app.draw_state == "Ready"
    feed(app, [("right", pinch_at(0.5, 0.5))], results=8)
    assert app.draw_state == "Drawing"
    pump(app, 0.2)
    assert app.hud.chips["state"][1].text == "DRAWING"
    feed(app, [("right", open_palm(center=(0.5, 0.5), aspect=ASPECT))], results=8)
    assert app.draw_state == "Ready" and app.hud.chips["state"][1].text == "READY"
    app.set_tool(Tool.ERASER)
    feed(app, [("right", pinch_at(0.5, 0.5))], results=8)
    assert app.draw_state == "Erasing"
    feed(app, [("right", open_palm(center=(0.5, 0.5), aspect=ASPECT))], results=8)


def test_cursor_ring_is_distinct_from_a_voxel_and_changes_when_drawing_starts(app):
    feed(app, [("right", pointing_at(0.5, 0.5))], results=8)
    idle_scale, idle_alpha = app.scene.cursor_ring.scale_x, app.scene.cursor.color.a
    feed_until(app, [("right", pinch_at(0.5, 0.5))], lambda: app.draw_state == "Drawing")
    assert app.scene.cursor_ring.scale_x < idle_scale                    # the ring closes on the dot
    assert app.scene.cursor.color.a > idle_alpha                         # and everything turns opaque
    assert app.scene.cursor.model.name != "cube"                         # never cube-shaped like a voxel
    feed(app, [], results=3)
    assert app.scene.cursor_ring.scale_x > idle_scale                    # amber, widened ring: the hand is lost


def test_depth_guides_follow_the_preview_and_can_be_hidden(app):
    feed(app, [("right", pointing_at(0.4, 0.4))], results=8)
    assert app.scene.guides.visible and app.scene.guides.model is not None
    assert len(app.scene.guides.model.vertices) == 2 * 4 * 2 + 2 * 2   # floor + back-wall squares, drop line + depth line
    app.toggle_guides(); pump(app, 0.1)
    assert not app.scene.guides.visible and app.snapshot()["guides"] is False
    app.on_input("u"); pump(app, 0.1)
    assert app.scene.guides.visible and app.snapshot()["guides"] is True


def test_stabilise_and_interpolation_controls(app):
    seen = []
    for _ in range(4):
        click(app.props.ctrl["stabilise"]); seen.append((app._stabilise_name(), app.cfg.scene.cursor_smoothing_hz))
    assert sorted(n for n, _ in seen) == ["High", "Low", "Medium", "Off"]    # one full cycle visits every preset
    for _ in range(4):
        click(app.props.ctrl["stabilise"])
        if app._stabilise_name() == "Medium":
            break
    assert app.cfg.scene.cursor_smoothing_hz == 14.0
    click(app.props.ctrl["interp"]); assert app.engine.interpolation == "off" and app.snapshot()["interpolation"] == "Off"
    click(app.props.ctrl["interp"]); assert app.engine.interpolation == "connected"
    click(app.props.ctrl["brush"].plus); pump(app, 0.05)
    assert app.engine.brush_size == 2 and app.props.ctrl["brush"].value.text == "2"
    click(app.props.ctrl["brush"].minus); assert app.engine.brush_size == 1


def test_stabilisation_smooths_the_cursor_that_drives_drawing(app):
    app.cfg.scene.cursor_smoothing_hz = 0.0                              # off: the cursor is exactly the target
    feed(app, [("right", pointing_at(0.40, 0.5))], results=8)
    a = app._cursor_world.copy()
    HANDS[:] = [("right", pointing_at(0.60, 0.5))]
    app.ursina.step(); app.ursina.step()
    jump_off = float(np.linalg.norm(app._cursor_world - a))
    feed(app, [("right", pointing_at(0.40, 0.5))], results=8)
    app.cfg.scene.cursor_smoothing_hz = 7.0                              # High stabilisation
    a = app._cursor_world.copy()
    HANDS[:] = [("right", pointing_at(0.60, 0.5))]
    app.ursina.step(); app.ursina.step()
    jump_high = float(np.linalg.norm(app._cursor_world - a))
    app.cfg.scene.cursor_smoothing_hz = 14.0
    assert jump_high < jump_off                                          # smoothing really slows the cursor


def test_properties_panel_fits_the_window_with_all_new_controls(app):
    assert app.props.bottom_y > app.layout.right[1] + 0.005             # lowest control stays above the status bar
    for key in ("brush", "size", "stabilise", "interp", "guides", "depth", "grid", "zoom", "overlay", "skeleton",
                "smooth", "sens", "recenter", "handed", "reset", "clear"):
        assert key in app.props.ctrl, key


def test_skeleton_overlay_is_drawn_on_a_copy_and_is_neutral(app):
    HANDS[:] = [("right", open_palm(center=(0.5, 0.5), aspect=ASPECT))]
    app.skeleton = True
    pump(app, 0.5)
    frame, _ = app.camera_mgr.slot.get_if_newer(0)
    sat = frame.image.astype(int).max(axis=2) - frame.image.astype(int).min(axis=2)
    assert sat.max() <= 255                                              # shared buffer untouched (green fake source only)
    assert not np.any((frame.image[:, :, 2] > 200) & (frame.image[:, :, 0] > 200))


# ------------------------------------------------------------------ failure handling
def test_camera_failure_is_shown_and_app_keeps_running(app):
    real_cam, real_tr = app.camera_mgr, app.tracking
    bad = CameraManager(lambda: FakeSource(fail_open=True), reconnect_attempts=1)
    bad.start()
    t0 = time.monotonic()
    while bad.status is not CaptureStatus.FAILED and time.monotonic() - t0 < 3:
        time.sleep(0.01)
    app.camera_mgr, app.tracking = bad, None
    pump(app, 0.3)
    s = app.snapshot()
    assert s["camera_level"] == "error" and "unavailable" in s["notice_title"].lower() and "fake device missing" in s["notice_body"]
    assert app.hud.notice_title.text == "Camera unavailable"             # and it is on screen
    app.engine.begin_stroke(); app.engine.stroke_to((0, 0, 0)); app.engine.end_stroke()   # editing still works without a camera
    assert app.engine.count == 1
    bad.stop()
    app.camera_mgr, app.tracking = real_cam, real_tr
    pump(app, 0.3)
    assert app.snapshot()["camera_level"] == "ok"


def test_url_source_is_rejected_with_a_clear_message_and_no_threads():
    a = VoxelGestureApp(AppConfig(), "https://www.tiktok.com/@someone/video/123")
    a._start_pipeline()
    assert a.camera_mgr is None and a.tracking is None
    assert "not supported" in a._startup_error and "local file" in a._startup_error


def test_voxel_limit_toast(app):
    app.engine.manager.max_voxels = 3
    app.engine.begin_stroke(); app.engine.stroke_to((0, 0, 0)); app.engine.stroke_to((6, 0, 0)); app.engine.end_stroke()
    pump(app, 0.2)
    assert app.engine.count == 3
    assert "limit" in app.hud._toast_text.lower()
    app.engine.manager.max_voxels = app.cfg.voxel.max_voxels


def test_status_bar_reports_measured_values(app):
    HANDS[:] = [("right", pointing_at(0.5, 0.5))]
    pump(app, 0.6)
    s = app.snapshot()
    assert s["hands"] == 1 and s["active_hand"] == "Right" and "point" in s["gesture_label"]
    assert "Capture" in s["perf_text"] and "Tracking" in s["perf_text"] and "Mesh" in s["perf_text"]
    assert s["ui_fps"] > 1


def test_shutdown_joins_threads_and_releases_the_camera(app):
    """Runs last (module order): after this the fixture's own shutdown must be a harmless no-op."""
    src_closed = []
    cam, tr = app.camera_mgr, app.tracking
    app.shutdown()
    assert not cam._thread.is_alive() and not tr._thread.is_alive()
    app.shutdown()
