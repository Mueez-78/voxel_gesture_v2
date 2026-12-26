"""Regression tests for the real-world drawing refinements (no webcam, no display needed).

Each test pins down one cause of the "large, extensive, noisy strokes" problem or one of its fixes.
"""
import numpy as np
import pytest

from config import AppConfig, GestureConfig
from core.geometry import DepthFilter, SceneTransform, unproject
from gestures.gesture_controller import GestureController
from tests.hand_factory import make_hand
from tests.test_gestures import drive, point, result
from vision.landmark_processor import HandSmoother
from voxel.voxel_engine import Tool, VoxelEngine, brush_offsets, brush_shift

ASPECT = 16 / 9
TAN_H = np.tan(np.radians(26.0))
TAN_V = TAN_H / ASPECT


def eng(**kw):
    return VoxelEngine(half_extent=12, max_voxels=20000, **kw)


def pinch(x, y, size=0.2):
    return make_hand(curls=(0.25, 1, 1, 1), pinch=0.06, center=(x, y), size=size, aspect=ASPECT)


# ----------------------------------------------------------------------- depth filter
def test_depth_filter_ignores_jitter_inside_the_dead_band():
    f = DepthFilter(deadband=0.5, smoothing_hz=0.0)
    out = [f.update(x, i * 0.033) for i, x in enumerate([0.0, 0.3, -0.4, 0.45, -0.2, 0.1])]
    assert out == [0.0] * 6


def test_depth_filter_follows_real_movement_without_a_step():
    f = DepthFilter(deadband=0.5, smoothing_hz=0.0)
    f.update(0.0, 0.0)
    outs = [f.update(x, 0.033 * (i + 1)) for i, x in enumerate(np.linspace(0, 3, 31))]
    steps = np.diff([0.0] + outs)
    assert outs[-1] == pytest.approx(2.5)                    # ends one dead band short of the input
    assert steps.max() <= 0.1 + 1e-9                          # never jumps: it moves as the input moves
    f2 = DepthFilter(deadband=0.5, smoothing_hz=0.0)
    f2.update(0.0, 0.0)
    assert f2.update(-3.0, 0.1) == pytest.approx(-2.5)        # symmetric


def test_depth_filter_lowpass_smooths_a_sudden_move_and_reset_forgets():
    f = DepthFilter(deadband=0.0, smoothing_hz=8.0)
    f.update(0.0, 0.0)
    first = f.update(4.0, 1 / 30)
    assert 0.5 < first < 3.0                                  # moved toward the target but not all the way
    for i in range(60):
        v = f.update(4.0, (i + 2) / 30)
    assert v == pytest.approx(4.0, abs=0.01)
    f.reset()
    assert f.update(1.0, 10.0) == 1.0                         # first value after reset is taken as is


def test_depth_noise_no_longer_reaches_the_cursor():
    """4 % palm-size noise used to move the cursor 0.56 world units = 1.6 cells in z."""
    rng = np.random.default_rng(3)
    sizes = 0.2 * (1 + rng.uniform(-0.04, 0.04, 120))
    ctrl = GestureController(GestureConfig(), HandSmoother(enabled=False))
    outs = drive(ctrl, [[("right", point(size=float(s)))] for s in sizes])
    z = np.array([o.depth_offset for o in outs])
    # (the reference is the first, itself noisy, sample, so the output may settle to a small constant offset
    #  during the first few frames; after that it must not move at all)
    assert np.ptp(z[60:]) < 1e-3, np.ptp(z[60:])      # < 0.003 of a cell
    assert np.abs(z).max() <= (0.08 - 0.04) * 14.0 + 1e-9        # worst case 8 % apparent change minus the dead band

    raw = GestureController(GestureConfig(depth_deadband=0.0, depth_smoothing_hz=0.0), HandSmoother(enabled=False))
    z_raw = np.array([o.depth_offset for o in drive(raw, [[("right", point(size=float(s)))] for s in sizes])])
    assert np.ptp(z_raw) / 0.35 > 1.0                          # the old behaviour: more than a whole cell of z jitter


# ----------------------------------------------------------------------- depth modes
def hand_sizes_stroke(mode, sizes_open, sizes_pinch):
    cfg = GestureConfig(depth_mode=mode, depth_smoothing_hz=0.0)
    c = GestureController(cfg, HandSmoother(enabled=False))
    seq = [[("right", point(size=s))] for s in sizes_open] + [[("right", pinch(0.5, 0.5, s))] for s in sizes_pinch]
    return drive(c, seq)


def test_hold_mode_freezes_depth_for_the_whole_stroke():
    outs = hand_sizes_stroke("hold", [0.2] * 6, [0.2] * 3 + [0.26] * 10 + [0.14] * 10)    # hand moves +-30 % mid-stroke
    drawing = [o for o in outs if o.drawing]
    assert len(drawing) > 10
    assert all(o.depth_held for o in drawing)
    assert np.ptp([o.depth_offset for o in drawing]) < 1e-9


def test_free_mode_lets_depth_follow_the_hand_and_off_ignores_it():
    free = hand_sizes_stroke("free", [0.2] * 6, [0.2] * 3 + [0.26] * 10)
    assert free[-1].depth_offset < -1.0 and not any(o.depth_held for o in free)
    c = GestureController(GestureConfig(depth_mode="off"), HandSmoother(enabled=False))
    off = drive(c, [[("right", point(size=s))] for s in (0.2, 0.3, 0.1)])
    assert all(o.depth_offset == 0.0 for o in off)


def test_depth_hold_ends_with_the_stroke():
    outs = hand_sizes_stroke("hold", [0.2] * 6, [0.2] * 5)
    c = GestureController(GestureConfig(depth_mode="hold", depth_smoothing_hz=0.0), HandSmoother(enabled=False))
    seq = ([[("right", point(size=0.2))]] * 6 + [[("right", pinch(0.5, 0.5, 0.2))]] * 5 + [[("right", point(size=0.2))]] * 4
           + [[("right", point(size=0.3))]] * 20)
    o = drive(c, seq)
    assert not o[-1].depth_held and o[-1].depth_offset < -1.0   # released: depth follows the hand again


# ----------------------------------------- stroke thickness: the combined effect on real strokes
def draw_horizontal_stroke(cfg: GestureConfig, noise: float, seed=7, voxel_size=0.35):
    """Sweep a pinching hand across the frame at constant distance with palm-size noise; return the voxel set."""
    rng = np.random.default_rng(seed)
    ctrl = GestureController(cfg, HandSmoother(enabled=False))
    tf = SceneTransform(pivot_depth=14.0, voxel_size=voxel_size)
    e = eng()
    seq = [[("right", point(size=0.2))]] * 6
    n = 40
    for i in range(n):
        size = 0.2 * (1 + rng.uniform(-noise, noise))
        seq.append([("right", pinch(0.30 + 0.4 * i / (n - 1), 0.5, size))])
    seq += [[("right", point(size=0.2))]] * 4
    e.begin_stroke()
    t = 0.0
    for i, hands in enumerate(seq):
        out = ctrl.update(result(hands, t, idx=i), t, 14.0, 4.2)
        t += 1 / 30
        if out.drawing and out.cursor_uv is not None and out.draw_hand_valid:
            wu, wv = out.cursor_uv
            world = unproject(wu, wv, 14.0 + out.depth_offset, TAN_H, TAN_V)
            e.stroke_to(tf.world_to_local(world), Tool.DRAW)
    e.end_stroke()
    cells = [c for c, _ in e.grid.cells()]
    return cells


def test_noisy_hand_size_makes_thick_strokes_without_the_fix_and_a_single_layer_with_it():
    fixed = draw_horizontal_stroke(GestureConfig(), noise=0.04)
    old = draw_horizontal_stroke(GestureConfig(depth_mode="free", depth_deadband=0.0, depth_smoothing_hz=0.0), noise=0.04)
    zs_fixed = {c[2] for c in fixed}
    zs_old = {c[2] for c in old}
    assert len(zs_fixed) == 1, zs_fixed
    assert len(zs_old) >= 3, zs_old                              # the original behaviour smeared the line over several z layers
    assert len(old) > 1.8 * len(fixed)                           # ... and produced far more voxels for the same movement


# ----------------------------------------------------------------- tracking loss
def test_controller_reports_dropouts_and_reacquisition():
    c = GestureController(GestureConfig(), HandSmoother(enabled=False))
    seq = [[("right", pinch(0.4, 0.5))]] * 5 + [[]] * 3 + [[("right", pinch(0.8, 0.5))]] * 3
    outs = drive(c, seq)
    assert all(o.draw_hand_valid for o in outs[:5])
    gap = outs[5:8]
    assert not any(o.draw_hand_valid for o in gap)
    assert [o.drawing for o in gap] == [True, True, True]        # still inside the 0.25 s grace period: the gesture is held
    assert gap[0].cursor_uv is not None                           # the cursor is only bridging; callers must not draw from it
    assert outs[8].reacquired and outs[8].draw_hand_valid
    assert not outs[9].reacquired


def test_pen_does_not_connect_across_a_dropout():
    e = eng()
    e.begin_stroke()
    e.stroke_to((-8, 0, 0)); e.stroke_to((-7, 0, 0))
    e.break_path()                                                # what the app does on ``reacquired``
    e.stroke_to((8, 0, 0)); e.stroke_to((9, 0, 0))
    e.end_stroke()
    xs = sorted(c[0] for c, _ in e.grid.cells())
    assert xs == [-8, -7, 8, 9]                                   # two separate segments, nothing in between
    assert e.manager.can_undo
    e.manager.undo()
    assert e.count == 0                                           # still ONE undo step


def test_tracking_glitch_jump_draws_nothing_and_costs_nothing():
    e = eng()
    e.begin_stroke()
    e.stroke_to((0, 0, 0)); e.stroke_to((1, 0, 0))
    assert e.stroke_to((20, 0, 0)) == 0                           # one-frame leap: rejected
    assert e.jumps_rejected == 1 and e.count == 2
    e.stroke_to((1.4, 0, 0))                                      # the hand was really still here: carry on, connected
    e.stroke_to((3, 0, 0))
    e.end_stroke()
    assert sorted(c[0] for c, _ in e.grid.cells()) == [0, 1, 2, 3]


def test_sustained_relocation_restarts_the_pen_without_a_line():
    e = eng()
    e.begin_stroke()
    e.stroke_to((-6, 0, 0))
    assert e.stroke_to((9, 0, 0)) == 0                            # first sample at the new place: wait
    assert e.stroke_to((9.2, 0, 0)) == 1                          # second sample agrees: restart there, one cell
    e.stroke_to((10, 0, 0))
    e.end_stroke()
    assert sorted(c[0] for c, _ in e.grid.cells()) == [-6, 9, 10]


def test_legitimate_fast_movement_below_the_jump_limit_is_still_gap_free():
    e = eng()
    e.begin_stroke()
    e.stroke_to((-5, 0, 0)); e.stroke_to((4.4, 0, 0))             # 9.4 cells in one update
    e.end_stroke()
    assert sorted(c[0] for c, _ in e.grid.cells()) == list(range(-5, 5))


# ------------------------------------------------------------ interpolation and brush
def test_interpolation_off_places_only_sampled_cells():
    e = eng(interpolation="off")
    e.begin_stroke()
    e.stroke_to((0, 0, 0)); e.stroke_to((5, 0, 0))
    e.end_stroke()
    assert sorted(c[0] for c, _ in e.grid.cells()) == [0, 5]
    e2 = eng(interpolation="connected")
    e2.begin_stroke()
    e2.stroke_to((0, 0, 0)); e2.stroke_to((5, 0, 0))
    e2.end_stroke()
    assert e2.count == 6


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_brush_is_an_n_cube_with_a_consistent_preview_shift(n):
    offs = brush_offsets(n)
    assert len(offs) == n ** 3 and len(set(offs)) == n ** 3
    lo, hi = min(o[0] for o in offs), max(o[0] for o in offs)
    assert hi - lo + 1 == n
    assert (lo + hi) / 2.0 == pytest.approx(brush_shift(n))      # the preview cube is centred exactly on the footprint


def test_brush_places_erases_and_undoes_as_one_step():
    e = eng(brush_size=3)
    e.begin_stroke(); e.stroke_to((0, 0, 0)); e.end_stroke()
    assert e.count == 27
    e.begin_stroke(); e.stroke_to((0, 0, 0), Tool.ERASER); e.end_stroke()
    assert e.count == 0
    e.manager.undo()
    assert e.count == 27
    assert e.set_brush(99, maximum=5) == 5 and e.set_brush(-3) == 1


def test_brush_stroke_stays_gap_free_and_does_not_duplicate():
    e = eng(brush_size=2)
    e.begin_stroke()
    e.stroke_to((0, 0, 0)); e.stroke_to((6, 0, 0)); e.stroke_to((6, 0, 0))
    e.end_stroke()
    assert e.count == 8 * 1 + 4 * 6                                # first 2x2x2 block, then one 2x2 slab per extra cell
    assert {c[0] for c, _ in e.grid.cells()} == set(range(-1, 7))


# --------------------------------------------------------------------- config / window
def test_new_defaults_are_the_documented_ones():
    c = AppConfig()
    assert c.gesture.depth_mode == "hold" and 0.02 <= c.gesture.depth_deadband <= 0.08
    assert c.voxel.brush_size == 1 and c.voxel.interpolation == "connected" and c.voxel.max_jump_cells >= 6
    assert c.scene.cursor_smoothing_hz > 0 and c.scene.show_guides


def test_window_is_shrunk_to_fit_small_desktops_and_never_enlarged():
    from ui.layout import fit_window_size
    assert fit_window_size(1536, 800, 3840, 2160) == (1536, 800)
    w, h = fit_window_size(1536, 800, 1366, 768)
    assert w <= 1366 - 40 and h <= 768 - 110
    assert w / h == pytest.approx(1536 / 800, rel=0.01)           # aspect preserved
    assert fit_window_size(1536, 800, 100, 100)[0] >= 640        # absurdly small desktops are clamped, not zero


# ------------------------------------------------------------ skeleton vs 3D content
def test_skeleton_overlay_is_neutral_and_not_a_palette_colour():
    import cv2  # noqa: F401
    from core.types import HandObservation
    from vision.overlay import draw_hands
    from voxel.voxel_materials import PALETTE
    lm = make_hand(curls=(0, 0, 0, 0), center=(0.5, 0.6), size=0.2, aspect=1.0)
    img = np.zeros((360, 640, 3), np.uint8)
    draw_hands(img, [HandObservation("right", lm, 0.9)])
    painted = img[img.sum(axis=2) > 0].astype(int)
    assert len(painted) > 50
    assert (painted.max(axis=1) - painted.min(axis=1)).max() < 40   # grey-ish: no saturated cyan/pink/etc.
    palette = {tuple(rgb) for _n, rgb in PALETTE}
    assert not any(tuple(p) in palette for p in painted)
    assert painted.max() < 255 * 0.7 + 1                            # semi-transparent over black
    before = img.copy()
    draw_hands(img, [])
    assert np.array_equal(img, before)
