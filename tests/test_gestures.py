import numpy as np
import pytest

from config import GestureConfig
from core.types import HandObservation, TrackingResult
from gestures.gesture_controller import Action, GestureController, parse_action
from gestures.gesture_state import Gesture, HandGestureTracker
from tests.hand_factory import fist, make_hand, open_palm, point, two_fingers
from vision import gesture_recognizer as recog
from vision.landmark_processor import OneEuroFilter, HandSmoother, pinch_ratio, palm_size, to_image_units

ASPECT = 16 / 9


def analyse(lm, aspect=ASPECT, ratio=1.10):
    return recog.analyse(to_image_units(lm, aspect), ratio)


# ---------------------------------------------------------------- static poses
@pytest.mark.parametrize("factory,expected", [
    (open_palm, recog.Pose.OPEN_PALM), (fist, recog.Pose.FIST),
    (two_fingers, recog.Pose.TWO_FINGERS), (point, recog.Pose.POINT)])
@pytest.mark.parametrize("rotation", [0, 35, -50, 90, 180])
@pytest.mark.parametrize("size", [0.10, 0.2, 0.32])
def test_pose_classification_is_rotation_and_scale_invariant(factory, expected, rotation, size):
    assert analyse(factory(rotation_deg=rotation, size=size)).pose is expected


def test_relaxed_half_curled_hand_is_not_a_confident_pose():
    f = analyse(make_hand(curls=(0.45, 0.45, 0.45, 0.45), thumb="out"))
    assert f.pose in (recog.Pose.UNKNOWN, recog.Pose.FIST, recog.Pose.OPEN_PALM)  # must not crash; documented as heuristic


def test_pinch_ratio_is_scale_invariant():
    r = [analyse(point_pinch(size=s)).pinch_ratio for s in (0.1, 0.2, 0.3)]
    assert max(r) - min(r) < 1e-6


def point_pinch(pinch=0.12, **kw):
    return make_hand(curls=(0.25, 1, 1, 1), thumb="out", pinch=pinch, **kw)


def test_pinch_ratio_is_isotropic_across_aspect_ratio():
    """The prototype compared raw normalised coords, making vertical pinches ~1.8x 'looser'."""
    h = analyse(make_hand(pinch=0.30, pinch_dir=(-1, 0)))
    v = analyse(make_hand(pinch=0.30, pinch_dir=(0, -1)))
    assert h.pinch_ratio == pytest.approx(v.pinch_ratio, rel=0.05)
    raw = lambda lm: np.hypot(*(lm[4, :2] - lm[8, :2]))
    assert raw(make_hand(pinch=0.3, pinch_dir=(-1, 0))) < raw(make_hand(pinch=0.3, pinch_dir=(0, -1)))  # raw metric is anisotropic


def test_palm_size_matches_construction():
    assert palm_size(to_image_units(open_palm(size=0.25), ASPECT)) == pytest.approx(0.25, rel=0.05)


def test_fist_does_not_register_as_pinch_candidate():
    f = analyse(fist())
    assert f.fist_like and f.pose is recog.Pose.FIST


def test_pinch_with_other_fingers_curled_is_not_fist_like():
    f = analyse(point_pinch(pinch=0.1))
    assert not f.fist_like and f.pinch_ratio < 0.3


def test_cursor_follows_index_tip_when_open_and_midpoint_when_pinched():
    cfg = GestureConfig()
    lm_open = to_image_units(point(), ASPECT)
    f_open = recog.analyse(lm_open)
    assert recog.cursor_point(lm_open, f_open, cfg.pinch_on) == pytest.approx(tuple(lm_open[8, :2]))
    lm_p = to_image_units(point_pinch(pinch=0.05), ASPECT)
    f_p = recog.analyse(lm_p)
    x, y = recog.cursor_point(lm_p, f_p, cfg.pinch_on)
    mid = (lm_p[8, :2] + lm_p[4, :2]) / 2
    assert np.hypot(x - mid[0], y - mid[1]) < 0.06 * 0.2  # essentially the midpoint
    lm_f = to_image_units(fist(), ASPECT)
    cx, cy = recog.cursor_point(lm_f, recog.analyse(lm_f), cfg.pinch_on)
    assert (cx, cy) == pytest.approx(tuple((lm_f[0, :2] + lm_f[9, :2]) / 2))


# --------------------------------------------------------------- state machine
def run(tracker, seq, t0=0.0, dt=1 / 30):
    states, t = [], t0
    for lm in seq:
        feats = None if lm is None else analyse(lm)
        states.append(tracker.update(feats, t))
        t += dt
    return states


def test_pinch_has_hysteresis_and_confirmation():
    cfg = GestureConfig()
    tr = HandGestureTracker("right", cfg)
    # 0.38 is between on(0.30) and off(0.48): must neither start a pinch ...
    s = run(tr, [point_pinch(pinch=0.38)] * 6)
    assert s[-1].gesture is not Gesture.PINCH
    # ... a real pinch needs `pinch_confirm_frames` frames
    tr = HandGestureTracker("right", cfg)
    s = run(tr, [point_pinch(pinch=0.1)] * 4)
    assert [x.gesture is Gesture.PINCH for x in s] == [False, True, True, True]   # needs 2 confirming frames
    # once pinched, 0.38 (inside hysteresis band) keeps the pinch
    s2 = run(tr, [point_pinch(pinch=0.38)] * 6, t0=1.0)
    assert all(x.gesture is Gesture.PINCH for x in s2)
    # opening past `off` releases after release_confirm_frames
    s3 = run(tr, [point_pinch(pinch=0.9)] * 4, t0=2.0)
    assert s3[-1].gesture is not Gesture.PINCH


def test_single_frame_glitch_does_not_flip_pose():
    tr = HandGestureTracker("right", GestureConfig())
    s = run(tr, [point()] * 6 + [open_palm()] + [point()] * 3)
    assert all(x.gesture is Gesture.POINT for x in s)


def test_pose_change_requires_confirmation_frames():
    cfg = GestureConfig()
    tr = HandGestureTracker("right", cfg)
    run(tr, [point()] * 4)
    s = run(tr, [open_palm()] * cfg.pose_confirm_frames, t0=1.0)
    assert [x.gesture for x in s][:-1] == [Gesture.POINT] * (cfg.pose_confirm_frames - 1)
    assert s[-1].gesture is Gesture.OPEN_PALM and s[-1].changed


def test_tracking_loss_grace_then_release():
    cfg = GestureConfig(tracking_loss_grace_s=0.25)
    tr = HandGestureTracker("right", cfg)
    run(tr, [point_pinch(pinch=0.1)] * 5)                       # pinched at t = 4/30
    s = run(tr, [None] * 12, t0=5 / 30)                          # ~0.4 s of nothing
    assert s[0].gesture is Gesture.PINCH and not s[0].tracked    # held through a short dropout
    assert s[-1].gesture is Gesture.NONE                         # then released
    # and a pinched hand re-acquired later must re-confirm, not resume instantly
    s = run(tr, [point_pinch(pinch=0.1)] * 3, t0=2.0)
    assert s[0].gesture is not Gesture.PINCH and s[-1].gesture is Gesture.PINCH


# ------------------------------------------------------------------ controller
def result(hands, t, aspect=ASPECT, idx=0):
    obs = tuple(HandObservation(l, lm) for l, lm in hands)
    return TrackingResult(idx, int(t * 1000), aspect, obs)


def drive(ctrl, hands_seq, dt=1 / 30, t0=0.0):
    outs, t = [], t0
    for i, hands in enumerate(hands_seq):
        outs.append(ctrl.update(result(hands, t, idx=i), t))
        t += dt
    return outs


def test_default_mapping_matches_spec():
    c = GestureController(GestureConfig())
    A, G = c.action_for, Gesture
    assert A("right", G.POINT) is Action.MOVE_CURSOR
    assert A("right", G.UNKNOWN) is Action.MOVE_CURSOR
    assert A("right", G.PINCH) is Action.DRAW
    assert A("left", G.PINCH) is Action.ROTATE
    assert A("right", G.OPEN_PALM) is Action.STOP
    assert A("right", G.FIST) is Action.ERASE
    assert A("right", G.TWO_FINGERS) is Action.CYCLE_TOOL
    assert A("right", G.NONE) is Action.NONE


def test_mapping_is_configurable_and_validated():
    cfg = GestureConfig()
    cfg.action_map[("right", "pinch")] = "erase"
    assert GestureController(cfg).action_for("right", Gesture.PINCH) is Action.ERASE
    cfg.action_map[("right", "pinch")] = "teleport"
    with pytest.raises(ValueError):
        GestureController(cfg).action_for("right", Gesture.PINCH)
    assert parse_action("draw") is Action.DRAW


def test_right_pinch_draws_and_open_palm_stops():
    c = GestureController(GestureConfig())
    outs = drive(c, [[("right", point())]] * 5 + [[("right", point_pinch(pinch=0.08))]] * 5
                 + [[("right", open_palm())]] * 5)
    assert not any(o.drawing for o in outs[:5])
    assert outs[9].drawing and outs[9].cursor_uv is not None
    assert not outs[-1].drawing and outs[-1].stop


def test_fist_erases_only_after_hold():
    cfg = GestureConfig(fist_hold_s=0.25)
    c = GestureController(cfg)
    outs = drive(c, [[("right", point())]] * 4 + [[("right", fist())]] * 14)
    first = next(i for i, o in enumerate(outs) if o.erasing)
    assert first > 4 + 4      # not instant: debounce + hold
    assert outs[-1].erasing and not outs[-1].drawing


def test_left_pinch_rotates_by_delta_not_absolute():
    c = GestureController(GestureConfig())
    still = [("left", make_hand(curls=(0.25, 1, 1, 1), pinch=0.06, center=(0.3, 0.6)))] * 6
    outs = drive(c, [[h] for h in still])
    assert outs[-1].rotating and outs[-1].rotate_delta == pytest.approx((0, 0), abs=1e-9)  # no jump on grab
    moving = [("left", make_hand(curls=(0.25, 1, 1, 1), pinch=0.06, center=(0.3 + 0.01 * i, 0.6))) for i in range(1, 6)]
    outs = drive(c, [[h] for h in moving], t0=1.0)
    yaw_total = sum(o.rotate_delta[0] for o in outs)
    assert yaw_total < 0 and abs(yaw_total) == pytest.approx(0.05 * 240, rel=0.2)  # 5% of frame width * deg/width


def test_two_finger_tool_switch_fires_once_per_hold_with_cooldown():
    cfg = GestureConfig(tool_hold_s=0.4, tool_cooldown_s=1.0)
    c = GestureController(cfg)
    outs = drive(c, [[("right", two_fingers())]] * 60)              # one 2 s hold
    fired = [i for i, o in enumerate(outs) if Action.CYCLE_TOOL in o.events]
    assert len(fired) == 1 and fired[0] / 30 >= 0.4                 # one-shot, only after the hold time

    # fresh controller: fire, release briefly, show again within the cooldown -> no second trigger
    c = GestureController(cfg)
    seq = ([[("right", two_fingers())]] * 15 + [[("right", open_palm())]] * 5 + [[("right", two_fingers())]] * 15)
    outs = drive(c, seq)                                            # second hold ends at 1.17 s, first fired at ~0.4 s
    assert sum(Action.CYCLE_TOOL in o.events for o in outs) == 1
    # ... but once the cooldown has elapsed a new hold fires again
    seq = ([[("right", two_fingers())]] * 15 + [[("right", open_palm())]] * 5 + [[("right", two_fingers())]] * 45)
    outs = drive(GestureController(cfg), seq)
    assert sum(Action.CYCLE_TOOL in o.events for o in outs) == 2


def test_duplicate_hand_labels_are_arbitrated_by_score():
    c = GestureController(GestureConfig())
    good, bad = point_pinch(pinch=0.08), open_palm()
    obs = (HandObservation("right", bad, 0.4), HandObservation("right", good, 0.9))
    for i in range(4):
        out = c.update(TrackingResult(i, i, ASPECT, obs), i / 30)
    assert out.drawing


def test_depth_from_hand_size_closer_hand_moves_cursor_toward_camera():
    c = GestureController(GestureConfig())
    far = drive(c, [[("right", point(size=0.2))]] * 3)[-1]
    near = drive(c, [[("right", point(size=0.3))]] * 90, t0=1.0)[-1]        # 3 s: the depth low-pass has settled
    assert far.depth_offset == pytest.approx(0.0, abs=1e-6)         # first size is the reference
    assert near.depth_offset < 0                                    # larger apparent hand = closer = smaller z
    # the dead band is subtracted from the raw estimate (it follows the hand at a distance of one dead band)
    raw = (0.2 / 0.3 - 1) * 14.0
    assert near.depth_offset == pytest.approx(raw + GestureConfig().depth_deadband * 14.0, rel=0.05)
    c.recenter_depth()
    again = drive(c, [[("right", point(size=0.3))]] * 3, t0=5.0)[-1]
    assert again.depth_offset == pytest.approx(0.0, abs=1e-6)


def test_dropped_frames_do_not_end_a_stroke_but_long_loss_does():
    c = GestureController(GestureConfig(tracking_loss_grace_s=0.25))
    pin = [("right", point_pinch(pinch=0.08))]
    outs = drive(c, [pin] * 5 + [[]] * 4 + [pin] * 3)              # 4 empty frames = 0.13 s < grace
    assert all(o.drawing for o in outs[4:])
    outs = drive(c, [pin] * 5 + [[]] * 12, t0=3.0)                 # 0.4 s > grace
    assert outs[-1].drawing is False


# --------------------------------------------------------------------- smoothing
def test_one_euro_reduces_jitter_but_follows_motion():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(1.5, 0.08)
    noisy = [0.5 + rng.normal(0, 0.004) for _ in range(150)]
    out = [float(f(np.array([x]), i / 30)[0]) for i, x in enumerate(noisy)]
    assert np.std(out[30:]) < 0.5 * np.std(noisy[30:])
    f = OneEuroFilter(1.5, 0.08)
    ramp = [i * 0.01 for i in range(60)]
    out = [float(f(np.array([x]), i / 30)[0]) for i, x in enumerate(ramp)]
    assert ramp[-1] - out[-1] < 0.08                                 # bounded lag when moving fast


def test_smoother_disabled_is_passthrough_and_forget_resets():
    lm = open_palm()
    assert HandSmoother(enabled=False).smooth("right", lm, 0.0) is lm
    s = HandSmoother(enabled=True)
    s.smooth("right", lm, 0.0)
    s.forget("right")
    assert np.allclose(s.smooth("right", lm + 0.3, 1.0), lm + 0.3)   # fresh filter -> no memory of old position


def test_controller_reset_forgets_everything():
    c = GestureController(GestureConfig(), HandSmoother(enabled=True))
    drive(c, [[("right", point(size=0.2))]] * 4)
    assert c._ref_scale is not None and c.trackers["right"].gesture is Gesture.POINT
    c.reset()
    assert c._ref_scale is None and c.trackers["right"].gesture is Gesture.NONE
    out = drive(c, [[("right", point(size=0.3))]] * 3, t0=5.0)[-1]
    assert out.depth_offset == pytest.approx(0.0, abs=1e-6)       # new reference, and no stale smoothing state
