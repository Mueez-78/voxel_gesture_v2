import hashlib
import time

import numpy as np
import pytest

from config import MODEL_PATH, MODEL_SHA256, TrackingConfig
from core.camera_manager import CameraManager, CaptureStatus
from tests.fakes import FakeSource, ScriptedTracker, drawing_script
from vision.hand_tracker import TrackerError, TrackingThread, ensure_model


def wait_for(pred, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_model_file_in_assets_matches_official_checksum():
    assert MODEL_PATH.is_file()
    assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == MODEL_SHA256
    assert ensure_model(MODEL_PATH, download=False) == MODEL_PATH


def test_ensure_model_rejects_wrong_or_missing_files(tmp_path):
    bad = tmp_path / "m.task"; bad.write_bytes(b"corrupt")
    with pytest.raises(TrackerError, match="checksum"):
        ensure_model(bad)
    with pytest.raises(TrackerError, match="missing"):
        ensure_model(tmp_path / "nope.task", download=False)


def test_tracking_thread_publishes_latest_results_and_closes_tracker():
    cam = CameraManager(lambda: FakeSource(size=(32, 18)), mirror=False)
    tracker = ScriptedTracker(drawing_script)
    tt = TrackingThread(cam, lambda: tracker)
    cam.start(); tt.start()
    assert wait_for(lambda: tt.slot.seq > 5)
    res, _ = tt.slot.get_if_newer(0)
    assert res.aspect == pytest.approx(32 / 18) and tt.ready and not tt.failed
    tt.stop(); cam.stop()
    assert tracker.closed and not tt._thread.is_alive()


def test_tracking_init_failure_is_reported_not_raised():
    def broken():
        raise TrackerError("model exploded")
    cam = CameraManager(lambda: FakeSource(size=(32, 18)))
    tt = TrackingThread(cam, broken)
    tt.start()
    assert wait_for(lambda: tt.failed)
    assert "model exploded" in tt.error and not tt.ready
    tt.stop()


def test_tracking_survives_occasional_errors_but_gives_up_when_persistent():
    class Flaky(ScriptedTracker):
        def detect(self, rgb, ts, idx=0):
            self.calls += 1
            if self.calls % 3 == 0:
                raise RuntimeError("bad frame")
            return super().detect(rgb, ts, idx)
    cam = CameraManager(lambda: FakeSource(size=(32, 18)), mirror=False)
    tt = TrackingThread(cam, lambda: Flaky(drawing_script))
    cam.start(); tt.start()
    assert wait_for(lambda: tt.slot.seq > 10) and not tt.failed
    tt.stop(); cam.stop()

    class Dead(ScriptedTracker):
        def detect(self, *a, **k):
            raise RuntimeError("dead")
    cam = CameraManager(lambda: FakeSource(size=(32, 18)), mirror=False)
    tt = TrackingThread(cam, lambda: Dead(drawing_script), max_consecutive_errors=5)
    cam.start(); tt.start()
    assert wait_for(lambda: tt.failed) and "dead" in tt.error
    tt.stop(); cam.stop()


def test_real_mediapipe_video_mode_runs_on_blank_and_noise_frames():
    """Exercises the real HandLandmarker (VIDEO mode) with the shipped model; needs mediapipe, no camera."""
    pytest.importorskip("mediapipe")
    pytest.importorskip("cv2")
    from vision.hand_tracker import HandTracker
    tr = HandTracker(MODEL_PATH, TrackingConfig())
    try:
        blank = np.full((360, 640, 3), 90, np.uint8)
        for i in range(5):
            r = tr.detect(blank, i * 33, i)
            assert r.hands == () and r.aspect == pytest.approx(640 / 360) and r.inference_ms > 0
        # timestamps must be strictly increasing for MediaPipe: a repeated/older timestamp must not crash
        tr.detect(blank, 0, 9); tr.detect(blank, 0, 10)
        big = np.random.default_rng(1).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)   # exercises the downscale path
        assert tr.detect(big, 1000, 11).aspect == pytest.approx(1920 / 1080)
    finally:
        tr.close()
        tr.close()                                  # idempotent


def test_handedness_inversion_for_unmirrored_sources():
    pytest.importorskip("mediapipe")
    from types import SimpleNamespace as NS
    from vision.hand_tracker import HandTracker
    tr = HandTracker(MODEL_PATH, TrackingConfig(), invert_handedness=True)
    try:
        lm = [NS(x=0.5, y=0.5, z=0.0)] * 21
        fake = NS(hand_landmarks=[lm, lm], handedness=[[NS(category_name="Left", score=0.9)], [NS(category_name="Right", score=0.8)]])
        real = tr._lm
        tr._lm = NS(detect_for_video=lambda img, ts: fake, close=real.close)
        res = tr.detect(np.zeros((90, 160, 3), np.uint8), 5, 1)
        assert [h.label for h in res.hands] == ["right", "left"]          # inverted
        tr.invert = False
        assert [h.label for h in tr.detect(np.zeros((90, 160, 3), np.uint8), 50, 2).hands] == ["left", "right"]
        tr._lm = real
    finally:
        tr.close()
