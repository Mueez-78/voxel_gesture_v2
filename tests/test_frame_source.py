import time

import numpy as np
import pytest

from core.camera_manager import CameraManager, CaptureStatus, LatestSlot
from core.frame_source import (FrameSource, SourceUnavailable, UnsupportedSource, VideoFileSource, WebcamSource,
                               create_source, register_source_factory)
from tests.fakes import FakeSource

cv2 = pytest.importorskip("cv2")


# ------------------------------------------------------------------ factory
def test_factory_dispatch_webcam_file_and_unsupported(tmp_path):
    assert isinstance(create_source(0), WebcamSource) and create_source("2").index == 2
    assert isinstance(create_source("clip.mp4"), VideoFileSource)
    assert isinstance(create_source(tmp_path / "x.mov"), VideoFileSource)
    for url in ("https://www.tiktok.com/@a/video/1", "http://example.com/a.mp4", "rtsp://cam/stream"):
        with pytest.raises(UnsupportedSource) as e:
            create_source(url)
        assert "not supported" in str(e.value)
    with pytest.raises(UnsupportedSource):
        create_source(3.5)


def test_registry_allows_new_source_types_without_touching_pipeline():
    class Net(FakeSource):
        pass
    register_source_factory(lambda s: isinstance(s, str) and s.startswith("fake://"), lambda s: Net(count=2))
    src = create_source("fake://anything")
    assert isinstance(src, Net)
    from core import frame_source
    frame_source._FACTORIES.pop(0)              # keep the global registry clean for other tests


# ------------------------------------------------------------------ real files (OpenCV, generated in tmp)
def make_video(path, n=12, size=(64, 48), fps=24):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        pytest.skip("OpenCV build cannot write mp4")
    for i in range(n):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[:, :, 2] = 200           # BGR red
        img[:, : size[0] // 2, 1] = 255
        img[0, 0] = (i * 20 % 255, 0, 0)
        w.write(img)
    w.release()


def test_video_file_source_reads_all_frames_as_rgb_then_ends(tmp_path):
    p = tmp_path / "v.mp4"
    make_video(p, n=10)
    s = VideoFileSource(p)
    s.open()
    assert s.size == (64, 48) and s.fps == pytest.approx(24, abs=1) and not s.is_live
    frames = []
    while (f := s.read()) is not None:
        frames.append(f)
    assert len(frames) == 10 and s.ended
    f = frames[3]
    assert f.shape == (48, 64, 3) and f.dtype == np.uint8
    assert f[30, 50, 0] > 150 and f[30, 50, 2] < 80        # BGR red -> RGB red channel (conversion verified)
    s.close(); s.close()                                    # idempotent


def test_video_file_loop_never_ends(tmp_path):
    p = tmp_path / "v.mp4"
    make_video(p, n=5)
    s = VideoFileSource(p, loop=True)
    s.open()
    assert sum(1 for _ in range(23) if s.read() is not None) == 23 and not s.ended
    s.close()


def test_video_file_errors_are_clear(tmp_path):
    with pytest.raises(SourceUnavailable, match="not found"):
        VideoFileSource(tmp_path / "missing.mp4").open()
    bad = tmp_path / "notes.txt"; bad.write_text("hi")
    with pytest.raises(SourceUnavailable, match="Unsupported video type"):
        VideoFileSource(bad).open()
    corrupt = tmp_path / "broken.mp4"; corrupt.write_bytes(b"not a video" * 100)
    with pytest.raises(SourceUnavailable):
        VideoFileSource(corrupt, open_timeout_s=0.5).open()


def test_webcam_open_failure_is_reported_not_hung():
    t0 = time.monotonic()
    with pytest.raises(SourceUnavailable):
        WebcamSource(index=97, open_timeout_s=0.5).open()      # no such device in CI / this sandbox
    assert time.monotonic() - t0 < 5


# ------------------------------------------------------------------ latest slot
def test_latest_slot_drops_stale_items_and_wakes_waiters():
    s = LatestSlot()
    assert s.get_if_newer(0) == (None, 0)
    s.put("a"); s.put("b")                     # a is overwritten, never queued
    item, seq = s.get_if_newer(0)
    assert item == "b" and seq == 2
    assert s.get_if_newer(seq) == (None, seq)
    import threading
    threading.Timer(0.05, lambda: s.put("c")).start()
    t0 = time.monotonic()
    item, seq2 = s.wait_newer(seq, 2.0)
    assert item == "c" and time.monotonic() - t0 < 1.0
    assert s.wait_newer(seq2, 0.05) == (None, seq2)           # timeout returns cleanly


# ------------------------------------------------------------------ camera manager
def wait_for(pred, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_capture_thread_publishes_mirrored_frames_and_stops_cleanly():
    src = FakeSource(size=(40, 20))
    m = CameraManager(lambda: src, mirror=True)
    m.start()
    assert wait_for(lambda: m.status is CaptureStatus.RUNNING and m.slot.seq > 3)
    frame, _ = m.slot.get_if_newer(0)
    assert frame.image.shape == (20, 40, 3) and frame.image.flags["C_CONTIGUOUS"]
    # FakeSource paints the LEFT half green; mirrored, that must now be the RIGHT half
    assert frame.image[5, 35, 1] == 120 and frame.image[5, 5, 1] == 0
    assert frame.index > 0 and m.frame_size == (40, 20) and m.description == "Fake camera"
    m.stop()
    assert m.status is CaptureStatus.STOPPED and src.closed and not m._thread.is_alive()
    m.stop()                                                   # idempotent


def test_capture_without_mirror_keeps_orientation():
    m = CameraManager(lambda: FakeSource(size=(40, 20)), mirror=False)
    m.start()
    assert wait_for(lambda: m.slot.seq > 1)
    frame, _ = m.slot.get_if_newer(0)
    assert frame.image[5, 5, 1] == 120
    m.stop()


def test_camera_open_failure_retries_then_fails_without_hanging():
    attempts = []
    def factory():
        attempts.append(1)
        return FakeSource(fail_open=True)
    m = CameraManager(factory, reconnect_attempts=3, reconnect_delay_s=0.01)
    m.start()
    assert wait_for(lambda: m.status is CaptureStatus.FAILED)
    assert len(attempts) == 3 and "fake device missing" in m.error
    m.stop()
    assert m.status is CaptureStatus.FAILED                    # failure is not overwritten by stop()


def test_camera_disconnect_triggers_reconnect_and_resumes():
    sources = []
    def factory():
        s = FakeSource(fail_after=5) if not sources else FakeSource()
        sources.append(s)
        return s
    m = CameraManager(factory, read_failures_before_reconnect=5, reconnect_delay_s=0.01)
    m.start()
    assert wait_for(lambda: len(sources) >= 2, 5.0), "should have opened a second source after the stall"
    assert wait_for(lambda: m.status is CaptureStatus.RUNNING and m.slot.seq > 8)
    assert sources[0].closed                                   # dead device released before reconnecting
    m.stop()


def test_video_end_sets_ended_status_and_keeps_last_frame():
    m = CameraManager(lambda: FakeSource(count=6, live=False, fps=500.0), mirror=False)
    m.start()
    assert wait_for(lambda: m.status is CaptureStatus.ENDED)
    assert m.slot.seq == 6 and m.slot.get_if_newer(0)[0] is not None
    m.stop()
    assert m.status is CaptureStatus.ENDED


def test_files_are_paced_to_their_nominal_fps_but_live_sources_are_not():
    m = CameraManager(lambda: FakeSource(count=8, live=False, fps=40.0), mirror=False)   # 8 frames @40fps = 0.2 s
    t0 = time.monotonic(); m.start()
    assert wait_for(lambda: m.status is CaptureStatus.ENDED, 3.0)
    assert time.monotonic() - t0 >= 0.15
    m.stop()
    m = CameraManager(lambda: FakeSource(count=200, live=True), mirror=False)
    t0 = time.monotonic(); m.start()
    assert wait_for(lambda: m.status is CaptureStatus.ENDED, 3.0)
    assert time.monotonic() - t0 < 1.5
    m.stop()


def test_unexpected_exception_in_source_is_contained():
    class Boom(FakeSource):
        def read(self):
            raise RuntimeError("driver exploded")
    m = CameraManager(lambda: Boom())
    m.start()
    assert wait_for(lambda: m.status is CaptureStatus.FAILED)
    assert "driver exploded" in m.error
    m.stop()
