"""MediaPipe Hand Landmarker (VIDEO mode) wrapped in a worker thread."""
from __future__ import annotations

import hashlib
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from config import MODEL_SHA256, MODEL_URL, TrackingConfig
from core.camera_manager import CameraManager, LatestSlot
from core.types import HandObservation, TrackingResult


class TrackerError(Exception):
    """MediaPipe / model problems that should be shown to the user."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(path: Path, download: bool = True, timeout_s: float = 30.0) -> Path:
    """Return a verified model path, downloading it once if it is missing.

    The file is verified against the known SHA-256 of Google's official model
    (the prototype downloaded without any integrity check or timeout).
    """
    path = Path(path)
    if path.is_file():
        if _sha256(path) != MODEL_SHA256:
            raise TrackerError(f"{path} does not match the expected MediaPipe model checksum; "
                               f"delete it and let the app re-download, or restore it from the repository.")
        return path
    if not download:
        raise TrackerError(f"MediaPipe model missing: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=timeout_s) as r, open(tmp, "wb") as f:
            f.write(r.read())
        if _sha256(tmp) != MODEL_SHA256:
            raise TrackerError("Downloaded model failed checksum verification")
        tmp.replace(path)
    except TrackerError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise TrackerError(f"Could not download the MediaPipe model ({e}). Download {MODEL_URL} "
                           f"manually and place it at {path}") from e
    return path


class HandTracker:
    """Synchronous detector; use from a single thread. Call :meth:`close` when done."""

    def __init__(self, model_path: Path, cfg: TrackingConfig, invert_handedness: bool = False):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except Exception as e:
            raise TrackerError(f"MediaPipe is not available ({e}). Install it: pip install -r requirements.txt") from e
        self._mp = mp
        self.cfg = cfg
        self.invert = invert_handedness
        self._last_ts = -1
        try:
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,      # temporal tracking between frames
                num_hands=cfg.num_hands,
                min_hand_detection_confidence=cfg.min_detection_confidence,
                min_hand_presence_confidence=cfg.min_presence_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
            )
            self._lm = vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            raise TrackerError(f"Could not initialise the MediaPipe hand landmarker: {e}") from e

    def detect(self, rgb: np.ndarray, timestamp_ms: int, frame_index: int = 0) -> TrackingResult:
        h, w = rgb.shape[:2]
        img = rgb
        side = max(h, w)
        if side > self.cfg.inference_max_side:   # landmarks are normalised, so resizing is transparent
            import cv2
            s = self.cfg.inference_max_side / side
            img = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        ts = max(int(timestamp_ms), self._last_ts + 1)   # MediaPipe requires strictly increasing timestamps
        self._last_ts = ts
        t0 = time.perf_counter()
        res = self._lm.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)), ts)
        dt = (time.perf_counter() - t0) * 1000.0
        hands = []
        for lms, handed in zip(res.hand_landmarks or [], res.handedness or []):
            cat = handed[0]
            label = cat.category_name.lower()
            if self.invert:
                label = "left" if label == "right" else "right"
            arr = np.array([(p.x, p.y, p.z) for p in lms], dtype=np.float64)
            hands.append(HandObservation(label, arr, float(cat.score)))
        return TrackingResult(frame_index, int(timestamp_ms), w / h, tuple(hands), dt)

    def close(self) -> None:
        lm, self._lm = getattr(self, "_lm", None), None
        if lm is not None:
            lm.close()


class TrackingThread:
    """Pulls the newest frame, runs inference, publishes the newest result."""

    def __init__(self, camera: CameraManager, tracker_factory, max_consecutive_errors: int = 20):
        self.camera = camera
        self._factory = tracker_factory
        self.slot: LatestSlot[TrackingResult] = LatestSlot()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._max_errors = max_consecutive_errors
        self.error = ""
        self.ready = False
        self.failed = False
        self.fps = 0.0
        self.inference_ms = 0.0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="tracking", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        tracker = None
        try:
            tracker = self._factory()            # created in this thread: MediaPipe objects are thread-affine
            self.ready = True
            last_seq, errors, last_t = 0, 0, None
            while not self._stop.is_set():
                frame, last_seq = self.camera.slot.wait_newer(last_seq, 0.1)
                if frame is None:
                    continue
                try:
                    res = tracker.detect(frame.image, frame.timestamp_ms, frame.index)
                    errors = 0
                except Exception as e:
                    errors += 1
                    self.error = f"Hand tracking error: {e}"
                    if errors >= self._max_errors:
                        self.failed = True
                        return
                    continue
                self.inference_ms = res.inference_ms if self.inference_ms == 0 else 0.9 * self.inference_ms + 0.1 * res.inference_ms
                now = time.monotonic()
                if last_t is not None and now > last_t:
                    inst = 1.0 / (now - last_t)
                    self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
                last_t = now
                self.slot.put(res)
        except TrackerError as e:
            self.error, self.failed = str(e), True
        except Exception as e:
            self.error, self.failed = f"Tracking thread crashed: {e}", True
        finally:
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
