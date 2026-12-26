"""Threaded capture with a latest-frame slot (no queue build-up, no blocking the UI)."""
from __future__ import annotations

import enum
import threading
import time
from typing import Callable, Generic, Optional, TypeVar

import numpy as np

from core.frame_source import FrameSource, FrameSourceError, SourceUnavailable
from core.types import Frame

T = TypeVar("T")


class LatestSlot(Generic[T]):
    """Thread-safe single-item mailbox: writers overwrite, readers get the newest item.

    Dropping stale items is deliberate: for real-time tracking the *newest*
    frame matters, and an unbounded queue would turn slow inference into
    ever-growing latency.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item: Optional[T] = None
        self._seq = 0

    def put(self, item: T) -> None:
        with self._cond:
            self._item = item
            self._seq += 1
            self._cond.notify_all()

    def get_if_newer(self, last_seq: int):
        """Return ``(item, seq)`` if newer than ``last_seq`` else ``(None, last_seq)``."""
        with self._cond:
            if self._item is not None and self._seq != last_seq:
                return self._item, self._seq
            return None, last_seq

    def wait_newer(self, last_seq: int, timeout: float):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq, timeout)
            if self._item is not None and self._seq != last_seq:
                return self._item, self._seq
            return None, last_seq

    @property
    def seq(self) -> int:
        return self._seq


class CaptureStatus(enum.Enum):
    IDLE = "idle"
    CONNECTING = "connecting"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    ENDED = "ended"        # finite source finished
    FAILED = "failed"
    STOPPED = "stopped"


class CameraManager:
    """Owns a :class:`FrameSource` and a capture thread that fills ``slot``."""

    def __init__(self, source_factory: Callable[[], FrameSource], *, mirror: bool = True,
                 reconnect_attempts: int = 5, reconnect_delay_s: float = 1.0,
                 read_failures_before_reconnect: int = 30):
        self._factory = source_factory
        self.mirror = mirror
        self.slot: LatestSlot[Frame] = LatestSlot()
        self._attempts = reconnect_attempts
        self._delay = reconnect_delay_s
        self._max_failures = read_failures_before_reconnect
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status = CaptureStatus.IDLE
        self.error: str = ""
        self.description = ""
        self.fps = 0.0
        self.frame_size = (0, 0)
        self.is_live = True

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.status = CaptureStatus.CONNECTING
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout)
        if self.status not in (CaptureStatus.FAILED, CaptureStatus.ENDED):
            self.status = CaptureStatus.STOPPED

    # -- worker ---------------------------------------------------------------
    def _open(self) -> Optional[FrameSource]:
        try:
            src = self._factory()
            src.open()
            self.description = src.description
            self.is_live = src.is_live
            return src
        except FrameSourceError as e:
            self.error = str(e)
            return None
        except Exception as e:  # defensive: a driver error must not kill the app
            self.error = f"Unexpected camera error: {e}"
            return None

    def _run(self) -> None:
        src: Optional[FrameSource] = None
        index = 0
        t0 = time.monotonic()
        try:
            attempts = 0
            while not self._stop.is_set():
                if src is None:
                    self.status = CaptureStatus.CONNECTING if index == 0 else CaptureStatus.RECONNECTING
                    src = self._open()
                    if src is None:
                        attempts += 1
                        if attempts >= max(1, self._attempts):
                            self.status = CaptureStatus.FAILED
                            return
                        self._stop.wait(self._delay)
                        continue
                    attempts = 0
                    self.error = ""
                    self.frame_size = src.size
                    t0 = time.monotonic() - index / max(src.fps, 30.0)
                failures = 0
                frame_period = 1.0 / src.fps if (not src.is_live and src.fps > 0) else 0.0
                next_t = time.monotonic()
                last_t = None
                while not self._stop.is_set():
                    img = src.read()
                    if img is None:
                        if src.ended:
                            self.status = CaptureStatus.ENDED
                            return
                        failures += 1
                        if failures >= self._max_failures:
                            self.error = "Camera stopped delivering frames"
                            src.close()
                            src = None
                            break
                        self._stop.wait(0.01)
                        continue
                    failures = 0
                    self.status = CaptureStatus.RUNNING
                    if self.mirror:
                        img = np.ascontiguousarray(img[:, ::-1])
                    now = time.monotonic()
                    if last_t is not None and now > last_t:
                        inst = 1.0 / (now - last_t)
                        self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
                    last_t = now
                    index += 1
                    self.slot.put(Frame(img, index, int((now - t0) * 1000)))
                    if frame_period:                       # pace files to real time
                        next_t += frame_period
                        delay = next_t - time.monotonic()
                        if delay > 0:
                            self._stop.wait(delay)
                        else:
                            next_t = time.monotonic()
        except Exception as e:  # never let the thread die silently
            self.error = f"Capture thread crashed: {e}"
            self.status = CaptureStatus.FAILED
        finally:
            if src is not None:
                try:
                    src.close()
                except Exception:
                    pass
