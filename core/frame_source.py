"""Video input abstraction.

The vision pipeline only ever sees :class:`FrameSource` objects, so webcams,
video files and (later) network sources are interchangeable.  To add a new
source type, subclass :class:`FrameSource` and register a factory with
:func:`register_source_factory`; nothing in the tracking or gesture code changes.

Not implemented on purpose: URL sources.  ``cv2.VideoCapture`` can open a
*direct media stream* URL only when OpenCV's FFmpeg build has network support;
a page URL (YouTube, TikTok, ...) is not a media stream and needs a separate
downloader that respects the platform's terms.  Such a downloader should
produce a local file and hand it to :class:`VideoFileSource`.
"""
from __future__ import annotations

import abc
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

SourceSpec = Union[int, str, Path]
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv"}


class FrameSourceError(Exception):
    """Base class for input problems that should be shown to the user."""


class SourceUnavailable(FrameSourceError):
    """The device/file could not be opened."""


class UnsupportedSource(FrameSourceError):
    """The requested kind of source is not implemented."""


class FrameSource(abc.ABC):
    """Produces RGB ``uint8`` frames. Not thread-safe: use from one thread."""

    is_live: bool = True          # live sources are never paced; files are (see CaptureThread)

    def __init__(self) -> None:
        self.ended = False        # True once a finite source is exhausted
        self.fps: float = 0.0     # nominal fps if known (0 = unknown)
        self.size: Tuple[int, int] = (0, 0)   # (width, height) of the first frame

    @property
    @abc.abstractmethod
    def description(self) -> str: ...

    @abc.abstractmethod
    def open(self) -> None:
        """Open the source or raise :class:`SourceUnavailable`."""

    @abc.abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Next RGB frame, or ``None`` if no frame is available right now / at the end."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release all resources. Must be safe to call repeatedly."""


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise SourceUnavailable("OpenCV (opencv-python) is not installed: pip install -r requirements.txt") from e


class _CvSource(FrameSource):
    def __init__(self) -> None:
        super().__init__()
        self._cap = None

    def _finish_open(self, what: str, timeout_s: float) -> None:
        cv2 = _cv2()
        cap = self._cap
        deadline = time.monotonic() + timeout_s
        first = None
        while cap is not None and cap.isOpened() and time.monotonic() < deadline:
            ok, bgr = cap.read()
            if ok and bgr is not None:
                first = bgr
                break
            time.sleep(0.05)
        if first is None:
            self.close()
            raise SourceUnavailable(f"{what} opened but produced no frames within {timeout_s:.0f}s")
        self.size = (int(first.shape[1]), int(first.shape[0]))
        self._pending = cv2.cvtColor(first, cv2.COLOR_BGR2RGB)

    def read(self) -> Optional[np.ndarray]:
        if self._pending is not None:
            img, self._pending = self._pending, None
            return img
        if self._cap is None:
            return None
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        return _cv2().cvtColor(bgr, _cv2().COLOR_BGR2RGB)

    _pending: Optional[np.ndarray] = None

    def close(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()


class WebcamSource(_CvSource):
    is_live = True

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, open_timeout_s: float = 5.0):
        super().__init__()
        self.index, self.width, self.height, self.timeout = index, width, height, open_timeout_s

    @property
    def description(self) -> str:
        return f"Webcam {self.index}"

    def open(self) -> None:
        cv2 = _cv2()
        # DirectShow starts much faster than the default MSMF backend on Windows.
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise SourceUnavailable(
                f"Could not open camera {self.index}. Is it connected, not in use by another "
                f"application, and allowed in your OS privacy settings?")
        self._cap = cap
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._finish_open(f"Camera {self.index}", self.timeout)


class VideoFileSource(_CvSource):
    is_live = False

    def __init__(self, path: Union[str, Path], loop: bool = False, open_timeout_s: float = 5.0):
        super().__init__()
        self.path = Path(path)
        self.loop = loop
        self.timeout = open_timeout_s

    @property
    def description(self) -> str:
        return f"Video file {self.path.name}"

    def open(self) -> None:
        cv2 = _cv2()
        if not self.path.is_file():
            raise SourceUnavailable(f"Video file not found: {self.path}")
        if self.path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise SourceUnavailable(
                f"Unsupported video type {self.path.suffix!r}; expected one of {sorted(VIDEO_EXTENSIONS)}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise SourceUnavailable(f"OpenCV could not decode {self.path.name}")
        self._cap = cap
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 1.0 <= fps <= 240.0 else 30.0
        self._finish_open(self.path.name, self.timeout)

    def read(self) -> Optional[np.ndarray]:
        img = super().read()
        if img is None and self._cap is not None:
            if self.loop:
                self._cap.set(_cv2().CAP_PROP_POS_FRAMES, 0)
                img = super().read()
            if img is None:
                self.ended = True
        return img


# ---------------------------------------------------------------------------
# Factory / registry
# ---------------------------------------------------------------------------
_FACTORIES: List[Tuple[Callable[[SourceSpec], bool], Callable[..., FrameSource]]] = []


def register_source_factory(predicate: Callable[[SourceSpec], bool],
                            factory: Callable[..., FrameSource]) -> None:
    """Register a new input type; later registrations take precedence."""
    _FACTORIES.insert(0, (predicate, factory))


def _is_url(spec: SourceSpec) -> bool:
    return isinstance(spec, str) and "://" in spec


def create_source(spec: SourceSpec, *, width: int = 1280, height: int = 720,
                  open_timeout_s: float = 5.0, loop: bool = False) -> FrameSource:
    """Build a source from ``0`` / ``"1"`` (camera index), a video path, or a registered type."""
    for predicate, factory in _FACTORIES:
        if predicate(spec):
            return factory(spec)
    if _is_url(spec):
        raise UnsupportedSource(
            "URL sources are not supported. Download the video yourself and pass the local file "
            "(remote page URLs such as TikTok are not media streams and cannot be opened directly).")
    if isinstance(spec, int) or (isinstance(spec, str) and spec.strip().isdigit()):
        return WebcamSource(int(spec), width, height, open_timeout_s)
    if isinstance(spec, (str, Path)):
        return VideoFileSource(spec, loop=loop, open_timeout_s=open_timeout_s)
    raise UnsupportedSource(f"Cannot interpret video source {spec!r}")
