"""Threaded webcam capture.

Reading frames in a background thread keeps the newest frame always available,
so a slow inference step never makes the video look laggy -- it just drops
stale frames instead of queueing them.
"""

from __future__ import annotations

import platform
import threading
import time

import cv2
import numpy as np


def backdrop(width: int = 1280, height: int = 720):
    """A still synthetic scene, used when the camera index is negative.

    `--shot` renders the interface over this instead of the webcam, so a
    screenshot of a project's UI needs no camera attached and captures nobody's
    room. Deterministic, so the same call always gives the same image.
    """
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    falloff = np.clip(1.0 - 0.7 * np.sqrt(x * x + y * y), 0.10, 1.0)
    img = np.empty((height, width, 3), np.uint8)
    for channel, tint in enumerate((64, 52, 44)):          # BGR, cool neutral
        img[..., channel] = (falloff * tint).astype(np.uint8)
    return img


def _backends():
    """Capture backends to try, best-first, for this platform."""
    if platform.system() == "Windows":
        # DSHOW opens far faster than MSMF on most Windows webcams.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def open_capture(index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
    """Open a cv2.VideoCapture, trying each backend until one delivers a frame."""
    last_error = "no backend tried"
    for backend in _backends():
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            ok, _ = cap.read()
            if ok:
                return cap
            last_error = f"backend {backend} opened but returned no frame"
            cap.release()
        else:
            last_error = f"backend {backend} could not open camera {index}"
    raise RuntimeError(
        f"Could not open camera {index} ({last_error}). "
        "Close other apps using the webcam, or pass --camera 1."
    )


class CameraStream:
    """Background-thread camera reader. Use as a context manager."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 fps: int = 30, mirror: bool = True):
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self._cap = None
        self._frame = None
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def start(self) -> "CameraStream":
        # A negative index means the synthetic backdrop: no device is opened and
        # no reader thread runs, so --shot works with no camera attached.
        if self.index < 0:
            with self._lock:
                self._frame = backdrop(self.width, self.height)
            return self
        self._cap = open_capture(self.index, self.width, self.height, self.fps)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        # Wait briefly for the first frame so callers never see None.
        deadline = time.time() + 5.0
        while self.read() is None and time.time() < deadline:
            time.sleep(0.01)
        if self.read() is None:
            self.stop()
            raise RuntimeError("Camera opened but produced no frames within 5s.")
        return self

    def _loop(self) -> None:
        while not self._stopped.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame

    def read(self):
        """Newest frame, or None before the first one arrives."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False
