"""MediaPipe Object Detector wrapper (Tasks API).

Wraps the EfficientDet-Lite model, which recognises the 80 COCO categories --
people, cars, cups, laptops, dogs -- and runs comfortably on a CPU. YOLO via
ultralytics would swap in here behind the same `Detection` shape, at the cost
of a couple of gigabytes of PyTorch.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from .models import model_path


@dataclass
class Detection:
    """One detected object in pixel coordinates."""

    label: str
    score: float
    box: tuple[int, int, int, int]      # x0, y0, x1, y1

    @property
    def center(self) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])

    @property
    def area(self) -> float:
        x0, y0, x1, y1 = self.box
        return float(max(0, x1 - x0) * max(0, y1 - y0))


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two boxes: 0 apart, 1 identical."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class ObjectDetector:
    """Reusable front end for the MediaPipe Object Detector in VIDEO mode."""

    def __init__(self, model: str = "efficientdet_lite0.tflite",
                 score_threshold: float = 0.4, max_results: int = 25,
                 allow: list[str] | None = None):
        options = vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path(model)),
            running_mode=vision.RunningMode.VIDEO,
            score_threshold=score_threshold,
            max_results=max_results,
            category_allowlist=allow or None,
        )
        self._detector = vision.ObjectDetector.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def _timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr) -> list[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(image, self._timestamp_ms())

        out: list[Detection] = []
        for det in result.detections or []:
            if not det.categories:
                continue
            category = det.categories[0]
            box = det.bounding_box
            out.append(Detection(
                label=category.category_name or "object",
                score=float(category.score),
                box=(int(box.origin_x), int(box.origin_y),
                     int(box.origin_x + box.width), int(box.origin_y + box.height)),
            ))
        return out

    def close(self) -> None:
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class AsyncDetector:
    """Runs object detection on a worker thread.

    Detection costs about 50 ms per frame whatever resolution you feed it --
    that is the model, not the preprocessing -- so doing it inline caps the
    whole app at 20 FPS and makes the video stutter. Here the camera loop hands
    over the newest frame and carries on; results arrive a frame or two late,
    which is precisely the gap a tracker is for.

    The MediaPipe detector is created and used entirely on the worker thread,
    since these task objects are not designed to be shared between threads.
    """

    def __init__(self, **options):
        self._options = options
        self._pending = None            # newest frame awaiting detection
        self._results: list[Detection] = []
        self._sequence = 0              # increments on every completed pass
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._thread = None
        self.latency_ms = 0.0

    def start(self) -> "AsyncDetector":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        detector = ObjectDetector(**self._options)
        try:
            while not self._stopped.is_set():
                if not self._wake.wait(timeout=0.1):
                    continue
                self._wake.clear()
                with self._lock:
                    frame = self._pending
                    self._pending = None
                if frame is None:
                    continue
                started = time.perf_counter()
                found = detector.process(frame)
                elapsed = (time.perf_counter() - started) * 1000
                with self._lock:
                    self._results = found
                    self._sequence += 1
                    self.latency_ms = elapsed
        finally:
            detector.close()

    def submit(self, frame) -> None:
        """Offer a frame. Replaces any frame not yet picked up."""
        with self._lock:
            self._pending = frame
        self._wake.set()

    def latest(self) -> tuple[list[Detection], int]:
        """Most recent detections and the pass number that produced them."""
        with self._lock:
            return list(self._results), self._sequence

    def stop(self) -> None:
        self._stopped.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False
