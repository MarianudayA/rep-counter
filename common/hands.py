"""MediaPipe Hand Landmarker wrapper (Tasks API).

Turns the raw landmark lists into a small `Hand` object with pixel coordinates
and the geometric questions we keep asking: which fingers are extended, how big
is the palm, are two fingertips pinched together.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from .draw import connections as draw_connections
from .draw import points as draw_points
from .models import model_path

HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
PIPS = (THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)
MCPS = (THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class Hand:
    """One detected hand.

    `pts` is (21, 2) in pixels; `norm` is (21, 3) in MediaPipe's normalized
    space; `world` is (21, 3) in metres, roughly centred on the hand.
    """

    label: str          # "Left" or "Right", from the user's point of view
    score: float
    pts: np.ndarray
    norm: np.ndarray
    world: np.ndarray = field(default=None, repr=False)

    def p(self, idx: int) -> np.ndarray:
        return self.pts[idx]

    @property
    def palm_size(self) -> float:
        """Wrist-to-middle-knuckle distance in pixels -- our scale reference.

        Every threshold below is a fraction of this, so gestures behave the
        same whether the hand is near the camera or far from it.
        """
        return float(np.linalg.norm(self.pts[MIDDLE_MCP] - self.pts[WRIST])) or 1.0

    @property
    def center(self) -> np.ndarray:
        return self.pts[[WRIST, INDEX_MCP, PINKY_MCP]].mean(axis=0)

    @property
    def up_axis(self) -> np.ndarray:
        """Unit vector pointing from the wrist toward the knuckles."""
        v = self.pts[MIDDLE_MCP] - self.pts[WRIST]
        n = float(np.linalg.norm(v))
        return v / n if n else np.array([0.0, -1.0], dtype=np.float32)

    def fingers_up(self) -> list[bool]:
        """[thumb, index, middle, ring, pinky] extended flags.

        Fingers are tested along the palm's own axis rather than screen-up, so
        a tilted or upside-down hand still reads correctly.
        """
        axis = self.up_axis
        out: list[bool] = []

        # The thumb folds sideways, not along the palm axis, so measure how far
        # the tip sits from the pinky knuckle compared with the IP joint.
        ref = self.pts[PINKY_MCP]
        d_tip = float(np.linalg.norm(self.pts[THUMB_TIP] - ref))
        d_ip = float(np.linalg.norm(self.pts[THUMB_IP] - ref))
        out.append(d_tip > d_ip * 1.08)

        for tip, pip in zip(TIPS[1:], PIPS[1:]):
            reach = float(np.dot(self.pts[tip] - self.pts[pip], axis))
            out.append(reach > 0.12 * self.palm_size)
        return out

    def dist(self, a: int, b: int) -> float:
        """Distance between two landmarks, in palm-widths."""
        return float(np.linalg.norm(self.pts[a] - self.pts[b])) / self.palm_size

    def pinch(self, finger_tip: int = INDEX_TIP) -> float:
        """Thumb-to-fingertip distance in palm-widths (~0.25 = touching)."""
        return self.dist(THUMB_TIP, finger_tip)

    def is_pinching(self, finger_tip: int = INDEX_TIP, threshold: float = 0.32) -> bool:
        return self.pinch(finger_tip) < threshold

    def bbox(self, pad: int = 0) -> tuple[int, int, int, int]:
        x0, y0 = self.pts.min(axis=0)
        x1, y1 = self.pts.max(axis=0)
        return int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)


class HandTracker:
    """Reusable front end for the MediaPipe Hand Landmarker in VIDEO mode."""

    def __init__(self, max_hands: int = 2, detection_conf: float = 0.6,
                 presence_conf: float = 0.5, tracking_conf: float = 0.5):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=tracking_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def _timestamp_ms(self) -> int:
        # VIDEO mode requires strictly increasing timestamps.
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr) -> list[Hand]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms())

        hands: list[Hand] = []
        for i, lms in enumerate(result.hand_landmarks or []):
            norm = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            pts = np.stack([norm[:, 0] * w, norm[:, 1] * h], axis=1).astype(np.float32)
            label, score = "Right", 1.0
            if result.handedness and i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                label, score = cat.category_name, float(cat.score)
            world = None
            if result.hand_world_landmarks and i < len(result.hand_world_landmarks):
                world = np.array([[lm.x, lm.y, lm.z]
                                  for lm in result.hand_world_landmarks[i]], dtype=np.float32)
            hands.append(Hand(label=label, score=score, pts=pts, norm=norm, world=world))
        return hands

    def draw(self, frame, hand: Hand, color=(90, 220, 120)) -> None:
        draw_connections(frame, hand.pts, HAND_CONNECTIONS, (200, 200, 200), 2)
        draw_points(frame, hand.pts, color, 3)
        draw_points(frame, hand.pts, (255, 255, 255), 5, idxs=set(TIPS))

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
