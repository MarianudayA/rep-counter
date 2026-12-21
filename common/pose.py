"""MediaPipe Pose Landmarker wrapper (Tasks API).

Gives back a `Pose` with 33 body landmarks in pixels, addressable by name, plus
the visibility scores -- which matter more than they do for hands, because half
the body is usually out of frame or behind something.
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

PoseLandmark = vision.PoseLandmark
POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS

NOSE = PoseLandmark.NOSE
LEFT_EAR, RIGHT_EAR = PoseLandmark.LEFT_EAR, PoseLandmark.RIGHT_EAR
LEFT_SHOULDER, RIGHT_SHOULDER = PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER
LEFT_ELBOW, RIGHT_ELBOW = PoseLandmark.LEFT_ELBOW, PoseLandmark.RIGHT_ELBOW
LEFT_WRIST, RIGHT_WRIST = PoseLandmark.LEFT_WRIST, PoseLandmark.RIGHT_WRIST
LEFT_HIP, RIGHT_HIP = PoseLandmark.LEFT_HIP, PoseLandmark.RIGHT_HIP
LEFT_KNEE, RIGHT_KNEE = PoseLandmark.LEFT_KNEE, PoseLandmark.RIGHT_KNEE
LEFT_ANKLE, RIGHT_ANKLE = PoseLandmark.LEFT_ANKLE, PoseLandmark.RIGHT_ANKLE

# Landmarks below the hips are usually cropped out at a desk; drawing them
# anyway just adds flickering legs to the overlay.
UPPER_BODY = frozenset({
    NOSE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP,
})

MIN_VISIBILITY = 0.5


@dataclass
class Pose:
    """One detected body.

    `pts` is (33, 2) in pixels, `vis` is (33,) visibility in 0..1, and `world`
    is (33, 3) in metres centred on the hips -- the only one of the three whose
    distances mean anything physical.
    """

    pts: np.ndarray
    vis: np.ndarray
    norm: np.ndarray
    world: np.ndarray = field(default=None, repr=False)

    def p(self, idx: int) -> np.ndarray:
        return self.pts[idx]

    def visible(self, *idxs: int, threshold: float = MIN_VISIBILITY) -> bool:
        """True when every requested landmark is confidently in frame."""
        return all(self.vis[i] >= threshold for i in idxs)

    def mid(self, a: int, b: int) -> np.ndarray:
        return (self.pts[a] + self.pts[b]) / 2.0

    @property
    def shoulder_mid(self) -> np.ndarray:
        return self.mid(LEFT_SHOULDER, RIGHT_SHOULDER)

    @property
    def hip_mid(self) -> np.ndarray:
        return self.mid(LEFT_HIP, RIGHT_HIP)

    @property
    def torso_height(self) -> float:
        """Shoulder-to-hip distance in pixels -- the body's scale reference."""
        return float(np.linalg.norm(self.shoulder_mid - self.hip_mid)) or 1.0

    @property
    def shoulder_width(self) -> float:
        return float(np.linalg.norm(self.pts[LEFT_SHOULDER] - self.pts[RIGHT_SHOULDER]))

    def bbox(self, idxs=None, pad: int = 0) -> tuple[int, int, int, int]:
        pts = self.pts if idxs is None else self.pts[list(idxs)]
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)


class PoseTracker:
    """Reusable front end for the MediaPipe Pose Landmarker in VIDEO mode."""

    def __init__(self, model: str = "pose_landmarker_lite.task",
                 detection_conf: float = 0.6, presence_conf: float = 0.6,
                 tracking_conf: float = 0.6):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=detection_conf,
            min_pose_presence_confidence=presence_conf,
            min_tracking_confidence=tracking_conf,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def _timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr) -> Pose | None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms())
        if not result.pose_landmarks:
            return None

        lms = result.pose_landmarks[0]
        norm = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
        vis = np.array([getattr(lm, "visibility", 1.0) or 0.0 for lm in lms], dtype=np.float32)
        pts = np.stack([norm[:, 0] * w, norm[:, 1] * h], axis=1).astype(np.float32)
        world = None
        if result.pose_world_landmarks:
            world = np.array([[lm.x, lm.y, lm.z]
                              for lm in result.pose_world_landmarks[0]], dtype=np.float32)
        return Pose(pts=pts, vis=vis, norm=norm, world=world)

    def draw(self, frame, pose: Pose, color=(90, 220, 120),
             upper_body_only: bool = False) -> None:
        visible = pose.vis >= MIN_VISIBILITY
        if upper_body_only:
            visible = visible & np.array([i in UPPER_BODY for i in range(len(pose.pts))])
        draw_connections(frame, pose.pts, POSE_CONNECTIONS, (200, 200, 200), 2,
                         visible=visible)
        draw_points(frame, pose.pts, color, 4, visible=visible)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
