"""MediaPipe Face Landmarker wrapper (Tasks API).

478 points is far more than any of these projects need, so this module exposes
the handful of measurements that matter and keeps the rest available as raw
coordinates.

The two workhorses are ratios rather than distances. Eye aspect ratio is the
eye's height divided by its width, so it means the same thing whether the face
is close to the camera or across the room -- which a raw eyelid gap does not.
Mouth aspect ratio works the same way.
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
from .draw import polyline
from .models import model_path

FACE_OVAL = vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL
LEFT_EYE_CONNECTIONS = vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE
RIGHT_EYE_CONNECTIONS = vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE
LIPS_CONNECTIONS = vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS

# Six points per eye, in the order the eye-aspect-ratio formula expects:
# outer corner, two upper lid points, inner corner, two lower lid points.
# "Left"/"Right" are the subject's own left and right.
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)

UPPER_LIP, LOWER_LIP = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10
LEFT_IRIS, RIGHT_IRIS = 473, 468


def _ratio(pts, idxs) -> float:
    """Eye aspect ratio: mean lid separation divided by eye width."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idxs)
    width = float(np.linalg.norm(p1 - p4))
    if width < 1e-6:
        return 0.0
    height = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
    return height / (2.0 * width)


@dataclass
class Face:
    """One detected face."""

    pts: np.ndarray                 # (478, 2) pixels
    norm: np.ndarray                # (478, 3) normalized
    matrix: np.ndarray = field(default=None, repr=False)   # 4x4 head pose
    blendshapes: dict = field(default_factory=dict, repr=False)

    def p(self, idx: int) -> np.ndarray:
        return self.pts[idx]

    @property
    def height(self) -> float:
        """Forehead-to-chin distance in pixels -- the face's scale reference."""
        return float(np.linalg.norm(self.pts[FOREHEAD] - self.pts[CHIN])) or 1.0

    @property
    def center(self) -> np.ndarray:
        return self.pts.mean(axis=0)

    def eye_aspect_ratio(self, side: str = "both") -> float:
        """Roughly 0.3 with the eye open, near 0.1 when shut."""
        if side == "left":
            return _ratio(self.pts, LEFT_EYE)
        if side == "right":
            return _ratio(self.pts, RIGHT_EYE)
        return (_ratio(self.pts, LEFT_EYE) + _ratio(self.pts, RIGHT_EYE)) / 2.0

    @property
    def mouth_aspect_ratio(self) -> float:
        """Lip separation over mouth width: about 0.05 closed, over 0.6 mid-yawn."""
        width = float(np.linalg.norm(self.pts[MOUTH_LEFT] - self.pts[MOUTH_RIGHT]))
        if width < 1e-6:
            return 0.0
        return float(np.linalg.norm(self.pts[UPPER_LIP] - self.pts[LOWER_LIP])) / width

    def head_angles(self) -> tuple[float, float, float]:
        """Pitch, yaw, roll in degrees from the head pose matrix.

        Absolute values depend on where the camera sits, so treat these as a
        signal to compare against a calibrated baseline, not as truth.
        """
        if self.matrix is None:
            return 0.0, 0.0, 0.0
        r = np.asarray(self.matrix)[:3, :3]
        sy = float(np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2))
        if sy > 1e-6:
            pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
            yaw = np.degrees(np.arctan2(-r[2, 0], sy))
            roll = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
        else:                      # gimbal lock, roll is undetermined
            pitch = np.degrees(np.arctan2(-r[1, 2], r[1, 1]))
            yaw = np.degrees(np.arctan2(-r[2, 0], sy))
            roll = 0.0
        return float(pitch), float(yaw), float(roll)

    def bbox(self, pad: int = 0) -> tuple[int, int, int, int]:
        x0, y0 = self.pts.min(axis=0)
        x1, y1 = self.pts.max(axis=0)
        return int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)


class FaceTracker:
    """Reusable front end for the MediaPipe Face Landmarker in VIDEO mode."""

    def __init__(self, max_faces: int = 1, detection_conf: float = 0.5,
                 presence_conf: float = 0.5, tracking_conf: float = 0.5,
                 blendshapes: bool = False, head_pose: bool = True):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=detection_conf,
            min_face_presence_confidence=presence_conf,
            min_tracking_confidence=tracking_conf,
            output_face_blendshapes=blendshapes,
            output_facial_transformation_matrixes=head_pose,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def _timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr) -> Face | None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms())
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        norm = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
        pts = np.stack([norm[:, 0] * w, norm[:, 1] * h], axis=1).astype(np.float32)

        matrix = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)

        shapes = {}
        if result.face_blendshapes:
            shapes = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}

        return Face(pts=pts, norm=norm, matrix=matrix, blendshapes=shapes)

    def draw(self, frame, face: Face, color=(90, 220, 120), outline=True) -> None:
        """Eyes and lips always; the face oval only when asked."""
        if outline:
            draw_connections(frame, face.pts, FACE_OVAL, (70, 70, 70), 1)
        draw_connections(frame, face.pts, LEFT_EYE_CONNECTIONS, color, 1)
        draw_connections(frame, face.pts, RIGHT_EYE_CONNECTIONS, color, 1)
        draw_connections(frame, face.pts, LIPS_CONNECTIONS, (200, 200, 200), 1)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
