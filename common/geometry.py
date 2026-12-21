"""Angle and distance helpers for landmark geometry.

Everything takes plain (x, y) pairs and works in image coordinates, where y
grows downward -- the functions below flip that internally so "up" means up.
"""

from __future__ import annotations

import numpy as np

UP = np.array([0.0, -1.0])


def _vec(a, b) -> np.ndarray:
    return np.array([b[0] - a[0], b[1] - a[1]], dtype=np.float64)


def distance(a, b) -> float:
    return float(np.hypot(b[0] - a[0], b[1] - a[1]))


def midpoint(a, b) -> np.ndarray:
    return np.array([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0])


def joint_angle(a, b, c) -> float:
    """Interior angle at `b` in the chain a-b-c, in degrees (0..180).

    This is the shape of a joint: 180 is a straight limb, 30 is deeply bent.
    """
    ba, bc = _vec(b, a), _vec(b, c)
    na, nc = np.linalg.norm(ba), np.linalg.norm(bc)
    if na < 1e-9 or nc < 1e-9:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def inclination(a, b) -> float:
    """How far the segment a->b leans away from vertical, in degrees (0..180).

    0 means b sits straight above a. Used for posture: the head should be
    above the shoulder, the shoulder above the hip.
    """
    v = _vec(a, b)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return 0.0
    cosine = float(np.clip(np.dot(v, UP) / n, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def tilt(a, b) -> float:
    """Signed angle of a->b away from horizontal, in degrees (-90..90).

    Positive means b is higher on screen than a -- so for shoulders, a level
    pair reads 0 and one raised shoulder reads a few degrees either way.
    """
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return 0.0
    return float(np.degrees(np.arctan2(-dy, dx)))


def signed_tilt_magnitude(a, b) -> float:
    """`tilt` folded to 0..90, ignoring which way round the pair was given."""
    t = abs(tilt(a, b))
    return t if t <= 90 else 180 - t
