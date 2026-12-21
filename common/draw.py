"""Landmark drawing shared by the hand, pose and face projects."""

from __future__ import annotations

import cv2
import numpy as np


def connections(frame, pts, conns, color=(200, 200, 200), thickness=2, visible=None):
    """Draw a skeleton: `conns` is a list of objects with .start/.end indices."""
    for c in conns:
        a, b = int(c.start), int(c.end)
        if a >= len(pts) or b >= len(pts):
            continue
        if visible is not None and (not visible[a] or not visible[b]):
            continue
        cv2.line(frame, tuple(np.int32(pts[a])), tuple(np.int32(pts[b])),
                 color, thickness, cv2.LINE_AA)


def points(frame, pts, color=(90, 220, 120), radius=3, idxs=None, visible=None):
    for i, p in enumerate(pts):
        if idxs is not None and i not in idxs:
            continue
        if visible is not None and not visible[i]:
            continue
        cv2.circle(frame, (int(p[0]), int(p[1])), radius, color, -1, cv2.LINE_AA)


def polyline(frame, pts, idxs, color=(200, 200, 200), thickness=1, closed=True):
    poly = np.int32([pts[i] for i in idxs]).reshape(-1, 1, 2)
    cv2.polylines(frame, [poly], closed, color, thickness, cv2.LINE_AA)
