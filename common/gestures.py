"""Rule-based static hand-gesture classification.

Everything here is geometry on top of `Hand`: which fingers are extended, how
far apart two fingertips are. No training data -- that comes in project 6,
where the same landmarks feed a learned classifier instead.
"""

from __future__ import annotations

import numpy as np

from .hands import (
    Hand, INDEX_MCP, INDEX_PIP, INDEX_TIP, PINKY_TIP, THUMB_TIP, WRIST,
)

UNKNOWN = "unknown"


def _pattern(fingers: list[bool]) -> str:
    """Compact string like '01100' for [thumb, index, middle, ring, pinky]."""
    return "".join("1" if f else "0" for f in fingers)


#: finger pattern -> gesture name, for the unambiguous cases
_BY_PATTERN = {
    "00000": "fist",
    "11111": "open_palm",
    "01000": "point",
    "01100": "peace",
    "01110": "three",
    "01111": "four",
    "11100": "gun",
    "01001": "rock",
    "10001": "call_me",
    "11000": "L",
}


def index_reaches_forward(hand: Hand) -> bool:
    """True when the index finger is bent but still reaching away from the palm.

    This is what separates a pinch from a fist: both put the thumb tip against
    the index finger, but a fist curls the tip back toward the wrist while a
    pinch holds it out in front of the knuckles.
    """
    return hand.dist(WRIST, INDEX_TIP) > 1.05 * hand.dist(WRIST, INDEX_PIP)


def classify(hand: Hand) -> str:
    """Best-matching gesture name for a single hand."""
    fingers = hand.fingers_up()
    pattern = _pattern(fingers)

    # Pinch-based gestures first: the finger pattern alone can't tell an "ok"
    # sign from three raised fingers, but the thumb-index gap can.
    thumb_index = hand.pinch(INDEX_TIP)
    if thumb_index < 0.30:
        if all(fingers[2:]):
            return "ok"
        if not any(fingers[1:]) and index_reaches_forward(hand):
            return "pinch"

    if pattern == "10000":
        # Thumb alone: up or down depends on where the tip sits relative to
        # the wrist on screen (y grows downward).
        return "thumbs_up" if hand.pts[THUMB_TIP][1] < hand.pts[WRIST][1] else "thumbs_down"

    return _BY_PATTERN.get(pattern, UNKNOWN)


def pointing_direction(hand: Hand) -> str:
    """Cardinal direction the index finger points, for 'point' gestures."""
    v = hand.pts[INDEX_TIP] - hand.pts[INDEX_MCP]
    if np.linalg.norm(v) < 1e-3:
        return UNKNOWN
    angle = np.degrees(np.arctan2(-v[1], v[0])) % 360  # screen y is flipped
    if angle < 45 or angle >= 315:
        return "right"
    if angle < 135:
        return "up"
    if angle < 225:
        return "left"
    return "down"


def spread(hand: Hand) -> float:
    """Index-to-pinky fingertip spread in palm-widths -- a rough 'openness'."""
    return hand.dist(INDEX_TIP, PINKY_TIP)


def two_hand_distance(a: Hand, b: Hand) -> float:
    """Distance between two hands' index tips, normalized by mean palm size."""
    scale = (a.palm_size + b.palm_size) / 2 or 1.0
    return float(np.linalg.norm(a.pts[INDEX_TIP] - b.pts[INDEX_TIP])) / scale


PRETTY = {
    "fist": "Fist",
    "open_palm": "Open palm",
    "point": "Pointing",
    "peace": "Peace",
    "three": "Three",
    "four": "Four",
    "gun": "Gun",
    "rock": "Rock on",
    "call_me": "Call me",
    "L": "L sign",
    "ok": "OK sign",
    "pinch": "Pinch",
    "thumbs_up": "Thumbs up",
    "thumbs_down": "Thumbs down",
    UNKNOWN: "-",
}
