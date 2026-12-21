"""Small drawing helpers shared by every project's on-screen display."""

from __future__ import annotations

import time
from collections import deque

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR, because OpenCV.
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
GREEN = (90, 220, 120)
AMBER = (60, 190, 250)
RED = (70, 70, 240)
BLUE = (240, 170, 70)


class FpsMeter:
    """Rolling-average frames per second."""

    def __init__(self, window: int = 30):
        self._stamps = deque(maxlen=window)

    def tick(self) -> float:
        self._stamps.append(time.perf_counter())
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0


def text(img, s, org, scale=0.6, color=WHITE, thickness=1, shadow=True):
    """Draw text with a dark outline so it stays readable over any background."""
    x, y = int(org[0]), int(org[1])
    if shadow:
        # Same thickness, offset copies: OpenCV 5's fonts widen with thickness, so a
        # thicker shadow drifts out from under the text.
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (2, 2)):
            cv2.putText(img, s, (x + dx, y + dy), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def panel(img, x, y, w, h, alpha=0.45, color=(0, 0, 0)):
    """Translucent rounded-ish backdrop for a block of text."""
    x, y = max(0, int(x)), max(0, int(y))
    x2, y2 = min(img.shape[1], int(x + w)), min(img.shape[0], int(y + h))
    if x2 <= x or y2 <= y:
        return
    roi = img[y:y2, x:x2]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def lines(img, items, x=12, y=28, scale=0.6, line_h=24, color=WHITE, pad=8):
    """Draw a stack of text lines on a translucent panel."""
    if not items:
        return
    widths = [cv2.getTextSize(s, FONT, scale, 1)[0][0] for s in items]
    panel(img, x - pad, y - int(20 * scale / 0.6) - pad,
          max(widths) + pad * 2, line_h * len(items) + pad * 2)
    for i, s in enumerate(items):
        text(img, s, (x, y + i * line_h), scale, color)


def status_bar(img, fps, extra=""):
    h, w = img.shape[:2]
    panel(img, 0, h - 36, w, 36, alpha=0.7)
    text(img, f"{fps:5.1f} FPS", (12, h - 12), 0.62, GREY)
    if extra:
        text(img, extra, (124, h - 12), 0.62, WHITE)
    hint = "q / ESC quit"
    tw = cv2.getTextSize(hint, FONT, 0.62, 1)[0][0]
    text(img, hint, (w - tw - 12, h - 12), 0.62, WHITE)


def bar(img, x, y, w, h, value, color=GREEN, bg=(60, 60, 60), border=WHITE):
    """Horizontal progress bar; value in 0..1."""
    value = max(0.0, min(1.0, float(value)))
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), bg, -1)
    cv2.rectangle(img, (int(x), int(y)), (int(x + w * value), int(y + h)), color, -1)
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), border, 1)


def save_shot(path, img) -> str:
    """Write one fully composed frame — overlay and all — to `path`.

    This is what `--shot` calls. It takes the frame at the point the project
    would have handed it to cv2.imshow, so a screenshot shows the real
    interface rather than the bare render underneath it.
    """
    from pathlib import Path

    p = Path(path)
    if p.parent != Path(""):
        p.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV raises for an extension it has no writer for and returns False for
    # an unwritable path; both should reach the caller as one clear error.
    try:
        ok = cv2.imwrite(str(p), img)
    except cv2.error as exc:
        raise OSError(f"could not write {p} — unknown image extension") from exc
    if not ok:
        raise OSError(f"could not write {p}")
    print(f"shot -> {p}")
    return str(p)
