"""Vectorised colour conversion.

`colorsys` converts one colour at a time, which is fine for a HUD label and
hopeless for thirty thousand particles that each want their own hue. This is
the same HSV-to-RGB maths done across whole arrays.
"""

from __future__ import annotations

import numpy as np


def hsv_to_bgr(hue, saturation=1.0, value=1.0) -> np.ndarray:
    """(N,) hues in 0..1 -> (N, 3) BGR floats in 0..1, OpenCV's channel order."""
    h = np.asarray(hue, dtype=np.float32) % 1.0
    s = np.broadcast_to(np.asarray(saturation, dtype=np.float32), h.shape)
    v = np.broadcast_to(np.asarray(value, dtype=np.float32), h.shape)

    sector = np.floor(h * 6.0)
    offset = h * 6.0 - sector
    p = v * (1.0 - s)
    q = v * (1.0 - s * offset)
    t = v * (1.0 - s * (1.0 - offset))

    index = sector.astype(np.int32) % 6
    r = np.select([index == 0, index == 1, index == 2, index == 3, index == 4],
                  [v, q, p, p, t], default=v)
    g = np.select([index == 0, index == 1, index == 2, index == 3, index == 4],
                  [t, v, v, q, p], default=p)
    b = np.select([index == 0, index == 1, index == 2, index == 3, index == 4],
                  [p, p, t, v, v], default=q)
    return np.stack([b, g, r], axis=-1).astype(np.float32)


def ramp(values, low_hue: float, high_hue: float, saturation=0.9,
         value=1.0) -> np.ndarray:
    """Map values already normalised to 0..1 onto a hue range."""
    v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    return hsv_to_bgr(low_hue + (high_hue - low_hue) * v, saturation, value)
