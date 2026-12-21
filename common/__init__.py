"""Shared building blocks for the cv-lab projects."""

from .camera import CameraStream, open_capture
from .filters import EMA, Debounce, OneEuro, Schmitt
from .hud import FpsMeter

__all__ = [
    "CameraStream", "open_capture",
    "EMA", "OneEuro", "Debounce", "Schmitt",
    "FpsMeter",
]
