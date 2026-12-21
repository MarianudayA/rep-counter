"""Signal smoothing for jittery landmark coordinates."""

from __future__ import annotations

import math


class EMA:
    """Exponential moving average. alpha near 1 = responsive, near 0 = smooth."""

    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self.value = None

    def __call__(self, x):
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


class OneEuro:
    """One Euro filter: smooths slow movement hard, fast movement lightly.

    Better than a plain EMA for cursor control -- it kills jitter when the hand
    is still without adding lag when the hand darts across the frame.
    """

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.0,
                 beta: float = 0.007, d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, freq: float | None = None) -> float:
        if freq and freq > 0:
            self.freq = freq
        if self._x_prev is None:
            self._x_prev = x
            return x
        dx = (x - self._x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * x + (1 - a) * self._x_prev
        self._x_prev, self._dx_prev = x_hat, dx_hat
        return x_hat

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0


class Debounce:
    """Emits a value only after it has been stable for N consecutive frames."""

    def __init__(self, frames: int = 4):
        self.frames = frames
        self._candidate = None
        self._count = 0
        self.value = None

    def __call__(self, x):
        if x == self._candidate:
            self._count += 1
        else:
            self._candidate = x
            self._count = 1
        if self._count >= self.frames:
            self.value = x
        return self.value


class Schmitt:
    """Hysteresis switch: turns on below `low`, off above `high`.

    A single threshold makes a signal hovering near it flicker on and off every
    frame -- twenty clicks from one pinch. Two thresholds with a gap between
    them mean the signal has to genuinely cross back before the state changes.
    """

    def __init__(self, low: float, high: float, initial: bool = False):
        if low >= high:
            raise ValueError(f"low ({low}) must be below high ({high})")
        self.low = low
        self.high = high
        self.state = initial
        self.rose = False   # turned on this call
        self.fell = False   # turned off this call

    def __call__(self, value: float) -> bool:
        previous = self.state
        if self.state and value > self.high:
            self.state = False
        elif not self.state and value < self.low:
            self.state = True
        self.rose = self.state and not previous
        self.fell = previous and not self.state
        return self.state

    def reset(self, state: bool = False):
        self.state = state
        self.rose = self.fell = False
