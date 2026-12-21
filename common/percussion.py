"""Drum synthesis, and a mixer to fire the results.

A drum is not a held note, so the voice model from `audio.py` is the wrong
shape for it. Each sound here is generated once, into a short buffer, and then
played by advancing a read position -- a sampler whose samples happen to be
made of maths rather than recordings. That is both simpler and cheaper than
synthesising percussion sample by sample, and it is how most drum machines
work.

What makes each drum recognisable is mostly its envelope and its pitch
movement, not its waveform:

* a kick is a sine whose pitch falls from a click to a thud in 40 ms;
* a snare is noise and a tuned tone decaying together;
* a hi-hat is noise with the low end removed and almost no decay time;
* a cymbal is the same noise given a long tail.
"""

from __future__ import annotations

import queue
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 44100

KICK, SNARE, HAT, OPEN_HAT, TOM_LOW, TOM_HIGH, CRASH, RIDE = (
    "kick", "snare", "hat", "open_hat", "tom_low", "tom_high", "crash", "ride")

KIT_ORDER = (KICK, SNARE, HAT, OPEN_HAT, TOM_LOW, TOM_HIGH, CRASH, RIDE)


def _time(seconds: float, sample_rate: int) -> np.ndarray:
    return np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate


def _normalise(signal: np.ndarray, peak: float = 0.9) -> np.ndarray:
    highest = float(np.abs(signal).max())
    if highest < 1e-9:
        return signal.astype(np.float32)
    return (signal * (peak / highest)).astype(np.float32)


def _fade_tail(signal: np.ndarray, samples: int = 256) -> np.ndarray:
    """Taper the very end, so a cut-off buffer cannot click."""
    if len(signal) <= samples:
        return signal
    signal = signal.copy()
    signal[-samples:] *= np.linspace(1.0, 0.0, samples, dtype=np.float32)
    return signal


def _highpass(signal: np.ndarray, amount: float = 0.92) -> np.ndarray:
    """A one-pole high pass. Enough to turn white noise into a hi-hat."""
    out = np.empty_like(signal)
    previous_in = 0.0
    previous_out = 0.0
    # Vectorising this needs a filter library; the buffers are short and it
    # runs once at startup, so the plain loop is not worth removing.
    for index, sample in enumerate(signal):
        previous_out = amount * (previous_out + sample - previous_in)
        previous_in = sample
        out[index] = previous_out
    return out


def kick(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    t = _time(0.55, sample_rate)
    # The pitch sweep is the whole sound: 120 Hz down to 45 Hz in a few tens
    # of milliseconds is what the ear reads as "kick" rather than "low beep".
    frequency = 45.0 + 78.0 * np.exp(-t * 34.0)
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    body = np.sin(phase) * np.exp(-t * 7.5)
    # The attack transient has to be an actual oscillation. A bare decaying
    # exponential is a DC offset: it thumps the speaker cone without being a
    # sound, and it drags the whole buffer off centre.
    click = np.sin(2 * np.pi * 1750.0 * t) * np.exp(-t * 380.0) * 0.30
    return _fade_tail(_normalise(body + click))


def snare(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    t = _time(0.35, sample_rate)
    rng = np.random.default_rng(7)
    rattle = _highpass(rng.normal(0, 1, len(t)).astype(np.float32), 0.75)
    tone = 0.6 * np.sin(2 * np.pi * 185 * t) + 0.3 * np.sin(2 * np.pi * 330 * t)
    signal = rattle * np.exp(-t * 24.0) * 0.8 + tone * np.exp(-t * 32.0) * 0.6
    return _fade_tail(_normalise(signal))


def hat(sample_rate: int = SAMPLE_RATE, open_hat: bool = False) -> np.ndarray:
    t = _time(0.45 if open_hat else 0.11, sample_rate)
    rng = np.random.default_rng(11)
    noise = _highpass(rng.normal(0, 1, len(t)).astype(np.float32), 0.96)
    decay = 7.0 if open_hat else 55.0
    return _fade_tail(_normalise(noise * np.exp(-t * decay)), 128)


def tom(sample_rate: int = SAMPLE_RATE, base: float = 110.0) -> np.ndarray:
    t = _time(0.5, sample_rate)
    frequency = base + base * 1.1 * np.exp(-t * 18.0)
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    rng = np.random.default_rng(3)
    skin = rng.normal(0, 1, len(t)).astype(np.float32) * np.exp(-t * 90.0) * 0.15
    return _fade_tail(_normalise(np.sin(phase) * np.exp(-t * 9.0) + skin))


def cymbal(sample_rate: int = SAMPLE_RATE, decay: float = 2.4,
           seconds: float = 1.6) -> np.ndarray:
    t = _time(seconds, sample_rate)
    rng = np.random.default_rng(19)
    noise = _highpass(rng.normal(0, 1, len(t)).astype(np.float32), 0.97)
    # A little inharmonic ring on top keeps it from sounding like plain hiss.
    shimmer = sum(np.sin(2 * np.pi * f * t) for f in (3150, 4780, 6320)) / 3.0
    signal = (noise * 0.85 + shimmer * 0.15) * np.exp(-t * decay)
    return _fade_tail(_normalise(signal))


def build_kit(sample_rate: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Every drum, rendered once at startup."""
    return {
        KICK: kick(sample_rate),
        SNARE: snare(sample_rate),
        HAT: hat(sample_rate, open_hat=False),
        OPEN_HAT: hat(sample_rate, open_hat=True),
        TOM_LOW: tom(sample_rate, base=98.0),
        TOM_HIGH: tom(sample_rate, base=165.0),
        CRASH: cymbal(sample_rate, decay=2.2, seconds=1.8),
        RIDE: cymbal(sample_rate, decay=1.1, seconds=2.2),
    }


@dataclass
class Playhead:
    """One drum currently sounding."""

    buffer: np.ndarray
    position: int = 0
    gain: float = 1.0

    @property
    def finished(self) -> bool:
        return self.position >= len(self.buffer)


class DrumEngine:
    """Mixes triggered drums. Same interface as `SynthCore`, so `Synth` takes it."""

    MAX_PLAYING = 16

    def __init__(self, sample_rate: int = SAMPLE_RATE, gain: float = 0.55):
        self.sample_rate = sample_rate
        self.gain = gain
        self.sounds = build_kit(sample_rate)
        self.playing: list[Playhead] = []
        self._events: queue.SimpleQueue = queue.SimpleQueue()
        self.triggered: dict[str, int] = {}

    # -- control (video thread) ------------------------------------------
    def trigger(self, name: str, velocity: float = 1.0) -> None:
        self._events.put((name, float(np.clip(velocity, 0.05, 1.0))))

    def all_off(self) -> None:
        self._events.put(("__all_off__", 0.0))

    @property
    def sounding(self) -> int:
        return len(self.playing)

    # -- audio thread ------------------------------------------------------
    def _drain(self) -> None:
        while True:
            try:
                name, velocity = self._events.get_nowait()
            except queue.Empty:
                return
            if name == "__all_off__":
                self.playing.clear()
                continue
            buffer = self.sounds.get(name)
            if buffer is None:
                continue
            # A drum retriggered before it finished starts again alongside
            # itself; that overlap is what fast hi-hat work sounds like.
            if len(self.playing) >= self.MAX_PLAYING:
                self.playing.pop(0)
            self.playing.append(Playhead(buffer=buffer, gain=velocity))
            self.triggered[name] = self.triggered.get(name, 0) + 1

    def render(self, frames: int) -> np.ndarray:
        self._drain()
        out = np.zeros(frames, dtype=np.float32)

        for head in self.playing:
            chunk = head.buffer[head.position:head.position + frames]
            if chunk.size:
                out[:chunk.size] += chunk * head.gain
            head.position += frames

        self.playing = [h for h in self.playing if not h.finished]
        return np.tanh(out * self.gain).astype(np.float32)

    def render_seconds(self, seconds: float, block: int = 256) -> np.ndarray:
        blocks = max(1, int(seconds * self.sample_rate / block))
        return np.concatenate([self.render(block) for _ in range(blocks)])
