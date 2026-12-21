"""A small real-time synthesiser.

Split in two on purpose. `SynthCore` is pure numpy: give it a block size and it
returns that many samples of audio. `Synth` wraps it in a sounddevice output
stream. Everything interesting -- envelopes, voice stealing, waveforms -- lives
in the half with no hardware in it, so it can be tested, and rendered to a WAV
file, without a sound card being involved.

Two rules shape the design:

**Never block the audio callback.** It runs on a real-time thread every few
milliseconds; if it waits on a lock held by the video loop, the sound drops
out. Note events are pushed onto a queue and drained at the top of each block
instead.

**Never jump the amplitude.** A note that switches on instantly produces a
click, because a step in a waveform is a burst of every frequency at once. Each
voice ramps through an attack-decay-sustain-release envelope, and the ramp is
what makes it sound like an instrument rather than a fault.
"""

from __future__ import annotations

import math
import queue
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
BLOCK_SIZE = 256            # about 5.8 ms of audio per callback

SINE, SAW, SQUARE, TRIANGLE, SOFT = "sine", "saw", "square", "triangle", "soft"
WAVEFORMS = (SINE, SAW, SQUARE, TRIANGLE, SOFT)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_to_frequency(note: float) -> float:
    """MIDI note number to hertz. 69 is A440, and every 12 steps doubles it."""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def note_name(note: int) -> str:
    return f"{NOTE_NAMES[int(note) % 12]}{int(note) // 12 - 1}"


def is_black_key(note: int) -> bool:
    return int(note) % 12 in (1, 3, 6, 8, 10)


@dataclass
class Envelope:
    """Attack, decay, sustain, release -- in seconds, except sustain."""

    attack: float = 0.006
    decay: float = 0.12
    sustain: float = 0.65
    release: float = 0.35


@dataclass
class Voice:
    """One sounding note."""

    note: int = -1
    frequency: float = 0.0
    velocity: float = 1.0
    phase: float = 0.0
    level: float = 0.0          # current envelope level
    stage: str = "off"          # attack, decay, sustain, release, off
    held: bool = False
    age: int = 0                # blocks since the note started

    @property
    def busy(self) -> bool:
        return self.stage != "off"


class SynthCore:
    """Polyphonic synthesis, sample-accurate enough and free of hardware."""

    def __init__(self, voices: int = 12, sample_rate: int = SAMPLE_RATE,
                 waveform: str = SOFT, envelope: Envelope | None = None,
                 gain: float = 0.22):
        self.sample_rate = sample_rate
        self.waveform = waveform
        self.envelope = envelope or Envelope()
        self.gain = gain
        self.voices = [Voice() for _ in range(voices)]
        self._events: queue.SimpleQueue = queue.SimpleQueue()
        self.blocks_rendered = 0

    # -- control (called from the video thread) --------------------------
    def note_on(self, note: int, velocity: float = 1.0) -> None:
        self._events.put(("on", int(note), float(np.clip(velocity, 0.05, 1.0))))

    def note_off(self, note: int) -> None:
        self._events.put(("off", int(note), 0.0))

    def all_off(self) -> None:
        self._events.put(("all_off", -1, 0.0))

    @property
    def active_notes(self) -> list[int]:
        return sorted(v.note for v in self.voices if v.held)

    @property
    def sounding(self) -> int:
        return sum(1 for v in self.voices if v.busy)

    # -- event handling (audio thread) -----------------------------------
    def _drain_events(self) -> None:
        while True:
            try:
                kind, note, velocity = self._events.get_nowait()
            except queue.Empty:
                return
            if kind == "on":
                self._start(note, velocity)
            elif kind == "off":
                self._stop(note)
            elif kind == "all_off":
                for voice in self.voices:
                    voice.held = False
                    if voice.busy:
                        voice.stage = "release"

    def _start(self, note: int, velocity: float) -> None:
        # Retrigger the same note rather than stacking a second voice on it.
        for voice in self.voices:
            if voice.note == note and voice.busy:
                voice.stage = "attack"
                voice.held = True
                voice.velocity = velocity
                voice.age = 0
                return

        voice = self._free_voice()
        voice.note = note
        voice.frequency = midi_to_frequency(note)
        voice.velocity = velocity
        voice.stage = "attack"
        voice.held = True
        voice.age = 0
        # Phase is deliberately not reset: a voice reused mid-cycle would jump
        # from wherever it was to zero, which is an audible click.

    def _free_voice(self) -> Voice:
        for voice in self.voices:
            if not voice.busy:
                return voice
        # All busy: steal the quietest, which is the least missed.
        releasing = [v for v in self.voices if not v.held]
        pool = releasing or self.voices
        return min(pool, key=lambda v: v.level)

    def _stop(self, note: int) -> None:
        for voice in self.voices:
            if voice.note == note and voice.held:
                voice.held = False
                voice.stage = "release"

    # -- synthesis --------------------------------------------------------
    def _wave(self, phase: np.ndarray) -> np.ndarray:
        if self.waveform == SINE:
            return np.sin(phase)
        if self.waveform == SAW:
            return 2.0 * (np.mod(phase, 2 * np.pi) / (2 * np.pi)) - 1.0
        if self.waveform == SQUARE:
            return np.sign(np.sin(phase))
        if self.waveform == TRIANGLE:
            return 2.0 / np.pi * np.arcsin(np.sin(phase))
        # "soft": a sine with a touch of third harmonic reads as warmer than a
        # pure tone without being as harsh as a saw.
        return 0.82 * np.sin(phase) + 0.18 * np.sin(3.0 * phase)

    def _envelope_block(self, voice: Voice, frames: int) -> np.ndarray:
        """Per-sample envelope for one voice, advancing its stage."""
        env = self.envelope
        rate = 1.0 / self.sample_rate
        levels = np.empty(frames, dtype=np.float32)

        level = voice.level
        stage = voice.stage
        index = 0
        while index < frames:
            if stage == "attack":
                step = rate / max(env.attack, 1e-5)
                target, next_stage = 1.0, "decay"
            elif stage == "decay":
                step = -rate / max(env.decay, 1e-5) * (1.0 - env.sustain)
                target, next_stage = env.sustain, "sustain"
            elif stage == "sustain":
                levels[index:] = level
                index = frames
                break
            elif stage == "release":
                step = -rate / max(env.release, 1e-5)
                target, next_stage = 0.0, "off"
            else:                                   # off
                levels[index:] = 0.0
                index = frames
                break

            remaining = frames - index
            if step == 0:
                span = remaining
            else:
                span = int(min(remaining, max(1, math.ceil((target - level) / step))))
            levels[index:index + span] = level + step * np.arange(1, span + 1)
            level = float(levels[index + span - 1])
            index += span

            reached = (level >= target - 1e-6) if step > 0 else (level <= target + 1e-6)
            if reached:
                level = target
                stage = next_stage

        voice.level = float(np.clip(level, 0.0, 1.0))
        voice.stage = stage
        return np.clip(levels, 0.0, 1.0)

    def render(self, frames: int = BLOCK_SIZE) -> np.ndarray:
        """Produce `frames` samples of mono audio, float32 in -1..1."""
        self._drain_events()
        out = np.zeros(frames, dtype=np.float32)
        step = 2.0 * np.pi / self.sample_rate

        for voice in self.voices:
            if not voice.busy:
                continue
            increment = voice.frequency * step
            phase = voice.phase + increment * np.arange(1, frames + 1)
            envelope = self._envelope_block(voice, frames)
            out += (self._wave(phase) * envelope * voice.velocity).astype(np.float32)
            voice.phase = float(np.mod(phase[-1], 2.0 * np.pi))
            voice.age += 1
            if voice.stage == "off":
                voice.note = -1
                voice.level = 0.0

        self.blocks_rendered += 1
        # tanh keeps a fistful of simultaneous notes from clipping into
        # distortion; below about half scale it is very nearly linear.
        return np.tanh(out * self.gain).astype(np.float32)

    def render_seconds(self, seconds: float, block: int = BLOCK_SIZE) -> np.ndarray:
        blocks = int(seconds * self.sample_rate / block)
        return np.concatenate([self.render(block) for _ in range(max(1, blocks))])


def write_wav(path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write mono float audio to a 16-bit WAV, using only the standard library."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


class Synth:
    """`SynthCore` connected to the speakers."""

    def __init__(self, core: SynthCore | None = None, device=None,
                 block_size: int = BLOCK_SIZE):
        self.core = core or SynthCore()
        self.device = device
        self.block_size = block_size
        self._stream = None
        self.underruns = 0

    def start(self) -> "Synth":
        import sounddevice as sd

        def callback(outdata, frames, time_info, status):
            if status:
                self.underruns += 1
            outdata[:, 0] = self.core.render(frames)

        self._stream = sd.OutputStream(
            samplerate=self.core.sample_rate, channels=1, dtype="float32",
            blocksize=self.block_size, device=self.device, callback=callback)
        self._stream.start()
        return self

    def stop(self) -> None:
        if self._stream is not None:
            self.core.all_off()
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # Convenience pass-throughs, so callers need not reach into `.core`.
    def note_on(self, note: int, velocity: float = 1.0) -> None:
        self.core.note_on(note, velocity)

    def note_off(self, note: int) -> None:
        self.core.note_off(note)

    def all_off(self) -> None:
        self.core.all_off()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False
