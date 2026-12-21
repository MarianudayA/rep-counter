"""Listening: microphone capture, and the analysis that turns sound into numbers.

Split the same way as the synthesiser. `Analyser` is pure numpy -- hand it a
block of samples and it tells you how loud, how high and how bright the sound
is -- while `MicStream` is the only part that touches hardware. So the hard
part can be tested against signals whose answers are known in advance: feed it
a 440 Hz sine and it had better say 440.

Pitch is found by autocorrelation rather than by taking the loudest FFT bin,
because for a voice those are often different numbers. Sung vowels frequently
have a stronger second or third harmonic than fundamental, so the peak of the
spectrum can sit an octave above the note actually being sung. Autocorrelation
asks a different question -- what delay does this waveform repeat at -- and
repetition happens at the fundamental whether or not it is the loudest part.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 44100
BLOCK = 4096                # ~93 ms
MIN_PITCH_PERIODS = 2       # the window must hold at least this many periods
MIN_PITCH, MAX_PITCH = 70.0, 1200.0
SILENCE = 1e-4

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def frequency_to_note(frequency: float) -> tuple[str, float]:
    """Nearest note name, and how many semitones sharp or flat it is."""
    if frequency <= 0:
        return "-", 0.0
    midi = 69 + 12 * np.log2(frequency / 440.0)
    nearest = int(round(midi))
    cents = float(midi - nearest)
    return f"{NOTE_NAMES[nearest % 12]}{nearest // 12 - 1}", cents


@dataclass
class Analysis:
    """What one block of audio sounds like, as numbers."""

    level: float = 0.0          # RMS, 0..1
    db: float = -90.0
    pitch: float = 0.0          # hertz, 0 when nothing tonal is present
    confidence: float = 0.0     # how periodic the block is, 0..1
    centroid: float = 0.0       # brightness in hertz
    flux: float = 0.0           # how much the spectrum just changed
    onset: bool = False
    bands: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    waveform: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    @property
    def note(self) -> str:
        return frequency_to_note(self.pitch)[0]

    @property
    def cents(self) -> float:
        return frequency_to_note(self.pitch)[1]

    @property
    def voiced(self) -> bool:
        # A level floor as well as a confidence one. A block straddling the gap
        # between two notes can still look convincingly periodic while being
        # mostly silence, and it reports a pitch that was never sung.
        return (self.pitch > 0 and self.confidence > 0.55
                and self.level > 0.01)


def detect_pitch(samples: np.ndarray, sample_rate: int = SAMPLE_RATE,
                 minimum: float = MIN_PITCH, maximum: float = MAX_PITCH,
                 threshold: float = 0.12) -> tuple[float, float]:
    """Fundamental frequency by the YIN method. Returns (hertz, confidence).

    Plain autocorrelation gets octaves wrong in both directions and no amount
    of tinkering with peak-picking rules fixes it reliably: a waveform that
    repeats every T also repeats every 2T, so the tallest peak is ambiguous by
    construction.

    YIN asks the question the other way round -- how *different* is the signal
    from itself, delayed -- and then divides by the running mean of that
    difference. That normalisation is the trick: it makes the very short lags,
    where every signal resembles itself, expensive, so the first delay that
    scores well is the true period rather than a fraction or a multiple of it.
    """
    x = np.asarray(samples, dtype=np.float64)
    x = x - x.mean()
    if float(np.sqrt(np.mean(x * x))) < SILENCE:
        return 0.0, 0.0

    n = len(x)
    window = n // 2
    if window < 32:
        return 0.0, 0.0

    # The difference function d(tau) = sum (x[j] - x[j+tau])^2 expands into
    # two running power terms and an autocorrelation, so it costs one FFT
    # rather than a quadratic scan.
    size = 1 << int(np.ceil(np.log2(n * 2)))
    # The cross term is sum over j < window of x[j]*x[j+tau]: the *analysis
    # window* correlated against the whole signal. Correlating the signal with
    # itself instead -- the obvious thing to reach for -- sums over a different
    # and shrinking range of j, which was wrong here by up to 84% of full
    # scale and biased every reported pitch flat.
    head = np.fft.rfft(x[:window], size)
    whole = np.fft.rfft(x, size)
    correlation = np.fft.irfft(np.conj(head) * whole)[:window + 1]
    power = np.concatenate([[0.0], np.cumsum(x * x)])
    lags = np.arange(window + 1)
    difference = (power[window] + (power[lags + window] - power[lags])
                  - 2.0 * correlation)

    # Cumulative mean normalisation: d'(tau) = d(tau) / mean(d(1..tau)).
    running = np.cumsum(difference[1:])
    normalised = np.ones(window + 1, dtype=np.float64)
    normalised[1:] = difference[1:] * lags[1:] / np.maximum(running, 1e-12)

    low = max(1, int(sample_rate / maximum))
    # A lag longer than half the window leaves fewer than two periods to
    # compare, and every delay starts looking equally good -- which is how a
    # low note ends up reported an octave or three high. Refusing to search
    # there is more honest than guessing.
    high = min(window // MIN_PITCH_PERIODS, int(sample_rate / minimum))
    if high <= low + 2:
        return 0.0, 0.0

    segment = normalised[low:high]
    below = np.flatnonzero(segment < threshold)
    if below.size:
        # Walk down to the bottom of the first dip that clears the threshold,
        # rather than stopping at its leading edge.
        index = int(below[0])
        while index + 1 < len(segment) and segment[index + 1] < segment[index]:
            index += 1
        peak = index + low
    else:
        peak = int(np.argmin(segment)) + low

    confidence = float(np.clip(1.0 - normalised[peak], 0.0, 1.0))

    # Parabolic interpolation, clamped: at a real minimum the correction is
    # within half a sample, and anywhere flat the formula explodes.
    if 0 < peak < window:
        before, centre, after = normalised[peak - 1:peak + 2]
        denominator = before - 2 * centre + after
        if abs(denominator) > 1e-12:
            peak = peak + float(np.clip(0.5 * (before - after) / denominator,
                                        -0.5, 0.5))

    if peak <= 0:
        return 0.0, 0.0
    return float(sample_rate / peak), confidence


def band_energies(spectrum: np.ndarray, frequencies: np.ndarray, count: int = 32,
                  low: float = 60.0, high: float = 8000.0) -> np.ndarray:
    """Group the spectrum into log-spaced bands, the way hearing does.

    Linear bins put most of their resolution where almost nothing musical
    happens; an octave near the top of the range covers half the bins.
    """
    edges = np.geomspace(low, high, count + 1)
    indices = np.searchsorted(frequencies, edges)
    out = np.zeros(count, dtype=np.float32)
    for i in range(count):
        start, stop = indices[i], max(indices[i] + 1, indices[i + 1])
        if start < len(spectrum):
            out[i] = float(spectrum[start:stop].mean())
    return out


class Analyser:
    """Turns blocks of samples into `Analysis`, remembering enough for onsets."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, bands: int = 32,
                 onset_threshold: float = 1.6):
        self.sample_rate = sample_rate
        self.bands = bands
        self.onset_threshold = onset_threshold
        self._previous_spectrum: np.ndarray | None = None
        self._flux_history: list[float] = []

    def analyse(self, samples: np.ndarray) -> Analysis:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return Analysis()

        level = float(np.sqrt(np.mean(x * x)))
        db = float(20 * np.log10(max(level, 1e-9)))

        windowed = x * np.hanning(len(x)).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(windowed))
        frequencies = np.fft.rfftfreq(len(x), 1 / self.sample_rate)

        total = float(spectrum.sum())
        centroid = float((spectrum * frequencies).sum() / total) if total > 1e-9 else 0.0

        # Spectral flux: only increases count, because an onset is energy
        # appearing, not energy going away.
        flux = 0.0
        if self._previous_spectrum is not None and len(self._previous_spectrum) == len(spectrum):
            rising = np.maximum(spectrum - self._previous_spectrum, 0.0)
            flux = float(rising.sum() / max(len(spectrum), 1))
        self._previous_spectrum = spectrum

        self._flux_history.append(flux)
        del self._flux_history[:-43]        # about two seconds of history
        median = float(np.median(self._flux_history)) if self._flux_history else 0.0
        onset = bool(flux > max(median * self.onset_threshold, 1e-6) and level > 2e-3)

        pitch, confidence = detect_pitch(x, self.sample_rate)

        return Analysis(
            level=min(level, 1.0), db=db, pitch=pitch, confidence=confidence,
            centroid=centroid, flux=flux, onset=onset,
            bands=band_energies(spectrum, frequencies, self.bands),
            waveform=x[::max(1, len(x) // 256)].copy())

    def reset(self) -> None:
        self._previous_spectrum = None
        self._flux_history.clear()


class MicStream:
    """Microphone input on a background thread, newest block always available."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, block: int = BLOCK,
                 device=None, gain: float = 1.0):
        self.sample_rate = sample_rate
        self.block = block
        self.device = device
        self.gain = gain
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._latest = np.zeros(block, dtype=np.float32)
        self._lock = threading.Lock()
        self._stream = None
        self.overflows = 0

    def start(self) -> "MicStream":
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            if status:
                self.overflows += 1
            block = indata[:, 0].copy() * self.gain
            with self._lock:
                self._latest = block

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            blocksize=self.block, device=self.device, callback=callback)
        self._stream.start()
        return self

    def read(self) -> np.ndarray:
        with self._lock:
            return self._latest.copy()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


class PitchTracker:
    """Smooths a pitch track by taking the median of recent readings.

    Even with a level floor, the odd block lands on a note change and reports
    something wild. A median ignores a single outlier completely, where a
    running average would smear it across several frames -- which for a tuner
    display is the difference between a flicker and a wrong reading.
    """

    def __init__(self, window: int = 5, hold: float = 0.25):
        self.window = window
        self.hold = hold
        self._recent: list[float] = []
        self.pitch = 0.0
        self._last_voiced = -1e9

    def update(self, analysis: Analysis, now: float) -> float:
        if analysis.voiced:
            self._recent.append(analysis.pitch)
            del self._recent[:-self.window]
            self._last_voiced = now
            if self._recent:
                self.pitch = float(np.median(self._recent))
        elif now - self._last_voiced > self.hold:
            # Held briefly through a consonant or a breath, then released.
            self._recent.clear()
            self.pitch = 0.0
        return self.pitch

    @property
    def note(self) -> str:
        return frequency_to_note(self.pitch)[0] if self.pitch > 0 else "-"

    @property
    def cents(self) -> float:
        return frequency_to_note(self.pitch)[1] if self.pitch > 0 else 0.0

    def reset(self) -> None:
        self._recent.clear()
        self.pitch = 0.0
