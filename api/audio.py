"""Audio decoding, quality checks and features. Training and the API both use this file."""
import io
from functools import lru_cache
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
MAX_SECONDS = 10
MIN_RATE, MAX_RATE = 8_000, 192_000  # Odd rates can make resampling take minutes.
MIN_SPEECH_SECONDS = 0.2
FRAME, HOP, FFT = 400, 160, 512
MELS, CEPSTRA = 40, 20

# A muted microphone gives digital silence. The quietest RAVDESS clips are near 0.0008.
SILENCE_RMS = 0.0002
# Loudness swings by syllable in speech: at least 4.6 dB in training and validation clips, even
# with noise added 10 dB below the voice. Hum, hiss and rumble alone stay under 4.1 dB.
MIN_LOUDNESS_RANGE_DB = 4.2
# Speech glides by at least 0.09 octaves in the same clips. A hum or tone holds one pitch, even
# when a browser's noise filter makes it fade.
MIN_PITCH_RANGE_OCTAVES = 0.05


class AudioProblem(ValueError):
    """The recording cannot be judged. `code` is stable; the message is for the user."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def decode(data: bytes) -> np.ndarray:
    """Reads WAV, FLAC, OGG or MP3 bytes as 16 kHz mono, keeping the first 10 seconds."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            rate = source.samplerate
            if not MIN_RATE <= rate <= MAX_RATE:
                raise ValueError(f"Unsupported sample rate: {rate}")
            samples = source.read(rate * MAX_SECONDS, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, ValueError, RuntimeError) as error:
        raise AudioProblem("undecodable", "That recording could not be read.") from error
    mono = np.nan_to_num(samples.mean(axis=1))
    if rate != SAMPLE_RATE and mono.size:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
    return mono.astype(np.float32)


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray:
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edges = 700 * (10 ** (np.linspace(to_mel(60), to_mel(7600), MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    rising = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(rising, falling))


@lru_cache(maxsize=1)
def _dct() -> np.ndarray:
    n = np.arange(MELS)
    return np.cos(np.pi / MELS * (n + 0.5) * np.arange(1, CEPSTRA + 1)[:, None]) * np.sqrt(2 / MELS)


def to_frames(wave: np.ndarray) -> np.ndarray:
    if wave.size < FRAME:
        wave = np.pad(wave, (0, FRAME - wave.size))
    return np.lib.stride_tricks.sliding_window_view(wave, FRAME)[::HOP]


def active_frames(frames: np.ndarray) -> np.ndarray:
    """Marks frames within 35 dB of the loud parts, which drops pauses and edges."""
    level = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    return level > np.percentile(level, 95) - 35


def _pitch(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Autocorrelation pitch in Hz and its strength (0 to 1) for each frame."""
    spectrum = np.fft.rfft(frames - frames.mean(axis=1, keepdims=True), 2 * FFT, axis=1)
    correlation = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)
    low, high = SAMPLE_RATE // 500, SAMPLE_RATE // 65
    # Longer lags overlap less, so correct for the shrinking window.
    window = correlation[:, low:high] / (1 - np.arange(low, high) / FRAME)
    strength = window / np.maximum(correlation[:, :1], 1e-10)
    best = strength.argmax(axis=1)
    return SAMPLE_RATE / (best + low), strength[np.arange(len(best)), best].clip(0, 1)


def _log_mel(frames: np.ndarray, floor: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    power = np.abs(np.fft.rfft(frames * np.hanning(FRAME), FFT, axis=1)) ** 2
    return power, np.log(power @ _mel_filters().T + floor)


def check_quality(wave: np.ndarray) -> None:
    """Rejects recordings that hold no usable voice, rather than guessing a mood for them."""
    if wave.size == 0 or np.sqrt(np.mean(wave ** 2)) < SILENCE_RMS:
        raise AudioProblem("silent", "No sound was picked up. Check your microphone.")
    frames = to_frames(wave)
    pitch, strength = _pitch(frames)
    tone = np.log2(pitch[strength > 0.5])
    voiced = tone.size * HOP / SAMPLE_RATE
    tenth = np.ones(min(10, len(frames))) / min(10, len(frames))
    loudness = 10 * np.log10(np.convolve(np.mean(frames ** 2, axis=1), tenth, "valid") + 1e-10)
    swing = np.percentile(loudness, 95) - np.percentile(loudness, 10)
    if (
        voiced < MIN_SPEECH_SECONDS
        or swing < MIN_LOUDNESS_RANGE_DB
        or np.percentile(tone, 90) - np.percentile(tone, 10) < MIN_PITCH_RANGE_OCTAVES
    ):
        raise AudioProblem("no_speech", "No clear speech was heard. Speak for a few seconds.")


def trim(wave: np.ndarray) -> np.ndarray:
    """Cuts silence from both ends, leaving 0.1 seconds."""
    edge = SAMPLE_RATE // 10
    active = np.flatnonzero(active_frames(to_frames(wave)))
    return wave[max(0, active[0] * HOP - edge):active[-1] * HOP + FRAME + edge]


def features(wave: np.ndarray) -> np.ndarray:
    """Summarizes tone, pitch and energy as one fixed-length vector, ignoring overall volume."""
    wave = wave / max(float(np.sqrt(np.mean(wave ** 2))), 1e-6) * 0.05
    wave = np.append(wave[:1], wave[1:] - 0.97 * wave[:-1])
    frames = to_frames(wave)
    keep = active_frames(frames)
    if keep.sum() < 5:
        keep[:] = True
    frames = frames[keep]

    power, mel = _log_mel(frames, floor=1e-6)
    cepstra = mel @ _dct().T
    level = np.log(np.mean(frames ** 2, axis=1) + 1e-10)
    hz = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    share = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-10)
    centroid = share @ hz / 1000
    spread = np.sqrt(np.maximum(share @ (hz / 1000) ** 2 - centroid ** 2, 0))
    flatness = np.log(power + 1e-10).mean(axis=1) - np.log(power.mean(axis=1) + 1e-10)
    pitch, strength = _pitch(frames)
    voiced = strength > 0.5
    tone = np.log2(pitch[voiced]) if voiced.sum() >= 5 else np.zeros(5)

    def spread_of(values):
        return np.percentile(values, [5, 25, 50, 75, 95], axis=0).ravel()

    tracks = np.column_stack([cepstra, level, centroid, spread, flatness])
    change = np.diff(tracks, axis=0) if len(tracks) > 1 else np.zeros_like(tracks)
    parts = [
        mel.mean(axis=0), mel.std(axis=0),
        tracks.mean(axis=0), tracks.std(axis=0), spread_of(tracks),
        np.abs(change).mean(axis=0), change.std(axis=0),
        [tone.mean(), tone.std(), np.abs(np.diff(tone)).mean(), voiced.mean(), strength.mean()],
        spread_of(tone),
    ]
    return np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)
