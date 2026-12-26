"""Made-up signals for tests. Useful for checking the pipeline, never for judging accuracy."""
import io

import numpy as np
import soundfile as sf

VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (570, 840, 2410), (530, 1840, 2480)]


def voice(seconds: float = 3.0, rate: int = 16_000) -> np.ndarray:
    """A buzzing voice that glides in pitch and changes vowel four times a second."""
    t = np.arange(int(seconds * rate)) / rate
    phase = 2 * np.pi * 140 * t - 30 / 0.7 * np.cos(2 * np.pi * 0.7 * t)
    syllable = (t * 4).astype(int) % len(VOWELS)
    formants = np.array(VOWELS)[syllable]
    wave = np.zeros_like(t)
    for harmonic in range(1, 25):
        hz = harmonic * 140
        gain = np.exp(-((hz - formants) / 150) ** 2).sum(axis=1) + 0.02
        wave += gain * np.sin(harmonic * phase)
    return (0.05 * wave * np.sin(np.pi * ((t * 4) % 1)) ** 0.5).astype(np.float32)


def hum(seconds: float = 3.0, rate: int = 16_000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.05 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)


def hiss(seconds: float = 3.0, rate: int = 16_000) -> np.ndarray:
    return np.random.default_rng(0).normal(0, 0.05, int(seconds * rate)).astype(np.float32)


def wav_bytes(wave: np.ndarray, rate: int = 16_000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, wave, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()
