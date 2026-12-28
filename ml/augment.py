"""Makes studio clips sound more like everyday recordings: background noise and dull microphones."""
import zlib

import numpy as np
from scipy.signal import butter, sosfilt

from api.audio import SAMPLE_RATE


def noise(size: int, slope: float, rng: np.random.Generator) -> np.ndarray:
    """Noise at a level of 1. Slope 0 is hiss, 1 is like a busy room, 2 is a low rumble."""
    spectrum = np.fft.rfft(rng.normal(size=size))
    hz = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    shaped = np.fft.irfft(spectrum / np.maximum(hz, 50) ** (slope / 2), size)
    return (shaped / max(shaped.std(), 1e-9)).astype(np.float32)


def add_noise(wave, decibels: float, slope: float, rng) -> np.ndarray:
    """`decibels` is how far the voice is above the noise."""
    level = np.sqrt(np.mean(wave ** 2)) / 10 ** (decibels / 20)
    return wave + noise(wave.size, slope, rng) * level


def everyday(wave: np.ndarray, name: str) -> np.ndarray:
    """A fixed random variation for each clip name: 5 to 30 dB of noise, and often a filter."""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if rng.random() < 0.5:
        band = [rng.uniform(60, 300), rng.uniform(3000, 7500)]
        wave = sosfilt(butter(2, band, "bandpass", fs=SAMPLE_RATE, output="sos"), wave)
    return add_noise(wave, rng.uniform(5, 30), rng.uniform(0, 2), rng).astype(np.float32)
