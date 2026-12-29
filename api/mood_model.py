"""Mood prediction with calibrated confidence. See ml/README.md for how it was evaluated."""
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from api import audio, speech
from api.voice_profile import VoiceProfile

log = logging.getLogger("uvicorn.error")
_MODELS = Path(__file__).resolve().parent / "models"
MODEL_PATHS = {"small": _MODELS / "mood-small.npz", "speech": _MODELS / "mood-speech.npz"}


@dataclass(frozen=True)
class Prediction:
    emotion: str | None  # None when the model is not sure enough to choose.
    confidence: float
    scores: dict[str, float]
    profile: VoiceProfile | None = None  # Updated with this recording, when one was given.

    @property
    def candidates(self) -> list[str]:
        """The two likeliest moods, best first."""
        return sorted(self.scores, key=self.scores.get, reverse=True)[:2]


class Classifier:
    """Averages a few small networks. Plain NumPy, using the arrays that ml/train.py saves."""

    def __init__(self, arrays):
        self.arrays = {name: arrays[name] for name in arrays}
        self.labels = [str(label) for label in self.arrays["labels"]]
        self.threshold = float(self.arrays["threshold"])

    def probabilities(self, rows: np.ndarray) -> np.ndarray:
        a = self.arrays
        x = np.clip((rows - a["mean"]) / a["scale"], -5, 5).astype(np.float32)
        logits = np.zeros((len(x), len(self.labels)), np.float32)
        for member in range(int(a["members"])):
            hidden = np.maximum(0, x @ a[f"w1_{member}"].astype(np.float32) + a[f"b1_{member}"])
            out = hidden @ a[f"w2_{member}"].astype(np.float32) + a[f"b2_{member}"]
            logits += out - out.mean(axis=1, keepdims=True)
        scaled = logits / int(a["members"]) / float(a["temperature"])
        exponent = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        return exponent / exponent.sum(axis=1, keepdims=True)


class MoodModel:
    """Uses the speech model when it is installed and works, and otherwise the small one.

    Set MOOD_MODEL to "small" or "speech" to choose.
    """

    def __init__(self, kind: str | None = None, threads: int = speech.THREADS):
        kind = kind or os.environ.get("MOOD_MODEL")
        path = None if kind == "small" else speech.installed_path()
        self.kind = kind or ("speech" if path else "small")
        if self.kind not in MODEL_PATHS:
            raise ValueError(f"MOOD_MODEL must be one of: {', '.join(MODEL_PATHS)}")
        if self.kind == "speech" and not path:
            raise RuntimeError("The speech model is not installed. Run: python -m api.speech")
        self.speech = None
        if self.kind == "speech":
            try:
                self.speech = speech.SpeechModel(path, threads)
            except Exception:  # Such as a download that was cut off, or a missing package.
                if kind:
                    raise
                log.exception("The speech model could not be loaded, so the built-in one is used.")
                self.kind = "small"
        with np.load(MODEL_PATHS[self.kind], allow_pickle=False) as saved:
            self.classifier = Classifier({name: saved[name] for name in saved.files})

    @property
    def can_learn(self) -> bool:
        return self.speech is not None

    def predict(self, recording: bytes, profile: VoiceProfile | None = None) -> Prediction:
        """Raises audio.AudioProblem for silence, noise or unreadable files.

        With a `profile`, judges the mood against how this person usually sounds.
        """
        wave = audio.decode(recording)
        audio.check_quality(wave)
        inputs = self.speech.tone(wave) if self.speech else audio.features(wave)
        learned = None
        if profile and self.can_learn:
            learned = profile.add(inputs)
            inputs = inputs - profile.offset(self.classifier.arrays["typical"])
        row = self.classifier.probabilities(inputs[None])[0]
        best = int(row.argmax())
        return Prediction(
            emotion=self.classifier.labels[best] if row[best] >= self.classifier.threshold else None,
            confidence=float(row[best]),
            scores={label: float(p) for label, p in zip(self.classifier.labels, row)},
            profile=learned,
        )
