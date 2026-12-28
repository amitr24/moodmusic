"""Clip index, label mapping and fixed speaker-disjoint splits."""
from dataclasses import dataclass
from pathlib import Path

from ml.download_data import DATA_DIR

# The app's labels. `surprise` is the app's name for RAVDESS "surprised".
LABELS = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprise"]

RAVDESS_CODES = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprise",
}
# CREMA-D has no calm or surprise clips.
CREMA_CODES = {
    "ANG": "angry", "DIS": "disgust", "FEA": "fearful",
    "HAP": "happy", "NEU": "neutral", "SAD": "sad",
}


@dataclass(frozen=True)
class Clip:
    path: Path
    corpus: str
    speaker: str
    label: str
    split: str


def _ravdess_split(actor: int) -> str:
    # Odd actors are male and even actors female, so each block is balanced.
    return "train" if actor <= 14 else "validation" if actor <= 18 else "test"


def _crema_split(actor: int) -> str:
    # Actors are numbered 1001 to 1091. Every fifth goes to test, and the next to validation.
    return {0: "test", 1: "validation"}.get(actor % 5, "train")


def load_clips() -> list[Clip]:
    clips = []
    for path in sorted((DATA_DIR / "ravdess").glob("Actor_*/*.wav")):
        parts = path.stem.split("-")
        actor = int(parts[6])
        clips.append(Clip(path, "ravdess", f"ravdess-{actor:02d}", RAVDESS_CODES[parts[2]],
                          _ravdess_split(actor)))
    for path in sorted((DATA_DIR / "crema-d-wav").glob("*.wav")):
        actor, _sentence, code, _level = path.stem.split("_")
        clips.append(Clip(path, "crema-d", f"crema-{actor}", CREMA_CODES[code],
                          _crema_split(int(actor))))
    if not clips:
        raise SystemExit("No clips found. Run: python -m ml.download_data")
    return clips
