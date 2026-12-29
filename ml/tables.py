"""Model inputs for every clip, computed once with the API's own code: python -m ml.tables

Each clip is used twice: as recorded ("studio"), and with noise and filtering ("everyday").
Finished parts are saved as they complete, so an interrupted run continues where it stopped.
"""
import hashlib
import inspect
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from api import audio, speech
from ml import augment
from ml.data import LABELS, load_clips
from ml.download_data import DATA_DIR

PART = 400
CORES = os.cpu_count() or 2
_speech = None

# Everything that shapes the features. Other edits to the audio code keep the saved tables.
_AUDIO = [audio.decode, audio.to_frames, audio.active_frames,
          f"{audio.SAMPLE_RATE} {audio.MAX_SECONDS} {audio.FRAME} {audio.HOP}"]
_SMALL = [audio.features, audio._pitch, audio._log_mel, audio._mel_filters, audio._dct,
          f"{audio.FFT} {audio.MELS} {audio.CEPSTRA}"]


def _start_worker() -> None:
    global _speech
    _speech = speech.SpeechModel(speech.installed_path(), threads=max(1, CORES // 2 - 1))


def _load(path: Path, condition: str) -> np.ndarray:
    wave = audio.decode(path.read_bytes())
    return augment.everyday(wave, path.name) if condition == "everyday" else wave


def _features(path: Path, condition: str) -> np.ndarray:
    return audio.features(_load(path, condition))


def _tone(path: Path, condition: str) -> np.ndarray:
    return _speech.tone(_load(path, condition))


def _version(sources: list, names: list[str]) -> str:
    """Changes when the audio code or the clip list changes, so old results are not reused."""
    digest = hashlib.sha256("".join(names).encode())
    for source in sources:
        digest.update((source if isinstance(source, str) else inspect.getsource(source)).encode())
    return digest.hexdigest()[:12]


def _table(kind: str, condition: str) -> np.ndarray:
    paths = [clip.path for clip in load_clips()]
    compute, start, workers, sources = {
        "small": (_features, None, max(1, min(4, CORES // 2)), _AUDIO + _SMALL),
        # Two workers, because each holds the speech model in memory.
        "speech": (_tone, _start_worker, 2, _AUDIO + [
            audio.trim, speech.SpeechModel._inputs, speech.SpeechModel.tone,
            f"{speech.REVISION} {speech.MOOD_LAYERS}",
        ]),
    }[kind]
    if condition == "everyday":
        sources = [*sources, augment]
    folder = DATA_DIR / f"{kind}-{condition}-{_version(sources, [path.name for path in paths])}"
    folder.mkdir(exist_ok=True)
    began, parts, pool = time.time(), [], None
    for first in range(0, len(paths), PART):
        part = folder / f"{first:05d}.npy"
        if not part.exists():
            pool = pool or ProcessPoolExecutor(workers, initializer=start)
            batch = paths[first:first + PART]
            rows = np.stack(list(pool.map(compute, batch, [condition] * len(batch), chunksize=8)))
            np.save(part, rows.astype(np.float32))
            print(f"{kind}, {condition}: {first + len(rows)} of {len(paths)}, {time.time() - began:.0f} s",
                  flush=True)
        parts.append(np.load(part))
    if pool:
        pool.shutdown()
    return np.concatenate(parts)


def load_table(kind: str, condition: str = "studio") -> dict[str, np.ndarray]:
    """`kind` is "small" (hand-built features) or "speech" (Qwen3-ASR's audio encoder)."""
    clips = load_clips()
    return {
        "x": _table(kind, condition),
        "y": np.array([LABELS.index(clip.label) for clip in clips]),
        "corpus": np.array([clip.corpus for clip in clips]),
        "speaker": np.array([clip.speaker for clip in clips]),
        "split": np.array([clip.split for clip in clips]),
    }


def load_both(kind: str) -> dict[str, np.ndarray]:
    """The studio and everyday copies of every clip in one table, with a `condition` column."""
    studio, everyday = (load_table(kind, condition) for condition in ("studio", "everyday"))
    table = {name: np.concatenate([studio[name], everyday[name]]) for name in studio}
    size = len(studio["y"])
    return table | {"condition": np.array(["studio"] * size + ["everyday"] * size)}


if __name__ == "__main__":
    for name in ("small", "speech"):
        for setting in ("studio", "everyday"):
            print(name, setting, load_table(name, setting)["x"].shape)
