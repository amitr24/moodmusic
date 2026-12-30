"""Speech from EARS, a third dataset with 107 speakers: python -m ml.ears

It is used only to teach the model when to ask, and to test that. It never trains the moods.
Downloads 2 GB (40 speakers, 10 emotions) from https://github.com/facebookresearch/ears_dataset,
CC BY-NC 4.0, cuts it into clips and saves their model inputs. Takes over an hour on a laptop.
"""
import io
import random
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from api import audio, speech
from ml import augment
from ml.data import LABELS
from ml.download_data import DATA_DIR

URL = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{}.zip"
FOLDER, TABLE = DATA_DIR / "ears", DATA_DIR / "ears-clips.npz"
MOODS = {
    "anger": "angry", "disgust": "disgust", "fear": "fearful", "neutral": "neutral",
    "sadness": "sad", "serenity": "calm", "amazement": "surprise",
    "contentment": "happy", "amusement": "happy", "extasy": "happy",
}
SPEAKERS = sorted(random.Random(0).sample([f"p{i:03d}" for i in range(1, 108)], 40))
FILES = {f"emo_{mood}_{kind}.wav" for mood in MOODS for kind in ("sentences", "freeform")}
RATE = audio.SAMPLE_RATE
_speech = None


def _part(url: str, first: int, last: int):
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read(), response
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


class _End(io.RawIOBase):
    """The last part of a remote zip file, which is where its list of contents is."""

    def __init__(self, url: str, size: int, length: int = 200_000):
        self.size, self.at, self.start = size, 0, max(0, size - length)
        self.data, _ = _part(url, self.start, size - 1)

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def read(self, count=-1):
        first = self.at - self.start
        count = self.size - self.at if count < 0 else count
        self.at += count
        return self.data[first:first + count]


def _download(speaker: str) -> None:
    """Fetches only the files that are needed, and checks each one against the zip's checksum."""
    folder = FOLDER / speaker
    folder.mkdir(parents=True, exist_ok=True)
    if len(list(folder.glob("*.wav"))) == len(FILES):
        return
    _, first = _part(URL.format(speaker), 0, 0)
    url, size = first.url, int(first.headers["Content-Range"].split("/")[1])
    for entry in zipfile.ZipFile(_End(url, size)).infolist():
        name = entry.filename.split("/")[-1]
        if name not in FILES or entry.filename != f"{speaker}/{name}" or (folder / name).exists():
            continue
        start = entry.header_offset
        data, _ = _part(url, start, start + 1030 + len(entry.filename) + entry.compress_size)
        body = 30 + sum(struct.unpack("<HH", data[26:30]))
        data = data[body:body + entry.compress_size]
        data = zlib.decompress(data, -15) if entry.compress_type == zipfile.ZIP_DEFLATED else data
        if zlib.crc32(data) != entry.CRC:
            raise SystemExit(f"{entry.filename} was damaged on the way. Run this again.")
        partial = folder / f"{name}.part"
        partial.write_bytes(data)
        partial.replace(folder / name)


def cut(wave: np.ndarray) -> list[np.ndarray]:
    """Clips of 2 to 8 seconds, cut at the quietest point between 3 and 7 seconds."""
    loudness, clips, start = np.convolve(wave ** 2, np.ones(4800) / 4800, "same"), [], 0
    while len(wave) - start >= 2 * RATE:
        end = len(wave)
        if end - start > 8 * RATE:
            near = start + 3 * RATE
            end = near + int(loudness[near:start + 7 * RATE:160].argmin()) * 160
        clips.append(wave[start:end])
        start = end
    return clips


def _start_worker() -> None:
    global _speech
    _speech = speech.SpeechModel(speech.installed_path(), threads=3)


def _rows(path: Path) -> list[tuple]:
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = resample_poly(wave.mean(axis=1), 1, rate // RATE).astype(np.float32)
    _, mood, kind = path.stem.split("_")
    rows = []
    for i, clip in enumerate(cut(wave)):
        try:
            audio.check_quality(clip)
        except audio.AudioProblem:
            continue
        noisy = augment.everyday(clip, f"{path.parent.name}-{path.stem}-{i}")
        rows.append((path.parent.name, kind, LABELS.index(MOODS[mood]),
                     _speech.tone(clip), _speech.tone(noisy)))
    return rows


def load_table() -> dict[str, np.ndarray]:
    """Like ml.tables.load_both, plus `kind`: "sentences" or "freeform".

    25 speakers are for choosing ("validation") and 15 only for testing ("test").
    """
    if not TABLE.exists():
        raise SystemExit("EARS has not been prepared. Run: python -m ml.ears")
    with np.load(TABLE) as saved:
        clean, noisy, y, speaker, kind = (
            saved[name] for name in ("x", "noisy", "y", "speaker", "kind"))
    order = np.array(SPEAKERS)
    np.random.default_rng(0).shuffle(order)
    split = np.where(np.isin(speaker, order[25:]), "test", "validation")
    twice = {"y": y, "speaker": speaker, "kind": kind, "split": split,
             "corpus": np.full(len(y), "ears")}
    return {name: np.concatenate([values, values]) for name, values in twice.items()} | {
        "x": np.concatenate([clean, noisy]).astype(np.float32),
        "condition": np.repeat(["studio", "everyday"], len(y)),
    }


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_download, SPEAKERS))
    with ProcessPoolExecutor(2, initializer=_start_worker) as workers:
        found = [row for rows in workers.map(_rows, sorted(FOLDER.glob("*/*.wav")), chunksize=8)
                 for row in rows]
    speaker, kind, y, clean, noisy = zip(*found)
    np.savez(TABLE, speaker=speaker, kind=kind, y=y, x=np.stack(clean), noisy=np.stack(noisy))
    print(f"{len(found)} clips")
