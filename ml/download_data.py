"""Download the two public speech datasets used for evaluation: python -m ml.download_data

RAVDESS speech, 208 MB, CC BY-NC-SA 4.0, https://zenodo.org/records/1188976
CREMA-D WAV files, about 600 MB, ODbL 1.0, https://github.com/CheyneyComputerScience/CREMA-D

Files go to ~/.cache/moodmusic, or to MOODMUSIC_DATA if it is set. No account is needed.
"""
import hashlib
import os
import re
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA_DIR = Path(os.environ.get("MOODMUSIC_DATA", Path.home() / ".cache" / "moodmusic"))
RAVDESS_URL = (
    "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
)
RAVDESS_MD5 = "bc696df654c87fed845eb13823edef8a"
CREMA_REPO = "https://github.com/CheyneyComputerScience/CREMA-D.git"
CREMA_MEDIA = (
    "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/"
)


def download_ravdess() -> None:
    target = DATA_DIR / "ravdess"
    if len(list(target.glob("Actor_*/*.wav"))) == 1440:
        return
    archive = DATA_DIR / "ravdess-speech.zip"
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        urllib.request.urlretrieve(RAVDESS_URL, partial)
        partial.replace(archive)
    with open(archive, "rb") as handle:
        digest = hashlib.md5(handle.read()).hexdigest()
    if digest != RAVDESS_MD5:
        raise SystemExit(f"{archive} does not match the published checksum. Delete it and retry.")
    with zipfile.ZipFile(archive) as contents:
        contents.extractall(target)


def _fetch_crema_clip(pointer: Path, target: Path) -> None:
    """Fetches the audio behind one Git LFS pointer file and checks its recorded hash."""
    if target.exists():
        return
    expected = re.search(r"sha256:([0-9a-f]{64})", pointer.read_text())[1]
    for attempt in range(4):
        try:
            with urllib.request.urlopen(CREMA_MEDIA + pointer.name, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() == expected:
                target.write_bytes(content)
                return
        except OSError:
            pass
        time.sleep(2 ** attempt)
    raise SystemExit(f"Could not download {pointer.name}. Run this again to resume.")


def download_crema() -> None:
    repo, target = DATA_DIR / "crema-d", DATA_DIR / "crema-d-wav"
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    if not (repo / "AudioWAV").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        CREMA_REPO, str(repo)], check=True, env=env)
        subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "AudioWAV"],
                       check=True, env=env)
    # `git lfs pull` is very slow on a partial clone, so read the pointer files directly.
    target.mkdir(exist_ok=True)
    pointers = sorted((repo / "AudioWAV").glob("*.wav"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda pointer: _fetch_crema_clip(pointer, target / pointer.name), pointers))


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_ravdess()
    download_crema()
    print(f"RAVDESS clips: {len(list((DATA_DIR / 'ravdess').glob('Actor_*/*.wav')))}")
    print(f"CREMA-D clips: {len(list((DATA_DIR / 'crema-d-wav').glob('*.wav')))}")
