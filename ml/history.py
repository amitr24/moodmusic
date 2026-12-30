"""Pretends that each clip's speaker had recorded before, to train and test voice profiles."""
import numpy as np

from api.voice_profile import VoiceProfile
from ml.data import LABELS

COUNTS = (0, 1, 2, 3, 5, 10, 20)
KINDS = ("even", "neutral", "one")  # Few people record an even mix of moods.
FAVORITE_SHARE = 0.7


def offsets(table, rows, typical, count=None, kind=None, seed=0) -> np.ndarray:
    """The profile offset for each row, from `count` other clips of the same speaker.

    `kind` is an even mix, mostly neutral, or mostly one other mood. Without `count` or `kind`,
    each row gets a random one, as in training.
    """
    rng = np.random.default_rng(seed)
    voices = np.char.add(table["speaker"].astype(str), table["condition"].astype(str))
    clips_of = {voice: np.flatnonzero(voices == voice) for voice in np.unique(voices[rows])}
    result = np.zeros((len(rows), len(typical)), np.float32)
    for i, row in enumerate(rows):
        size = rng.choice(COUNTS) if count is None else count
        if not size:
            continue
        others = clips_of[voices[row]]
        others = others[others != row]
        moods = table["y"][others]
        chosen = kind or rng.choice(KINDS)
        chance = np.ones(len(others))
        if chosen != "even":
            neutral = LABELS.index("neutral")
            favorite = (moods == (neutral if chosen == "neutral"
                                  else rng.choice(np.unique(moods[moods != neutral]))))
            chance = np.where(favorite, FAVORITE_SHARE / favorite.sum(),
                              (1 - FAVORITE_SHARE) / (~favorite).sum())
        past = rng.choice(others, min(size, len(others)), replace=False, p=chance / chance.sum())
        result[i] = VoiceProfile(len(past), table["x"][past].mean(axis=0)).offset(typical)
    return result
