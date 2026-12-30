"""A running average of how one person sounds, so moods are judged against their usual voice.

The API keeps no profile. The page stores it, sends it with each recording and gets it back
updated. It holds averages of the speech model's output, not audio or words.
"""
import base64
import binascii
from dataclasses import dataclass

import numpy as np

SIZE = 1792
VERSION = "qwen3-asr-0.6b-12"  # Change this with the model or layer, so old profiles are dropped.
BLEND = 3  # The typical voice counts as this many recordings, so the first few shift little.
MOST = 20  # Later recordings slowly replace old ones, so a new microphone is learned too.


@dataclass(frozen=True)
class VoiceProfile:
    count: int = 0
    mean: np.ndarray | None = None

    def offset(self, typical: np.ndarray) -> np.ndarray:
        """How far this voice is from the typical one, trusted more as recordings add up."""
        if not self.count:
            return np.zeros_like(typical)
        return (self.mean - typical) * self.count / (self.count + BLEND)

    def add(self, row: np.ndarray) -> "VoiceProfile":
        count = min(self.count + 1, MOST)
        old = self.mean if self.count else np.zeros_like(row)
        return VoiceProfile(count, (old + (row - old) / count).astype(np.float32))

    def encode(self) -> str:
        """Text of about 4,800 characters that fits in a header."""
        data = base64.b64encode(self.mean.astype("<f2").tobytes()).decode()
        return f"{VERSION}:{self.count}:{data}"

    @classmethod
    def decode(cls, text: str) -> "VoiceProfile":
        """Starts afresh if the text is damaged or from another model."""
        try:
            version, count, data = text.split(":")
            mean = np.frombuffer(base64.b64decode(data, validate=True), "<f2").astype(np.float32)
            if (version == VERSION and 1 <= int(count) <= MOST and mean.shape == (SIZE,)
                    and np.isfinite(mean).all()):
                return cls(int(count), mean)
        except (ValueError, binascii.Error):
            pass
        return cls()
