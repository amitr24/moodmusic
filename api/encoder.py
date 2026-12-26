"""Speech embeddings from the first four layers of wav2vec 2.0 base.

Later layers turn toward words and lose tone of voice: layer 4 scored best on validation
speakers (see ml/README.md), and stopping there also saves two thirds of the transformer.

Run once to install, about 360 MB from download.pytorch.org: python -m api.encoder
"""
from pathlib import Path

import numpy as np

from api import audio

LAYERS = 4
ENCODER_PATH = Path(__file__).resolve().parent / "models" / "wav2vec2-base-4-layers.pt"
_EDGE = audio.SAMPLE_RATE // 10


def trim(wave: np.ndarray) -> np.ndarray:
    """Cuts silence from both ends, leaving 0.1 seconds."""
    active = np.flatnonzero(audio.active_frames(audio.to_frames(wave)))
    start = active[0] * audio.HOP - _EDGE
    return wave[max(0, start):active[-1] * audio.HOP + audio.FRAME + _EDGE]


def _build():
    """The architecture without weights, cut to the layers we use."""
    import torchaudio

    model = torchaudio.models.wav2vec2_base()
    model.encoder.transformer.layers = model.encoder.transformer.layers[:LAYERS]
    return model.eval()


def install() -> None:
    import torch
    import torchaudio

    weights = torchaudio.pipelines.WAV2VEC2_BASE.get_model().state_dict()
    wanted = _build().state_dict().keys()
    ENCODER_PATH.parent.mkdir(exist_ok=True)
    torch.save({name: weights[name].half() for name in wanted}, ENCODER_PATH)
    print(f"Saved {ENCODER_PATH} ({ENCODER_PATH.stat().st_size / 1e6:.0f} MB)")


class Encoder:
    def __init__(self, path: Path = ENCODER_PATH, threads: int | None = None):
        import torch

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        self.model = _build()
        weights = torch.load(path, weights_only=True)
        self.model.load_state_dict({name: value.float() for name, value in weights.items()})

    def embed(self, wave: np.ndarray) -> np.ndarray:
        """Mean and spread over time of the fourth layer's output, 1536 numbers."""
        wave = trim(wave)
        wave = (wave - wave.mean()) / (wave.std() + 1e-7)
        with self.torch.inference_mode():
            layers, _ = self.model.extract_features(self.torch.from_numpy(wave)[None], num_layers=LAYERS)
            last = layers[-1][0]
            return self.torch.cat([last.mean(0), last.std(0)]).numpy()


if __name__ == "__main__":
    install()
