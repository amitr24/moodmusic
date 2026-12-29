"""Hears both the tone of voice and the words with one model, Qwen3-ASR 0.6B, on this computer.

Its audio encoder feeds the mood classifier, which needs only the first 12 of 18 layers. The full
encoder and the text half write down the words.

Run once to install, about 1.6 GB from huggingface.co/Qwen: python -m api.speech
"""
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from api.audio import trim

MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"
REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
MOOD_LAYERS = 12  # Best on validation speakers. See ml/README.md.
MAX_WORD_TOKENS = 128
THREADS = 4  # Faster than 2, 3, 6 or 8 on the 8-core laptop this was tuned on.
START_MARK = "<asr_text>"
LIKELY_START = f"language English{START_MARK}"  # The model names the language before the words.


@dataclass(frozen=True)
class Heard:
    text: str
    language: str | None


def installed_path() -> str | None:
    """Where the model is stored, or None. Never contacts the network."""
    try:
        import transformers  # noqa: F401  (needed to run the model)
        from huggingface_hub import snapshot_download

        return snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    except (ImportError, OSError):
        return None


def install() -> None:
    from huggingface_hub import snapshot_download

    print(f"Saved in {snapshot_download(MODEL_ID, revision=REVISION, token=False)}")


class SpeechModel:
    """Hears tone as soon as it is created. Words need `load_words` first."""

    def __init__(self, path: str, threads: int = THREADS):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.qwen3_asr.modeling_qwen3_asr import (
            Qwen3ASREncoder, SinusoidsPositionEmbedding,
        )

        self.torch, self.path = torch, path
        torch.set_num_threads(threads)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True).audio_config
        prefix = "model.audio_tower."
        with safe_open(str(Path(path) / "model.safetensors"), "pt") as file:
            weights = {name.removeprefix(prefix): file.get_tensor(name).float()
                       for name in file.keys() if name.startswith(prefix)}

        def encoder(layers: int):
            settings = type(config)(**{**config.to_dict(), "encoder_layers": layers})
            with torch.device("meta"):  # Skips filling in random weights, which is slow.
                model = Qwen3ASREncoder(settings)
            # The positions are computed, not stored with the weights.
            model.positional_embedding = SinusoidsPositionEmbedding(
                config.max_position_embeddings, config.d_model)
            # assign=True shares the weights between the two encoders instead of copying them.
            wanted = {name: weights[name] for name in model.state_dict() if name in weights}
            model.load_state_dict(wanted, strict=False, assign=True)
            unset = [name for name, value in
                     [*model.named_parameters(), *model.named_buffers()] if value.is_meta]
            if unset:
                raise RuntimeError(f"The speech model is missing weights: {unset[:3]}")
            return model.eval()

        self._encoder = encoder(config.encoder_layers)
        self._mood_encoder = encoder(MOOD_LAYERS)
        self._writer = None
        self._loading = threading.Lock()

    def _inputs(self, wave: np.ndarray):
        wave = trim(wave)
        wave = wave / max(float(np.sqrt(np.mean(wave ** 2))), 1e-6) * 0.05
        return self.processor.apply_transcription_request(wave.astype(np.float32))

    def tone(self, wave: np.ndarray) -> np.ndarray:
        """Mean and spread over time of the last mood layer's output, 1792 numbers."""
        with self._loading:  # Loading words briefly changes torch's number format for everyone.
            inputs = self._inputs(wave)
        with self.torch.inference_mode():
            hidden = self._mood_encoder(
                input_features=inputs["input_features"],
                input_features_mask=inputs["input_features_mask"],
                output_hidden_states=True,
            ).hidden_states[MOOD_LAYERS]
            hidden = hidden.reshape(-1, hidden.shape[-1])
            return self.torch.cat([hidden.mean(0), hidden.std(0)]).numpy()

    @property
    def can_write(self) -> bool:
        return self._writer is not None

    def load_words(self) -> None:
        """Adds the text half. Takes several seconds and about 1.5 GB of memory."""
        from transformers import Qwen3ASRForConditionalGeneration

        # The released bfloat16 weights are used as they are: 8-bit ones garbled a quarter of the
        # transcripts. The encoder is faster in float32.
        with self._loading:
            writer = Qwen3ASRForConditionalGeneration.from_pretrained(
                self.path, local_files_only=True, dtype=self.torch.bfloat16).eval()
        writer.model.audio_tower = self._encoder
        writer.model.multi_modal_projector.float()
        self._writer = writer

    def _tokens(self, inputs, stop: threading.Event) -> Iterator[list[int]]:
        """All tokens so far, after each new one, until the model ends or `stop` is set.

        These are the model's most likely tokens, as its own `generate` would pick them.

        Each token normally takes a pass of its own. The likely start is added to the first pass
        instead, and the part the model agrees with is kept, which saves up to three passes.
        """
        torch, model = self.torch, self._writer
        guess = self.processor.tokenizer.encode(LIKELY_START, add_special_tokens=False)
        ids = torch.cat([inputs["input_ids"], torch.tensor([guess])], dim=1)
        with torch.inference_mode():
            output = model(**{**inputs, "input_ids": ids, "attention_mask": torch.ones_like(ids)},
                           use_cache=True, logits_to_keep=len(guess) + 1)
            choices = output.logits[0].argmax(-1).tolist()
            agreed = 0
            while agreed < len(guess) and choices[agreed] == guess[agreed]:
                agreed += 1
            cache = output.past_key_values
            if agreed < len(guess):
                cache.crop(agreed - len(guess))  # Forgets the part of the guess that was wrong.
            tokens, following = guess[:agreed], choices[agreed]
            ends = model.generation_config.eos_token_id
            while following not in ends and len(tokens) < MAX_WORD_TOKENS and not stop.is_set():
                tokens.append(following)
                yield tokens
                output = model(input_ids=torch.tensor([[following]]), past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                following = int(output.logits[0, -1].argmax())

    def write(self, wave: np.ndarray, stop: threading.Event) -> Iterator[Heard]:
        """Everything heard so far, each time that grows. The last one is the full text."""
        last = None
        for tokens in self._tokens(self._inputs(wave), stop):
            if START_MARK not in self.processor.tokenizer.decode(tokens):
                continue
            result = self.processor.decode(self.torch.tensor([tokens]), return_format="parsed")[0]
            heard = Heard(result["transcription"].strip(), result["language"])
            # A letter can take two tokens. Until the second arrives it decodes as U+FFFD.
            if heard != last and not heard.text.endswith("\ufffd"):
                last = heard
                yield heard


if __name__ == "__main__":
    install()
