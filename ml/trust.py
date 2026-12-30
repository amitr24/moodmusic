"""Teaches the speech model when to ask: how likely its mood is right, given how new a voice sounds.

The moods do not change. A small formula turns the model's own confidence, four measures of how
unlike the training voices a recording is, and the number of earlier recordings into one number.
It learns from validation speakers and from 25 EARS speakers, whom the model has never learned.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from api.mood_model import Classifier
from ml import ears, history

HISTORY = (0, 1, 3, 5, 10, 20)
CONDITIONS = ("studio", "everyday")  # Noise alone can make a voice look more familiar.
MAIN = 128
SAMPLE, PER_DATASET = 4000, 700


def examples(model: Classifier, table, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs, history lengths and labels for `rows`, after each number of earlier recordings."""
    inputs = [table["x"][rows] - history.offsets(table, rows, model.arrays["typical"], n, "neutral")
              for n in HISTORY]
    return (np.concatenate(inputs), np.repeat(HISTORY, len(rows)),
            np.tile(table["y"][rows], len(HISTORY)))


def ears_rows(table, split: str, condition: str) -> np.ndarray:
    """Only freeform speech, because each emotion has its own scripted sentences."""
    return np.flatnonzero((table["split"] == split) & (table["condition"] == condition)
                          & (table["kind"] == "freeform"))


def fit(arrays: dict, table, unfamiliar) -> dict[str, np.ndarray]:
    """The extra arrays that Classifier.confidence reads. `unfamiliar` is the EARS table."""
    rng = np.random.default_rng(0)
    fitted = np.flatnonzero(table["split"] == "train")
    fitted = np.sort(rng.choice(fitted, min(SAMPLE, len(fitted)), replace=False))
    model = Classifier(arrays)
    z = model.standardized(table["x"][fitted] - history.offsets(table, fitted, arrays["typical"]))
    spread, axes = np.linalg.eigh(np.cov(z.T))
    trust = {
        "trust_center": z.mean(axis=0).astype(np.float32),
        "trust_axes": axes[:, ::-1][:, :MAIN].astype(np.float32),
        "trust_spread": spread[::-1][:MAIN].astype(np.float32),
    }
    model = Classifier(arrays | trust)
    groups = []
    for corpus in np.unique(table["corpus"]):
        for condition in CONDITIONS:
            rows = np.flatnonzero((table["split"] == "validation") & (table["corpus"] == corpus)
                                  & (table["condition"] == condition))
            rows = np.sort(rng.choice(rows, min(PER_DATASET, len(rows)), replace=False))
            groups.append(examples(model, table, rows))
    known = len(groups)
    groups += [examples(model, unfamiliar, ears_rows(unfamiliar, "validation", condition))
               for condition in CONDITIONS]
    # Half the weight for familiar kinds of recordings, and half for unfamiliar ones.
    weights = np.concatenate([np.full(len(y), 0.5 / (known if i < known else len(CONDITIONS)) / len(y))
                              for i, (_, _, y) in enumerate(groups)])
    x, counts, y = (np.concatenate(part) for part in zip(*groups))
    signs, right = model.signs(x, counts), model.probabilities(x).argmax(axis=1) == y
    mean, scale = signs.mean(axis=0), signs.std(axis=0)
    formula = LogisticRegression().fit((signs - mean) / scale, right, weights * len(y))
    return trust | {
        "trust_weights": (formula.coef_[0] / scale).astype(np.float32),
        "trust_bias": np.array(formula.intercept_[0] - (formula.coef_[0] / scale) @ mean, np.float32),
    }
