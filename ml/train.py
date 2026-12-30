"""Trains and calibrates both mood models: python -m ml.train

Each clip is used as recorded and with everyday noise. Training speakers fit the weights.
Validation speakers choose when to stop and set the calibration. Test speakers are not used here
at all; see evaluate.py. For the speech model, ml/trust.py then learns when to ask.
"""
import numpy as np
import torch
from torch import nn

from api.mood_model import MODEL_PATHS
from ml import ears, history, trust
from ml.data import LABELS
from ml.metrics import macro_f1
from ml.tables import load_both

MEMBERS = 5
SETTINGS = {
    "small": {"hidden": 192, "input_dropout": 0.2, "decay": 1e-2},
    "speech": {"hidden": 128, "input_dropout": 0.3, "decay": 3e-2},
}
EPOCHS, BATCH, RATE = 40, 128, 1e-3

# Below this calibrated confidence the model is more likely wrong than right, so the app asks.
THRESHOLD = 0.5


def standardize(x):
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
    return mean.astype(np.float32), scale.astype(np.float32)


def corpus_label_weights(y, corpus):
    """Evens out datasets and labels, softened so calm and surprise are not overcounted."""
    weights = np.zeros(len(y))
    for name in np.unique(corpus):
        for label in np.unique(y):
            rows = (corpus == name) & (y == label)
            if rows.any():
                weights[rows] = rows.sum() ** -0.5
    return (weights / weights.mean()).astype(np.float32)


def fit_member(x, y, weights, x_val, y_val, corpus_val, seed, hidden, input_dropout, decay):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Dropout(input_dropout), nn.Linear(x.shape[1], hidden), nn.ReLU(),
        nn.Dropout(0.5), nn.Linear(hidden, len(LABELS)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), RATE, weight_decay=decay)
    steps = EPOCHS * -(-len(x) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, RATE * 2, total_steps=steps)
    x, y, weights, x_val = map(torch.from_numpy, (x, y, weights, x_val))
    best, best_state = -1.0, None
    for _ in range(EPOCHS):
        model.train()
        for rows in torch.randperm(len(x)).split(BATCH):
            losses = nn.functional.cross_entropy(
                model(x[rows]), y[rows], reduction="none", label_smoothing=0.05)
            optimizer.zero_grad()
            (losses * weights[rows]).mean().backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            predicted = model(x_val).argmax(1).numpy()
        # Average the datasets, so the larger one does not decide alone.
        score = np.mean([macro_f1(y_val[corpus_val == name], predicted[corpus_val == name])
                         for name in np.unique(corpus_val)])
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    return best_state


def fit_temperature(logits, y, weights) -> float:
    """One number that makes confidence match accuracy on the validation speakers."""
    logits, y, weights = torch.from_numpy(logits), torch.from_numpy(y), torch.from_numpy(weights)
    candidates = np.linspace(0.3, 4, 371)
    losses = [float((nn.functional.cross_entropy(logits / t, y, reduction="none") * weights).mean())
              for t in candidates]
    return float(candidates[int(np.argmin(losses))])


def train(table, kind: str, corpora=("ravdess", "crema-d")) -> dict[str, np.ndarray]:
    """Returns the arrays that api.mood_model.Classifier reads.

    The speech model learns with a random voice profile for each clip, from none to 20 clips.
    """
    y, corpus, split = table["y"].astype(np.int64), table["corpus"], table["split"]
    fit = (split == "train") & np.isin(corpus, corpora)
    held = (split == "validation") & np.isin(corpus, corpora)
    x, extra = table["x"], {}
    if kind == "speech":
        extra = {"typical": x[fit].mean(axis=0).astype(np.float32)}
        rows = np.flatnonzero(fit | held)
        x = x.copy()
        x[rows] -= history.offsets(table, rows, extra["typical"])
    mean, scale = standardize(x[fit])
    z = np.clip((x - mean) / scale, -5, 5).astype(np.float32)
    weights = corpus_label_weights(y[fit], corpus[fit])
    arrays, logits = {}, 0
    for seed in range(MEMBERS):
        state = fit_member(z[fit], y[fit], weights, z[held], y[held], corpus[held], seed,
                           **SETTINGS[kind])
        w1, b1 = state["1.weight"].T.numpy(), state["1.bias"].numpy()
        w2, b2 = state["4.weight"].T.numpy(), state["4.bias"].numpy()
        arrays |= {f"w1_{seed}": w1, f"b1_{seed}": b1, f"w2_{seed}": w2, f"b2_{seed}": b2}
        out = np.maximum(0, z[held] @ w1 + b1) @ w2 + b2
        logits = logits + (out - out.mean(axis=1, keepdims=True)) / MEMBERS
    temperature = fit_temperature(
        logits.astype(np.float32), y[held], corpus_label_weights(y[held], corpus[held]))
    return arrays | extra | {
        "mean": mean, "scale": scale, "members": np.array(MEMBERS), "labels": np.array(LABELS),
        "temperature": np.array(temperature), "threshold": np.array(THRESHOLD),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)  # These networks are tiny, so more threads only add overhead.
    for name in ("small", "speech"):
        table = load_both(name)
        saved = train(table, name)
        if name == "speech":
            saved |= trust.fit(saved, table, ears.load_table())
        compact = {k: v.astype(np.float16) if v.ndim == 2 else v for k, v in saved.items()}
        np.savez_compressed(MODEL_PATHS[name], **compact)
        size = MODEL_PATHS[name].stat().st_size / 1e6
        print(f"{name}: temperature {float(saved['temperature']):.2f}, saved {size:.1f} MB")
