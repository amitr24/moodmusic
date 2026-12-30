"""Classification, calibration and abstention metrics."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from ml.data import LABELS


def macro_f1(truth, predicted) -> float:
    """Macro-F1 over the labels present in `truth`, so a corpus without calm is not penalized."""
    return float(f1_score(truth, predicted, labels=sorted(set(truth)), average="macro",
                          zero_division=0))


def calibration_error(truth, probabilities, bins: int = 10) -> float:
    """Expected calibration error of the top label, using equally filled bins."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == truth
    groups = np.array_split(np.argsort(confidence), bins)
    return float(sum(len(g) * abs(confidence[g].mean() - correct[g].mean()) for g in groups if len(g))
                 / len(truth))


def speaker_interval(truth, predicted, speakers, rounds: int = 1000) -> list[float]:
    """95% bootstrap interval for macro-F1. Resamples speakers, since their clips are related."""
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(speakers == name) for name in np.unique(speakers)]
    scores = []
    for _ in range(rounds):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        scores.append(macro_f1(truth[rows], predicted[rows]))
    return [round(float(v), 3) for v in np.percentile(scores, [2.5, 97.5])]


def report(truth, probabilities, speakers) -> dict:
    predicted = probabilities.argmax(axis=1)
    present = sorted(set(truth))
    recalls = recall_score(truth, predicted, labels=present, average=None, zero_division=0)
    chosen = np.clip(probabilities[np.arange(len(truth)), truth], 1e-9, 1)
    return {
        "clips": len(truth),
        "speakers": len(set(speakers)),
        "accuracy": round(float((predicted == truth).mean()), 3),
        "macro_f1": round(macro_f1(truth, predicted), 3),
        "macro_f1_95ci": speaker_interval(truth, predicted, speakers),
        "calibration_error": round(calibration_error(truth, probabilities), 3),
        "log_loss": round(float(-np.log(chosen).mean()), 3),
        "recall": {LABELS[i]: round(float(r), 3) for i, r in zip(present, recalls)},
        "confusion": confusion_matrix(truth, predicted, labels=range(len(LABELS))).tolist(),
    }


def coverage_curve(truth, probabilities, thresholds, confidence=None) -> list[dict]:
    """Accuracy on the clips the model answers, for each confidence threshold."""
    confidence = probabilities.max(axis=1) if confidence is None else confidence
    correct = probabilities.argmax(axis=1) == truth
    rows = []
    for threshold in thresholds:
        kept = confidence >= threshold
        rows.append({
            "threshold": round(float(threshold), 2),
            "answered": round(float(kept.mean()), 3),
            "accuracy_when_answered": round(float(correct[kept].mean()), 3) if kept.any() else None,
        })
    return rows
