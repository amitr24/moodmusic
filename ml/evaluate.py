"""Scores the saved models on test speakers: python -m ml.evaluate

Writes ml/results.json with every number, and ml/RESULTS.md with the readable tables.
"""
import csv
import json
import platform
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold

from api.audio import AudioProblem
from api.mood_model import MODEL_PATHS, Classifier, MoodModel
from ml.data import CREMA_CODES, LABELS, load_clips
from ml.download_data import DATA_DIR
from ml.metrics import calibration_error, coverage_curve, macro_f1, report
from ml.tables import load_both
from ml.train import standardize, train

CORPORA = ("ravdess", "crema-d")
NAMES = {"ravdess": "RAVDESS", "crema-d": "CREMA-D"}
TITLES = {
    "majority": "Always the most common label",
    "small": "Small model (built in)",
    "encoder": "Speech encoder model (optional)",
    "people": "People, audio only",
}
VOTES_URL = ("https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"
             "processedResults/summaryTable.csv")
HERE = Path(__file__).resolve().parent


def saved_classifier(kind: str) -> Classifier:
    with np.load(MODEL_PATHS[kind], allow_pickle=False) as saved:
        return Classifier({name: saved[name] for name in saved.files})


def majority(table, corpus: str) -> np.ndarray:
    fit = (table["split"] == "train") & (table["corpus"] == corpus)
    rows = (table["split"] == "test") & (table["corpus"] == corpus) & (table["condition"] == "studio")
    shares = np.bincount(table["y"][fit], minlength=len(LABELS)) / fit.sum()
    return np.tile(shares, (rows.sum(), 1))


def people(clips) -> tuple[np.ndarray, np.ndarray]:
    """The most common label listeners gave each CREMA-D test clip from audio alone."""
    path = DATA_DIR / "crema-votes.csv"
    if not path.exists():
        urllib.request.urlretrieve(VOTES_URL, path)
    initials = {code[0]: LABELS.index(label) for code, label in CREMA_CODES.items()}
    with open(path, newline="") as handle:
        votes = {row["FileName"]: row["VoiceVote"] for row in csv.DictReader(handle)}
    chosen = [c for c in clips if c.corpus == "crema-d" and c.split == "test"]
    truth = np.array([LABELS.index(clip.label) for clip in chosen])
    # Ties look like "N:S". The first is used.
    return truth, np.array([initials[votes[clip.path.stem][0]] for clip in chosen])


def split_effect(table) -> dict:
    """The same simple classifier on RAVDESS, scored on new speakers and on a random split."""
    rows = ((table["corpus"] == "ravdess") & (table["split"] != "test")
            & (table["condition"] == "studio"))
    x, y, speakers = table["x"][rows], table["y"][rows], table["speaker"][rows]
    result = {}
    for name, splits in {
        "new_speakers": GroupKFold(6).split(x, y, speakers),
        "random_split": StratifiedKFold(6, shuffle=True, random_state=0).split(x, y),
    }.items():
        predicted = np.zeros(len(y), int)
        for fit, held in splits:
            mean, scale = standardize(x[fit])
            z = np.clip((x - mean) / scale, -5, 5)
            model = LogisticRegression(C=0.003, max_iter=200).fit(z[fit], y[fit])
            predicted[held] = model.predict(z[held])
        result[name] = {"accuracy": round(float((predicted == y).mean()), 3),
                        "macro_f1": round(macro_f1(y, predicted), 3)}
    return result


def unseen_dataset(table, kind: str) -> dict:
    """Trains on one dataset and tests on the other, using only labels that both have."""
    shared = [LABELS.index(label) for label in CREMA_CODES.values()]
    result = {}
    for trained, tested in (CORPORA, CORPORA[::-1]):
        model = Classifier(train(table, kind, corpora=(trained,)))
        rows = ((table["split"] == "test") & (table["corpus"] == tested)
                & (table["condition"] == "studio")
                & np.isin(table["y"], shared))
        probabilities, truth = model.probabilities(table["x"][rows]), table["y"][rows]
        result[f"{trained} to {tested}"] = {
            "accuracy": round(float((probabilities.argmax(1) == truth).mean()), 3),
            "macro_f1": round(macro_f1(truth, probabilities.argmax(1)), 3),
            "calibration_error": round(calibration_error(truth, probabilities), 3),
            **coverage_curve(truth, probabilities, [model.threshold])[0],
        }
    return result


def speed(model: MoodModel, clips) -> dict:
    """Times whole predictions for 200 test clips, from file bytes to answer, one at a time."""
    test = [clip for clip in clips if clip.split == "test"]
    chosen = np.random.default_rng(0).choice(len(test), 200, replace=False)
    recordings = [test[i].path.read_bytes() for i in chosen]
    times = []
    for recording in recordings[:5] + recordings:  # The first five only warm up.
        start = time.perf_counter()
        try:
            model.predict(recording)
        except AudioProblem:
            continue
        times.append((time.perf_counter() - start) * 1000)
    p50, p95 = np.percentile(times[5:], [50, 95])
    return {"p50_ms": round(float(p50), 1), "p95_ms": round(float(p95), 1), "clips": len(times) - 5}


def markdown(results: dict) -> str:
    lines = ["# Results on test speakers", "",
             "Written by `python -m ml.evaluate`. Do not edit by hand. See [README.md](README.md) "
             "for what the numbers mean.", ""]
    for corpus in CORPORA:
        scores = results["test"][corpus]
        first = scores["small"]
        lines += [f"## {NAMES[corpus]}: {first['clips']} clips, {first['speakers']} new speakers", "",
                  "| | Accuracy | Macro-F1 | 95% interval | Calibration error |",
                  "| --- | --- | --- | --- | --- |"]
        for name, row in scores.items():
            interval = row.get("macro_f1_95ci")
            lines.append(
                f"| {TITLES[name]} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
                f"{f'{interval[0]:.2f} to {interval[1]:.2f}' if interval else '–'} | "
                f"{row.get('calibration_error', '–')} |")
        lines += ["", "Recall for each label:", "",
                  "| | " + " | ".join(first["recall"]) + " |",
                  "| --- |" + " --- |" * len(first["recall"])]
        for name in ("small", "encoder", "people"):
            if name in scores:
                values = " | ".join(f"{v:.2f}" for v in scores[name]["recall"].values())
                lines.append(f"| {TITLES[name]} | {values} |")
        lines += ["", "Confusion matrix for the speech encoder model. Rows are the true label.", "",
                  "| | " + " | ".join(LABELS) + " |", "| --- |" + " --- |" * len(LABELS)]
        for label, row in zip(LABELS, scores["encoder"]["confusion"]):
            if sum(row):
                lines.append(f"| **{label}** | " + " | ".join(map(str, row)) + " |")
        lines.append("")
    lines += ["## With everyday noise", "",
              "The same test clips with 5 to 30 dB of background noise, and half of them filtered to "
              "sound duller.", "",
              "| | Dataset | Accuracy | Macro-F1 | Calibration error |", "| --- | --- | --- | --- | --- |"]
    for corpus in CORPORA:
        for kind, row in results["test_everyday"][corpus].items():
            lines.append(f"| {TITLES[kind]} | {NAMES[corpus]} | {row['accuracy']:.3f} | "
                         f"{row['macro_f1']:.3f} | {row['calibration_error']:.3f} |")
    lines += ["", "## When the model answers", "",
              "Both datasets, studio and everyday copies together. The app asks the person below 50% "
              "confidence.", "",
              "| Minimum confidence | Small: answered | Small: accuracy | Encoder: answered | "
              "Encoder: accuracy |", "| --- | --- | --- | --- | --- |"]
    for small, encoder in zip(results["coverage"]["small"], results["coverage"]["encoder"]):
        cells = [f"{row[key]:.0%}" if row[key] is not None else "–"
                 for row in (small, encoder) for key in ("answered", "accuracy_when_answered")]
        lines.append(f"| {small['threshold']:.0%} | " + " | ".join(cells) + " |")
    lines += ["", "## Trained on one dataset, tested on the other", "",
              "| | Accuracy | Macro-F1 | Calibration error | Answered at 50% |",
              "| --- | --- | --- | --- | --- |"]
    for kind, pairs in results["unseen_dataset"].items():
        for pair, row in pairs.items():
            lines.append(f"| {TITLES[kind]}, {pair} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
                         f"{row['calibration_error']:.3f} | {row['answered']:.0%} |")
    effect = results["split_effect"]
    lines += ["", "## Why the split matters", "",
              "The same encoder features and simple classifier on RAVDESS:", "",
              "| Split | Accuracy | Macro-F1 |", "| --- | --- | --- |",
              f"| New speakers | {effect['new_speakers']['accuracy']:.3f} | "
              f"{effect['new_speakers']['macro_f1']:.3f} |",
              f"| Random clips, as in the notebook | {effect['random_split']['accuracy']:.3f} | "
              f"{effect['random_split']['macro_f1']:.3f} |",
              "", "## Speed", "",
              f"{results['machine']}. 200 test clips, from file bytes to answer, one at a time. Other "
              "programs were running.", "",
              "| | p50 | p95 |", "| --- | --- | --- |"]
    for kind, row in results["speed"].items():
        lines.append(f"| {TITLES[kind]} | {row['p50_ms']:.0f} ms | {row['p95_ms']:.0f} ms |")
    return "\n".join(lines) + "\n"


def main() -> None:
    threads = 4
    torch.set_num_threads(1)
    clips = load_clips()
    tables = {kind: load_both(kind) for kind in MODEL_PATHS}
    base = tables["small"]
    test = base["split"] == "test"
    y, corpus, condition, speakers = (base[n][test] for n in ("y", "corpus", "condition", "speaker"))
    outputs = {kind: saved_classifier(kind).probabilities(table["x"][test])
               for kind, table in tables.items()}
    results = {"machine": f"{platform.processor() or platform.machine()}, {threads} threads"}
    for key, wanted in (("test", "studio"), ("test_everyday", "everyday")):
        results[key] = {}
        for name in CORPORA:
            rows = (corpus == name) & (condition == wanted)
            results[key][name] = {
                kind: report(y[rows], p[rows], speakers[rows]) for kind, p in outputs.items()}
    for name in CORPORA:
        rows = (corpus == name) & (condition == "studio")
        results["test"][name] = {
            "majority": report(y[rows], majority(base, name), speakers[rows])
        } | results["test"][name]
    truth, voted = people(clips)
    votes = report(truth, np.eye(len(LABELS))[voted],
                   speakers[(corpus == "crema-d") & (condition == "studio")])
    # Listeners' votes are labels, not probabilities, so there is no calibration to measure.
    del votes["calibration_error"], votes["log_loss"]
    results["test"]["crema-d"]["people"] = votes
    results["coverage"] = {kind: coverage_curve(y, p, [0, 0.4, 0.5, 0.6, 0.7, 0.8])
                           for kind, p in outputs.items()}
    results["split_effect"] = split_effect(tables["encoder"])
    results["unseen_dataset"] = {kind: unseen_dataset(t, kind) for kind, t in tables.items()}
    results["speed"] = {kind: speed(MoodModel(kind, threads=threads), clips) for kind in MODEL_PATHS}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    (HERE / "RESULTS.md").write_text(markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
