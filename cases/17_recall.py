"""The invisible class. Run this file to compare both versions."""

import numpy as np


def original():
    y = np.array([0, 0, 0, 1])
    pred = np.zeros_like(y)
    hits = y == pred
    score = hits.mean()
    print(f"{score:.0%}")


def corrected():
    y = np.array([0, 0, 0, 1])
    pred = np.zeros_like(y)
    hits = y == pred
    recalls = [hits[y == k].mean() for k in (0, 1)]
    score = np.mean(recalls)
    print(f"{score:.0%}")


CASE = {
    "title": "The invisible class",
    "topic": "Evaluation",
    "goal": "Report balanced accuracy. Each class should have equal influence.",
    "choices": [
        "75%",
        "50%",
        "25%"
    ],
    "observed": "75%",
    "expected": "50%",
    "why": "Predicting zero every time gets three examples right but misses the entire minority class. The two class recalls are 100% and 0%.",
    "guard": "Report per-class recall alongside its average. Decide how to handle missing classes before evaluating.",
    "source": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html",
    "reference": "Balanced accuracy"
}


VISUAL = {
    "title": "Values going into the mean",
    "original": {
        "expression": "hits",
        "values": [
            1,
            1,
            1,
            0
        ],
        "note": "Each correct majority example contributes a vote."
    },
    "corrected": {
        "expression": "recalls",
        "values": [
            1.0,
            0.0
        ],
        "note": "Each class contributes a single recall value."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
