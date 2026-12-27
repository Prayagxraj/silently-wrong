"""The perfect classifier. Run this file to compare both versions."""

import numpy as np


def original():
    truth = np.array([0, 1, 2])
    pred = np.array([[0], [1], [2]])
    score = (pred == truth).mean()
    print(f"{score:.0%}")


def corrected():
    truth = np.array([0, 1, 2])
    pred = np.array([[0], [1], [2]])
    pred = pred.squeeze(axis=1)
    assert pred.shape == truth.shape
    score = (pred == truth).mean()
    print(f"{score:.0%}")


CASE = {
    "title": "The perfect classifier",
    "topic": "Evaluation",
    "goal": "Score three predictions against their labels, one pair at a time.",
    "choices": [
        "100%",
        "33%",
        "0%"
    ],
    "observed": "33%",
    "expected": "100%",
    "why": "A column with shape (3, 1) meets a vector with shape (3,). NumPy makes a 3 × 3 table of all pairs. Just the three diagonal entries match, so it counts three hits out of nine.",
    "guard": "Remove only the known singleton axis. Assert that the two shapes match before scoring.",
    "source": "https://numpy.org/doc/stable/user/basics.broadcasting.html",
    "reference": "Broadcasting"
}


VISUAL = {
    "title": "Which pairs match?",
    "original": {
        "expression": "pred == truth",
        "values": [
            [
                1,
                0,
                0
            ],
            [
                0,
                1,
                0
            ],
            [
                0,
                0,
                1
            ]
        ],
        "note": "Nine comparisons. Only the diagonal matches."
    },
    "corrected": {
        "expression": "pred == truth",
        "values": [
            1,
            1,
            1
        ],
        "note": "Three comparisons. Each prediction meets just its own label."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
