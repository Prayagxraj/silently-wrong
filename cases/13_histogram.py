"""Three votes, two counts. Run this file to compare both versions."""

import numpy as np


def original():
    counts = np.zeros(3, dtype=int)
    votes = [1, 1, 2]
    counts[votes] += 1
    print(counts.sum())


def corrected():
    counts = np.zeros(3, dtype=int)
    votes = [1, 1, 2]
    np.add.at(counts, votes, 1)
    print(counts.sum())


CASE = {
    "title": "Three votes, two counts",
    "topic": "Evaluation",
    "goal": "Count every vote for each class. Class 1 received two votes.",
    "choices": [
        "2",
        "3",
        "1"
    ],
    "observed": "2",
    "expected": "3",
    "why": "Advanced indexing reads both copies of bin 1 before writing either update. Both writes store 1. The three votes become two counts.",
    "guard": "Use add.at for repeated indices. Check that the total equals the number of votes.",
    "source": "https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html",
    "reference": "Unbuffered updates"
}


VISUAL = {
    "title": "Class histogram",
    "original": {
        "expression": "counts",
        "values": [
            0,
            1,
            1
        ],
        "note": "The repeated vote for class 1 is lost."
    },
    "corrected": {
        "expression": "counts",
        "values": [
            0,
            2,
            1
        ],
        "note": "The middle bin gets both votes."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
