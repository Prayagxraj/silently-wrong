"""One last batch. Run this file to compare both versions."""

import numpy as np


def original():
    batches = [[0, 0, 0], [1]]
    scores = [np.mean(b) for b in batches]
    accuracy = np.mean(scores)
    print(f"{accuracy:.0%}")


def corrected():
    batches = [[0, 0, 0], [1]]
    scores = [np.mean(b) for b in batches]
    sizes = [len(b) for b in batches]
    accuracy = np.average(scores, weights=sizes)
    print(f"{accuracy:.0%}")


CASE = {
    "title": "One last batch",
    "topic": "Evaluation",
    "goal": "Report accuracy across all four examples. A one marks a correct prediction.",
    "choices": [
        "50%",
        "25%",
        "75%"
    ],
    "observed": "50%",
    "expected": "25%",
    "why": "The first batch scores zero and the second scores one. Averaging the two scores gives one example the same weight as the other three combined.",
    "guard": "Count correct predictions and examples across the epoch, or weight each batch mean by its size.",
    "source": "https://numpy.org/doc/stable/reference/generated/numpy.average.html",
    "reference": "Average"
}


VISUAL = {
    "title": "Weight of each example",
    "original": {
        "expression": "[1 / len(b) / len(batches) for b in batches for _ in b]",
        "values": [
            0.1667,
            0.1667,
            0.1667,
            0.5
        ],
        "note": "The last example gets half the vote."
    },
    "corrected": {
        "expression": "[1 / sum(sizes) for b in batches for _ in b]",
        "values": [
            0.25,
            0.25,
            0.25,
            0.25
        ],
        "note": "All four examples contribute equally."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
