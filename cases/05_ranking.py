"""A photo finish. Run this file to compare both versions."""

import numpy as np


def original():
    scores = np.array([0.5, 0.5001])
    ranked = scores.astype(np.float16)
    print(ranked.argmax())


def corrected():
    scores = np.array([0.5, 0.5001])
    ranked = scores.astype(np.float32)
    print(ranked.argmax())


CASE = {
    "title": "A photo finish",
    "topic": "Precision",
    "goal": "Return the index of the higher original score. The first index is zero.",
    "choices": [
        "1",
        "[0, 1]",
        "0"
    ],
    "observed": "0",
    "expected": "1",
    "why": "Both scores round to 0.5 in float16. NumPy returns the first index when maxima tie. Casting the rounded values back up cannot recover the lead.",
    "guard": "Keep the original scores at sufficient precision through ranking. Include near-ties in the test set.",
    "source": "https://numpy.org/doc/stable/reference/arrays.scalars.html",
    "reference": "Float16"
}


VISUAL = {
    "title": "Scores after casting",
    "original": {
        "expression": "ranked",
        "values": [
            0.5,
            0.5
        ],
        "note": "The gap vanishes and the first index wins."
    },
    "corrected": {
        "expression": "ranked",
        "values": [
            0.5,
            0.5001
        ],
        "note": "The second score is still larger."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
