"""A one-way label swap. Run this file to compare both versions."""

import numpy as np


def original():
    mask = np.array([0, 1, 0])
    mask[mask == 0] = 1
    mask[mask == 1] = 0
    print(mask.sum())


def corrected():
    mask = np.array([0, 1, 0])
    mask = np.where(mask == 0, 1, 0)
    print(mask.sum())


CASE = {
    "title": "A one-way label swap",
    "topic": "Vision",
    "goal": "Swap binary segmentation labels 0 and 1. Count foreground pixels after the swap.",
    "choices": [
        "2",
        "3",
        "0"
    ],
    "observed": "0",
    "expected": "2",
    "why": "The first replacement converts both zeros to ones. The second pass sees three ones and clears all of them. It cannot distinguish newly written values from original ones.",
    "guard": "Compute both branches from the original mask. Swapping labels twice should reproduce the input.",
    "source": "https://numpy.org/doc/stable/reference/generated/numpy.where.html",
    "reference": "Where"
}


VISUAL = {
    "title": "Labels after swapping",
    "original": {
        "expression": "mask",
        "values": [
            0,
            0,
            0
        ],
        "note": "The second replacement clears all pixels."
    },
    "corrected": {
        "expression": "mask",
        "values": [
            1,
            0,
            1
        ],
        "note": "Each output is computed from its original label."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
