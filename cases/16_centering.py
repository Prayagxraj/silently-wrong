"""A test set that moves the baseline. Run this file to compare both versions."""

import numpy as np


def original():
    train = np.array([1., 2., 3.])
    test = np.array([10.])
    center = np.r_[train, test].mean()
    print((test - center)[0])


def corrected():
    train = np.array([1., 2., 3.])
    test = np.array([10.])
    center = train.mean()
    print((test - center)[0])


CASE = {
    "title": "A test set that moves the baseline",
    "topic": "Evaluation",
    "goal": "Center a new reading using only the training set.",
    "choices": [
        "8.0",
        "6.0",
        "0.0"
    ],
    "observed": "6.0",
    "expected": "8.0",
    "why": "Including the test value raises the fitted mean from 2 to 4. The held-out reading changes its own baseline.",
    "guard": "Fit transforms on training data. Changing a test example should leave every fitted statistic unchanged.",
    "source": "https://scikit-learn.org/stable/common_pitfalls.html",
    "reference": "Data leakage"
}


VISUAL = {
    "title": "Mean and centered reading",
    "original": {
        "expression": "[center, test[0] - center]",
        "values": [
            4.0,
            6.0
        ],
        "note": "The test sample pulls the center up to 4."
    },
    "corrected": {
        "expression": "[center, test[0] - center]",
        "values": [
            2.0,
            8.0
        ],
        "note": "The center stays at the training mean of 2."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
