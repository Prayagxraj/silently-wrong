"""The edit that disappeared. Run this file to compare both versions."""

import numpy as np


def original():
    x = np.array([[2, 1], [3, 1], [4, 1]])
    rows = [0, 2]
    x[rows][:, 0] = 0
    print(x[:, 0].sum())


def corrected():
    x = np.array([[2, 1], [3, 1], [4, 1]])
    rows = [0, 2]
    x[rows, 0] = 0
    print(x[:, 0].sum())


CASE = {
    "title": "The edit that disappeared",
    "topic": "Vision",
    "goal": "Set channel 0 to zero in the first and third pixels. Report the first channel’s sum.",
    "choices": [
        "3",
        "0",
        "9"
    ],
    "observed": "9",
    "expected": "3",
    "why": "Selecting rows by a list makes a copy. The second set of brackets edits that temporary array. The source still holds 2, 3 and 4.",
    "guard": "Assign to rows and columns in one indexing operation. Test both selected and untouched pixels.",
    "source": "https://numpy.org/doc/stable/user/basics.copies.html",
    "reference": "Views and copies"
}


VISUAL = {
    "title": "Pixels by channel",
    "original": {
        "expression": "x",
        "values": [
            [
                2,
                1
            ],
            [
                3,
                1
            ],
            [
                4,
                1
            ]
        ],
        "note": "The source keeps its original first column."
    },
    "corrected": {
        "expression": "x",
        "values": [
            [
                0,
                1
            ],
            [
                3,
                1
            ],
            [
                0,
                1
            ]
        ],
        "note": "Pixels 0 and 2 change in the source."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
