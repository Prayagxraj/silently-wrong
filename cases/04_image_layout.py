"""Red, green, or both?. Run this file to compare both versions."""

import numpy as np


def original():
    rgb = np.array([[[1, 10, 100],
                     [2, 20, 200]]])
    chw = rgb.reshape(3, 1, 2)
    print(chw[0, 0].tolist())


def corrected():
    rgb = np.array([[[1, 10, 100],
                     [2, 20, 200]]])
    chw = rgb.transpose(2, 0, 1)
    print(chw[0, 0].tolist())


CASE = {
    "title": "Red, green, or both?",
    "topic": "Vision",
    "goal": "Convert an HWC image to CHW and read the first channel across two pixels.",
    "choices": [
        "[1, 2]",
        "[1, 10]",
        "[1, 100]"
    ],
    "observed": "[1, 10]",
    "expected": "[1, 2]",
    "why": "Reshape reads the existing order. It groups red and green from the first pixel together. Moving the channel axis puts the two red values together.",
    "guard": "Use a patterned test image where every channel is different. A shape check alone misses this bug.",
    "source": "https://numpy.org/doc/stable/reference/generated/numpy.reshape.html",
    "reference": "Reshape"
}


VISUAL = {
    "title": "Channels by pixel",
    "original": {
        "expression": "chw[:, 0]",
        "values": [
            [
                1,
                10
            ],
            [
                100,
                2
            ],
            [
                20,
                200
            ]
        ],
        "note": "The first row mixes red and green."
    },
    "corrected": {
        "expression": "chw[:, 0]",
        "values": [
            [
                1,
                2
            ],
            [
                10,
                20
            ],
            [
                100,
                200
            ]
        ],
        "note": "Each row tracks one channel across the two pixels."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
