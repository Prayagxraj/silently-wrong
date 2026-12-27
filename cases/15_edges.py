"""Which way is the edge? Run this file to compare both versions."""

import numpy as np


def original():
    pixels = np.array([10, 3], dtype=np.uint8)
    edge = np.diff(pixels)
    print(edge[0])


def corrected():
    pixels = np.array([10, 3], dtype=np.uint8)
    edge = np.diff(pixels.astype(np.int16))
    print(edge[0])


CASE = {
    "title": "Which way is the edge?",
    "topic": "Vision",
    "goal": "Measure the signed brightness change from a light pixel to a darker one.",
    "choices": [
        "-7",
        "249",
        "7"
    ],
    "observed": "249",
    "expected": "-7",
    "why": "Both pixels are unsigned bytes. Subtraction keeps that type, so a difference of −7 wraps to 249.",
    "guard": "Convert to a signed type before taking the difference. Include a darkening edge in the test image.",
    "source": "https://numpy.org/doc/stable/reference/generated/numpy.diff.html",
    "reference": "Discrete differences"
}


VISUAL = {
    "title": "Brightness change",
    "original": {
        "expression": "edge",
        "values": [
            249
        ],
        "note": "The wrapped value suggests a brightening."
    },
    "corrected": {
        "expression": "edge",
        "values": [
            -7
        ],
        "note": "The minus sign preserves the edge direction."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
