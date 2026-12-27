"""Rank or document ID? Run this file to compare both versions."""

import numpy as np


def original():
    scores = np.array([10., 40., 20.])
    order = np.argsort(-scores)
    ranks = order
    print(ranks[0])


def corrected():
    scores = np.array([10., 40., 20.])
    order = np.argsort(-scores)
    ranks = np.argsort(order)
    print(ranks[0])


CASE = {
    "title": "Rank or document ID?",
    "topic": "Retrieval",
    "goal": "Return the zero-based descending rank of document 0. Scores are distinct.",
    "choices": [
        "2",
        "0",
        "1"
    ],
    "observed": "1",
    "expected": "2",
    "why": "The sorted order gives a document ID at each rank. Its first entry names the winner, document 1. Document 0 is last, at rank 2.",
    "guard": "Invert the permutation to get a rank for each document. Check that ranks[order] counts upward from zero.",
    "source": "https://numpy.org/doc/stable/reference/generated/numpy.argsort.html",
    "reference": "Argsort"
}


VISUAL = {
    "title": "What each position means",
    "original": {
        "expression": "ranks",
        "values": [
            1,
            2,
            0
        ],
        "note": "Each entry names a document in sorted order."
    },
    "corrected": {
        "expression": "ranks",
        "values": [
            2,
            0,
            1
        ],
        "note": "Each entry gives the rank of that document."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
