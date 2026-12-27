"""The longer document vector. Run this file to compare both versions."""

import numpy as np


def original():
    q = np.array([1., 0.])
    docs = np.array([[1., 0.], [5., 12.]])
    scores = docs @ q
    best = "AB"[scores.argmax()]
    print("Tie" if scores[0] == scores[1] else best)


def corrected():
    q = np.array([1., 0.])
    docs = np.array([[1., 0.], [5., 12.]])
    norms = np.linalg.norm(docs, axis=1)
    length = np.linalg.norm(q)
    assert length > 0 and (norms > 0).all()
    scores = (docs @ q) / (norms * length)
    best = "AB"[scores.argmax()]
    print("Tie" if scores[0] == scores[1] else best)


CASE = {
    "title": "The longer document vector",
    "topic": "Retrieval",
    "goal": "Find the document with the closest direction to the query using cosine similarity.",
    "choices": [
        "A",
        "Tie",
        "B"
    ],
    "observed": "B",
    "expected": "A",
    "why": "The raw dot products are 1 and 5. B wins on length. After normalization, A points exactly along the query and B scores only 5/13.",
    "guard": "For cosine retrieval, normalize both vectors and define how to handle zero vectors. A raw dot product is valid when that is your intended metric.",
    "source": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html",
    "reference": "Cosine similarity"
}


VISUAL = {
    "title": "Document scores",
    "original": {
        "expression": "scores",
        "values": [
            1.0,
            5.0
        ],
        "note": "Length pushes B into first place."
    },
    "corrected": {
        "expression": "scores",
        "values": [
            1.0,
            0.3846
        ],
        "note": "A wins once both directions are normalized."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
