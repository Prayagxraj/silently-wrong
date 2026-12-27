"""The diluted embedding. Run this file to compare both versions."""

import torch


def original():
    x = torch.tensor([2., 6., 0., 0.])
    keep = torch.tensor([1, 1, 0, 0]).bool()
    pooled = x.mean()
    print(pooled.item())


def corrected():
    x = torch.tensor([2., 6., 0., 0.])
    keep = torch.tensor([1, 1, 0, 0]).bool()
    assert keep.any()
    pooled = x[keep].mean()
    print(pooled.item())


CASE = {
    "title": "The diluted embedding",
    "topic": "Retrieval",
    "goal": "Average the two real token values. Both zero positions are padding.",
    "choices": [
        "4.0",
        "2.0",
        "8.0"
    ],
    "observed": "2.0",
    "expected": "4.0",
    "why": "The padding contributes nothing to the sum, yet it doubles the divisor from two to four. The pooled value shrinks by half.",
    "guard": "Use the valid-token count as the divisor. Appending padding should leave the pooled vector unchanged.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.mean.html",
    "reference": "Tensor mean"
}


VISUAL = {
    "title": "Tokens in the divisor",
    "original": {
        "expression": "x",
        "values": [
            2.0,
            6.0,
            0.0,
            0.0
        ],
        "note": "Four entries count toward the mean."
    },
    "corrected": {
        "expression": "x[keep]",
        "values": [
            2.0,
            6.0
        ],
        "note": "Only the two real tokens count."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
