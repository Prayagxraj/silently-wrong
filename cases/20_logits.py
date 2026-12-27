"""A threshold in the wrong units. Run this file to compare both versions."""

import torch


def original():
    z = torch.tensor([-1., 0.2, 1.])
    positive = z >= 0.5
    print(positive.sum().item())


def corrected():
    z = torch.tensor([-1., 0.2, 1.])
    positive = z.sigmoid() >= 0.5
    print(positive.sum().item())


CASE = {
    "title": "A threshold in the wrong units",
    "topic": "Inference",
    "goal": "Count predictions with sigmoid probability at least 0.5. The model returns raw logits.",
    "choices": [
        "1",
        "2",
        "3"
    ],
    "observed": "1",
    "expected": "2",
    "why": "A logit of zero maps to a probability of 0.5. The logit 0.2 already qualifies, but a threshold of 0.5 on the raw outputs rejects it.",
    "guard": "Name the units of every threshold. Check a logit just above zero and one just below it.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.sigmoid.html",
    "reference": "Sigmoid"
}


VISUAL = {
    "title": "Positive predictions",
    "original": {
        "expression": "positive",
        "values": [
            0,
            0,
            1
        ],
        "note": "The middle sample misses the threshold."
    },
    "corrected": {
        "expression": "positive",
        "values": [
            0,
            1,
            1
        ],
        "note": "The middle and last samples cross the probability cutoff."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
