"""Whose probability is it?. Run this file to compare both versions."""

import torch


def original():
    logits = torch.zeros(2, 3)
    p = torch.softmax(logits, dim=0)
    print(round(p[0].sum().item(), 1))


def corrected():
    logits = torch.zeros(2, 3)
    p = torch.softmax(logits, dim=-1)
    print(round(p[0].sum().item(), 1))


CASE = {
    "title": "Whose probability is it?",
    "topic": "Inference",
    "goal": "Compute each sample’s probability distribution over three classes. Report the first row’s sum.",
    "choices": [
        "1.5",
        "1.0",
        "0.5"
    ],
    "observed": "1.5",
    "expected": "1.0",
    "why": "Dimension zero runs down the two samples. Each class assigns half its mass to each sample. Three halves in a row add up to 1.5.",
    "guard": "Normalize along the class axis. Check that each sample sums to one, using an unequal number of samples and classes.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html",
    "reference": "Softmax"
}


VISUAL = {
    "title": "Class probabilities",
    "original": {
        "expression": "p",
        "values": [
            [
                0.5,
                0.5,
                0.5
            ],
            [
                0.5,
                0.5,
                0.5
            ]
        ],
        "note": "Each column sums to one."
    },
    "corrected": {
        "expression": "p",
        "values": [
            [
                0.3333,
                0.3333,
                0.3333
            ],
            [
                0.3333,
                0.3333,
                0.3333
            ]
        ],
        "note": "Each sample gets a row that sums to one before rounding."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
