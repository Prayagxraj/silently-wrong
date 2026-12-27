"""The second softmax. Run this file to compare both versions."""

import torch


def original():
    logits = torch.tensor([[2., 0.]])
    y = torch.tensor([0])
    x = logits.softmax(dim=1)
    loss = torch.nn.CrossEntropyLoss()(x, y)
    print(round(loss.item(), 3))


def corrected():
    logits = torch.tensor([[2., 0.]])
    y = torch.tensor([0])
    x = logits
    loss = torch.nn.CrossEntropyLoss()(x, y)
    print(round(loss.item(), 3))


CASE = {
    "title": "The second softmax",
    "topic": "Training",
    "goal": "Compute cross-entropy from the raw model scores for the correct class, class 0.",
    "choices": [
        "0.119",
        "0.693",
        "0.383"
    ],
    "observed": "0.383",
    "expected": "0.127",
    "why": "CrossEntropyLoss applies log-softmax internally. Feeding in probabilities compresses a two-point logit gap to about 0.762 before that step. The correct class pays a larger loss.",
    "guard": "Pass raw logits to this loss. Check a two-class example by taking the negative log of the correct class probability.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html",
    "reference": "Cross entropy"
}


VISUAL = {
    "title": "Probabilities used by the loss",
    "original": {
        "expression": "x.softmax(dim=1)[0]",
        "values": [
            0.6817,
            0.3183
        ],
        "note": "The extra softmax weakens class 0."
    },
    "corrected": {
        "expression": "x.softmax(dim=1)[0]",
        "values": [
            0.8808,
            0.1192
        ],
        "note": "The loss sees the full logit gap."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
