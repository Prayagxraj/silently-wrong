"""The inference switch. Run this file to compare both versions."""

import torch


def original():
    bn = torch.nn.BatchNorm1d(1)
    x = torch.tensor([[2.], [6.]])
    with torch.no_grad():
        y = bn(x)
    print(round(y[0, 0].item(), 1))


def corrected():
    bn = torch.nn.BatchNorm1d(1)
    x = torch.tensor([[2.], [6.]])
    bn.eval()
    with torch.no_grad():
        y = bn(x)
    print(round(y[0, 0].item(), 1))


CASE = {
    "title": "The inference switch",
    "topic": "Inference",
    "goal": "Evaluate using BatchNorm’s initial running mean of 0 and variance of 1. Round to one decimal place.",
    "choices": [
        "-2.0",
        "-1.0",
        "0.0"
    ],
    "observed": "-1.0",
    "expected": "2.0",
    "why": "A new BatchNorm layer starts in training mode. It normalizes the first sample using this batch’s mean of 4 and standard deviation of 2. Disabling gradients leaves training mode unchanged.",
    "guard": "Call eval() before inference when you want stored statistics. Use no_grad() independently to avoid building a gradient graph.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html",
    "reference": "BatchNorm"
}


VISUAL = {
    "title": "Normalized outputs",
    "original": {
        "expression": "y[:, 0]",
        "values": [
            -1.0,
            1.0
        ],
        "note": "Batch statistics center the outputs around zero."
    },
    "corrected": {
        "expression": "y[:, 0]",
        "values": [
            2.0,
            6.0
        ],
        "note": "The initial running statistics preserve the values to four decimals."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
