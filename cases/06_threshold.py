"""A threshold of 256. Run this file to compare both versions."""

import torch


def original():
    x = torch.tensor([0, 255], dtype=torch.uint8)
    count = (x < 256).sum()
    print(count.item())


def corrected():
    x = torch.tensor([0, 255], dtype=torch.uint8)
    count = (x.to(torch.int32) < 256).sum()
    print(count.item())


CASE = {
    "title": "A threshold of 256",
    "topic": "Precision",
    "goal": "Count all bytes below the mathematical integer 256.",
    "choices": [
        "0",
        "1",
        "2"
    ],
    "observed": "0",
    "expected": "2",
    "why": "In this operation PyTorch compares in uint8. The scalar 256 wraps to 0, so even the zero fails the test. The original tensor contains two valid bytes.",
    "guard": "Widen before a comparison that requires a larger integer range. A converter that promises PyTorch equivalence must instead reproduce the original behavior.",
    "source": "https://docs.pytorch.org/docs/stable/tensor_attributes.html",
    "reference": "PyTorch promotion"
}


VISUAL = {
    "title": "Bytes below the threshold",
    "original": {
        "expression": "x < 256",
        "values": [
            0,
            0
        ],
        "note": "Both comparisons are false. The threshold wrapped."
    },
    "corrected": {
        "expression": "x.to(torch.int32) < 256",
        "values": [
            1,
            1
        ],
        "note": "Both bytes qualify after widening."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
