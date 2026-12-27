"""When padding wins. Run this file to compare both versions."""

import torch


def original():
    s = torch.tensor([-3., -1., 7.])
    keep = torch.tensor([True, True, False])
    valid = s * keep
    print(valid.max().item())


def corrected():
    s = torch.tensor([-3., -1., 7.])
    keep = torch.tensor([True, True, False])
    valid = s.masked_fill(~keep, -torch.inf)
    print(valid.max().item())


CASE = {
    "title": "When padding wins",
    "topic": "LLMs",
    "goal": "Take the maximum over two real token scores. The last position is padding.",
    "choices": [
        "-1.0",
        "-3.0",
        "0.0"
    ],
    "observed": "0.0",
    "expected": "-1.0",
    "why": "Multiplying the last score by zero leaves a new contender. Zero outranks both real scores, which are negative.",
    "guard": "Fill excluded scores with negative infinity before a maximum. Define a separate policy for all-padding rows.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html",
    "reference": "Masked fill"
}


VISUAL = {
    "title": "Contenders for the maximum",
    "original": {
        "expression": "valid",
        "values": [
            -3.0,
            -1.0,
            0.0
        ],
        "note": "The padding slot at zero wins."
    },
    "corrected": {
        "expression": "valid",
        "values": [
            -3.0,
            -1.0,
            "-inf"
        ],
        "note": "Negative infinity excludes the last slot."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
