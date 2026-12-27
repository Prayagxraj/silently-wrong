"""Two middle values. Run this file to compare both versions."""

import torch


def original():
    ms = torch.tensor([1., 2., 8., 9.])
    mid = ms.median()
    print(mid.item())


def corrected():
    ms = torch.tensor([1., 2., 8., 9.])
    mid = ms.quantile(0.5, interpolation="linear")
    print(mid.item())


CASE = {
    "title": "Two middle values",
    "topic": "Evaluation",
    "goal": "Report the midpoint of the two middle latencies for this even-sized batch.",
    "choices": [
        "2.0",
        "5.0",
        "8.0"
    ],
    "observed": "2.0",
    "expected": "5.0",
    "why": "For an even number of values, torch.median returns the lower middle element. The two middle values are 2 and 8, whose midpoint is 5.",
    "guard": "Specify the interpolation rule. Use the 0.5 quantile with linear interpolation when the goal is the midpoint.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.median.html",
    "reference": "Median"
}


VISUAL = {
    "title": "Values used for the median",
    "original": {
        "expression": "mid",
        "values": 2.0,
        "note": "Only the lower middle latency contributes."
    },
    "corrected": {
        "expression": "ms.sort().values[1:3]",
        "values": [
            2.0,
            8.0
        ],
        "note": "Both central values contribute equally."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
