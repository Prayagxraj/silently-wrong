"""Two crops per image. Run this file to compare both versions."""

import torch


def original():
    y = torch.tensor([0, 1])
    crops = torch.tensor([0, 0, 1, 1])
    labels = y.repeat(2)
    print((labels == crops).sum().item())


def corrected():
    y = torch.tensor([0, 1])
    crops = torch.tensor([0, 0, 1, 1])
    labels = y.repeat_interleave(2)
    print((labels == crops).sum().item())


CASE = {
    "title": "Two crops per image",
    "topic": "Vision",
    "goal": "Label two adjacent crops of each image. The crop order is A, A, B, B.",
    "choices": [
        "2",
        "4",
        "0"
    ],
    "observed": "2",
    "expected": "4",
    "why": "Repeating the whole label vector produces A, B, A, B. Only the first and last positions match the crop order.",
    "guard": "Repeat each label consecutively for grouped crops. Test the output against source IDs after augmentation.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.repeat_interleave.html",
    "reference": "Repeat interleave"
}


VISUAL = {
    "title": "Labels in crop order",
    "original": {
        "expression": "labels",
        "values": [
            0,
            1,
            0,
            1
        ],
        "note": "The labels alternate across crops."
    },
    "corrected": {
        "expression": "labels",
        "values": [
            0,
            0,
            1,
            1
        ],
        "note": "Two adjacent crops now get the same label."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
