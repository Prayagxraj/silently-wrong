"""The last token moved. Run this file to compare both versions."""

import torch


def original():
    ids = torch.tensor([0, 0, 7, 9])
    mask = (ids != 0).long()
    last = mask.sum() - 1
    print(ids[last].item())


def corrected():
    ids = torch.tensor([0, 0, 7, 9])
    mask = (ids != 0).long()
    assert mask.any()
    last = len(ids) - 1 - mask.flip(0).argmax()
    print(ids[last].item())


CASE = {
    "title": "The last token moved",
    "topic": "LLMs",
    "goal": "Read the last real token from a left-padded sequence. Zero marks padding.",
    "choices": [
        "9",
        "0",
        "7"
    ],
    "observed": "0",
    "expected": "9",
    "why": "There are two real tokens, but they occupy indices 2 and 3. Subtracting one from the count points to index 1. Reversing the mask finds the last valid position even with left padding.",
    "guard": "Use positions to find the last token. Test left padding, right padding and an empty sequence.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.argmax.html",
    "reference": "Argmax"
}


VISUAL = {
    "title": "Selected token position",
    "original": {
        "expression": "torch.arange(len(ids)) == last",
        "values": [
            0,
            1,
            0,
            0
        ],
        "note": "Index 1 holds padding."
    },
    "corrected": {
        "expression": "torch.arange(len(ids)) == last",
        "values": [
            0,
            0,
            0,
            1
        ],
        "note": "Index 3 contains the final real token."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
