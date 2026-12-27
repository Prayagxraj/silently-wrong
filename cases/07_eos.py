"""The missing stop token. Run this file to compare both versions."""

import torch


def original():
    ids = torch.tensor([7, 2, 2, 2])
    keep = torch.tensor([True, True, False, False])
    labels = ids.clone()
    labels[ids == 2] = -100
    print((labels != -100).sum().item())


def corrected():
    ids = torch.tensor([7, 2, 2, 2])
    keep = torch.tensor([True, True, False, False])
    labels = ids.clone()
    labels[~keep] = -100
    print((labels != -100).sum().item())


CASE = {
    "title": "The missing stop token",
    "topic": "LLMs",
    "goal": "Keep the real end token in the training labels. The final two positions are padding and share its ID.",
    "choices": [
        "2",
        "3",
        "1"
    ],
    "observed": "1",
    "expected": "2",
    "why": "The real end token and the two padding positions all have ID 2. Masking by ID removes three positions, including the one that should teach the model to stop.",
    "guard": "Keep the original position mask before padding. Set only padding labels to the loss ignore index, here −100.",
    "source": "https://huggingface.co/docs/transformers/en/tasks/language_modeling",
    "reference": "Padding and EOS"
}


VISUAL = {
    "title": "Training labels",
    "original": {
        "expression": "labels",
        "values": [
            7,
            -100,
            -100,
            -100
        ],
        "note": "The end token at position 1 is ignored too."
    },
    "corrected": {
        "expression": "labels",
        "values": [
            7,
            2,
            -100,
            -100
        ],
        "note": "The end token survives. Only the padded positions receive −100."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
