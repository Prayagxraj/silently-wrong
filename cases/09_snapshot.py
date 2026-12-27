"""Yesterday’s weights. Run this file to compare both versions."""

import torch


def original():
    w = torch.tensor([7.], requires_grad=True)
    saved = w.detach()
    with torch.no_grad():
        w.zero_()
    print(saved.item())


def corrected():
    w = torch.tensor([7.], requires_grad=True)
    saved = w.detach().clone()
    with torch.no_grad():
        w.zero_()
    print(saved.item())


CASE = {
    "title": "Yesterday’s weights",
    "topic": "Training",
    "goal": "Keep a snapshot of a parameter before an in-place update.",
    "choices": [
        "0.0",
        "7.0",
        "None"
    ],
    "observed": "0.0",
    "expected": "7.0",
    "why": "detach() stops gradient tracking but shares the tensor’s storage. When the update writes zero to the parameter, the snapshot sees that same zero.",
    "guard": "Clone the detached value when you need an independent copy. Test the snapshot after a real in-place update.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html",
    "reference": "Detach"
}


VISUAL = {
    "title": "Live and saved weights",
    "original": {
        "expression": "[w.item(), saved.item()]",
        "values": [
            0.0,
            0.0
        ],
        "note": "Both values change together."
    },
    "corrected": {
        "expression": "[w.item(), saved.item()]",
        "values": [
            0.0,
            7.0
        ],
        "note": "The saved value stays at seven."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
