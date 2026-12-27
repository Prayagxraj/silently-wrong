"""The moving teacher. Run this file to compare both versions."""

import torch


def original():
    t = torch.tensor(3., requires_grad=True)
    s = torch.tensor(1., requires_grad=True)
    target = t
    ((s - target) ** 2).backward()
    g = t.grad
    print(None if g is None else g.item())


def corrected():
    t = torch.tensor(3., requires_grad=True)
    s = torch.tensor(1., requires_grad=True)
    target = t.detach()
    ((s - target) ** 2).backward()
    g = t.grad
    print(None if g is None else g.item())


CASE = {
    "title": "The moving teacher",
    "topic": "Training",
    "goal": "Train only the student. Measure whether the teacher received a gradient.",
    "choices": [
        "None",
        "0.0",
        "4.0"
    ],
    "observed": "4.0",
    "expected": "None",
    "why": "The loss connects to both scalars. Its derivative with respect to the teacher is twice the difference between 3 and 1. A fixed target should have no gradient path.",
    "guard": "Detach a fixed target. In a fresh step, verify the teacher gradient stays None while the student gradient exists.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html",
    "reference": "Detach"
}


VISUAL = {
    "title": "Gradients present for teacher and student",
    "original": {
        "expression": "[t.grad is not None, s.grad is not None]",
        "values": [
            1,
            1
        ],
        "note": "Both the teacher and student receive gradients."
    },
    "corrected": {
        "expression": "[t.grad is not None, s.grad is not None]",
        "values": [
            0,
            1
        ],
        "note": "Only the student receives a gradient."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
