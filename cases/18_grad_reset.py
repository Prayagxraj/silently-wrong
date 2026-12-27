"""A gradient from yesterday. Run this file to compare both versions."""

import torch


def original():
    w = torch.tensor(2., requires_grad=True)
    (w ** 2).backward()
    before = 0. if w.grad is None else w.grad.item()
    (3 * w).backward()
    print(w.grad.item())


def corrected():
    w = torch.tensor(2., requires_grad=True)
    (w ** 2).backward()
    w.grad = None
    before = 0. if w.grad is None else w.grad.item()
    (3 * w).backward()
    print(w.grad.item())


CASE = {
    "title": "A gradient from yesterday",
    "topic": "Training",
    "goal": "Measure only the second loss gradient with respect to w. The two measurements are independent.",
    "choices": [
        "4.0",
        "7.0",
        "3.0"
    ],
    "observed": "7.0",
    "expected": "3.0",
    "why": "The first derivative is 2w, which gives 4. The next backward pass adds 3 to the existing gradient buffer.",
    "guard": "Clear the gradient between independent measurements. Keep it only for deliberate accumulation.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html",
    "reference": "Backward"
}


VISUAL = {
    "title": "Gradient before and after backward",
    "original": {
        "expression": "[before, w.grad.item()]",
        "values": [
            4.0,
            7.0
        ],
        "note": "The old gradient survives and the second adds 3."
    },
    "corrected": {
        "expression": "[before, w.grad.item()]",
        "values": [
            0.0,
            3.0
        ],
        "note": "Clearing the buffer isolates the second gradient."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
