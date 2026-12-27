"""A gradient from yesterday. Run this file to compare both versions."""

import torch


def original():
    w = torch.tensor(2., requires_grad=True)
    (w ** 2).backward()
    (3 * w).backward()
    print(w.grad.item())


def corrected():
    w = torch.tensor(2., requires_grad=True)
    (w ** 2).backward()
    w.grad = None
    (3 * w).backward()
    print(w.grad.item())


CASE = {
    "title": "A gradient from yesterday",
    "topic": "Training",
    "goal": "Measure only the second loss gradient with respect to w. The two measurements are independent.",
    "choices": [
        "4.0",
        "7.0",
        "6.0"
    ],
    "observed": "7.0",
    "expected": "3.0",
    "why": "The first derivative is 2w, which gives 4. The next backward pass adds 3 to the existing gradient buffer.",
    "guard": "Clear the gradient between independent measurements. Keep it only for deliberate accumulation.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html",
    "reference": "Backward"
}


VISUAL = {
    "title": "First loss derivative and final gradient",
    "original": {
        "expression": "[(2*w).item(), w.grad.item()]",
        "values": [
            4.0,
            7.0
        ],
        "note": "The first loss contributes 4. The second backward pass adds 3, leaving 7 in w.grad."
    },
    "corrected": {
        "expression": "[(2*w).item(), w.grad.item()]",
        "values": [
            4.0,
            3.0
        ],
        "note": "The first derivative is still 4. Clearing w.grad discards it, so the final gradient is 3."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
