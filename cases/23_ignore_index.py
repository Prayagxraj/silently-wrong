"""An ignored label still counts. Run this file to compare both versions."""

import torch


def original():
    p = torch.full((2, 2), 0.5).log()
    y = torch.tensor([1, -100])
    loss_fn = torch.nn.NLLLoss(reduction="none")
    loss = loss_fn(p, y).mean()
    print(round(loss.item(), 3))


def corrected():
    p = torch.full((2, 2), 0.5).log()
    y = torch.tensor([1, -100])
    loss_fn = torch.nn.NLLLoss(reduction="mean")
    loss = loss_fn(p, y).mean()
    print(round(loss.item(), 3))


CASE = {
    "title": "An ignored label still counts",
    "topic": "LLMs",
    "goal": "Report the mean negative log-likelihood over valid targets. The final target is ignored.",
    "choices": [
        "0.347",
        "0.693",
        "1.386"
    ],
    "observed": "0.347",
    "expected": "0.693",
    "why": "The unreduced loss puts a zero in the ignored slot. A plain mean includes that slot in its divisor. The built-in mean excludes the ignored target.",
    "guard": "Use the loss’s own mean reduction for this unweighted batch. Test that extra ignored labels leave the loss unchanged.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html",
    "reference": "Negative log-likelihood"
}


VISUAL = {
    "title": "Slots in the loss mean",
    "original": {
        "expression": "loss_fn(p, y)",
        "values": [
            0.6931,
            0.0
        ],
        "note": "The ignored slot contributes a zero and counts in the mean."
    },
    "corrected": {
        "expression": "-p[y != -100, y[y != -100]]",
        "values": [
            0.6931
        ],
        "note": "The valid target alone determines the loss."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
