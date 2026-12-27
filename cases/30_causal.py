"""A glimpse of the future. Run this file to compare both versions."""

import torch


def original():
    grid = torch.ones(3, 3, dtype=torch.bool)
    allowed = torch.tril(grid, diagonal=1)
    print(allowed[0].sum().item())


def corrected():
    grid = torch.ones(3, 3, dtype=torch.bool)
    allowed = torch.tril(grid, diagonal=0)
    print(allowed[0].sum().item())


CASE = {
    "title": "A glimpse of the future",
    "topic": "LLMs",
    "goal": "Build a causal allow mask for three tokens. Count how many keys the first query can see, including itself.",
    "choices": [
        "3",
        "2",
        "1"
    ],
    "observed": "2",
    "expected": "1",
    "why": "A diagonal offset of one keeps the first superdiagonal. The first query can read token 1, and the second can read token 2. Both can peek at a future token.",
    "guard": "Check every row against the rule key index ≤ query index. With no cached prefix, row i must allow exactly i + 1 keys.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.tril.html",
    "reference": "Lower triangle"
}


VISUAL = {
    "title": "Tokens each query can see",
    "original": {
        "expression": "allowed",
        "values": [
            [
                1,
                1,
                0
            ],
            [
                1,
                1,
                1
            ],
            [
                1,
                1,
                1
            ]
        ],
        "note": "Two cells above the diagonal leak a future token."
    },
    "corrected": {
        "expression": "allowed",
        "values": [
            [
                1,
                0,
                0
            ],
            [
                1,
                1,
                0
            ],
            [
                1,
                1,
                1
            ]
        ],
        "note": "The rightmost allowed cell in every row sits on the diagonal."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
