"""A perfect language model?. Run this file to compare both versions."""

import torch


def original():
    tokens = torch.tensor([3, 7, 9, 2])
    pred = tokens.clone()
    hits = pred == tokens
    print(f"{hits.float().mean().item():.0%}")


def corrected():
    tokens = torch.tensor([3, 7, 9, 2])
    pred = tokens.clone()
    hits = pred[:-1] == tokens[1:]
    print(f"{hits.float().mean().item():.0%}")


CASE = {
    "title": "A perfect language model?",
    "topic": "LLMs",
    "goal": "Score next-token accuracy for a model that simply copies the current token. These are raw predictions.",
    "choices": [
        "0%",
        "100%",
        "25%"
    ],
    "observed": "100%",
    "expected": "0%",
    "why": "Every prediction equals the token at the same position. Predicting the next token correctly requires matching the following position. This copy model gets all three transitions wrong.",
    "guard": "Compare the first T−1 predictions to the last T−1 labels. Check whether your model already shifts labels internally before computing a loss.",
    "source": "https://huggingface.co/docs/transformers/en/perplexity",
    "reference": "Token shift"
}


VISUAL = {
    "title": "Which predictions match?",
    "original": {
        "expression": "hits",
        "values": [
            1,
            1,
            1,
            1
        ],
        "note": "Every token matches itself."
    },
    "corrected": {
        "expression": "hits",
        "values": [
            0,
            0,
            0
        ],
        "note": "The next-token targets expose three misses."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
