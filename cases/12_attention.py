"""Attention to padding. Run this file to compare both versions."""

import torch
import torch.nn.functional as F


def original():
    q = torch.zeros(1, 1, 1, 1)
    k = torch.zeros(1, 1, 3, 1)
    v = torch.tensor([2., 6., 99.]).view_as(k)
    pad = torch.tensor([[False, False, True]])
    y = F.scaled_dot_product_attention(
        q, k, v, attn_mask=pad
    )
    print(round(y.item(), 1))


def corrected():
    q = torch.zeros(1, 1, 1, 1)
    k = torch.zeros(1, 1, 3, 1)
    v = torch.tensor([2., 6., 99.]).view_as(k)
    pad = torch.tensor([[False, False, True]])
    y = F.scaled_dot_product_attention(
        q, k, v, attn_mask=~pad
    )
    print(round(y.item(), 1))


CASE = {
    "title": "Attention to padding",
    "topic": "LLMs",
    "goal": "Average the two real values with equal attention. The last key is padding.",
    "choices": [
        "2.7",
        "35.7",
        "99.0"
    ],
    "observed": "99.0",
    "expected": "4.0",
    "why": "The boolean mask passed to scaled_dot_product_attention uses True for positions that may participate. The code lets only the padded value through. The zero logits otherwise give all allowed keys equal weight.",
    "guard": "Convert padding flags to an allow mask when calling this API. Use a conspicuous padding value in tests so a reversed mask stands out.",
    "source": "https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html",
    "reference": "Attention"
}


VISUAL = {
    "title": "Keys allowed to participate",
    "original": {
        "expression": "pad",
        "values": [
            [
                0,
                0,
                1
            ]
        ],
        "note": "Only the padding key passes."
    },
    "corrected": {
        "expression": "~pad",
        "values": [
            [
                1,
                1,
                0
            ]
        ],
        "note": "The first two keys share the attention."
    }
}


if __name__ == "__main__":
    print("Original", end="  ")
    original()
    print("Fixed", end="     ")
    corrected()
