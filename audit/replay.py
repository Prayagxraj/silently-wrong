"""Offline collator replay. Only data, never code, is read from outside the checkout."""

import argparse
import contextlib
import hashlib
import io
import json
import tempfile
from pathlib import Path

import torch
from transformers import DataCollatorForLanguageModeling, GPT2TokenizerFast
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as Preserve

from preflight import check

EOS = "<|endoftext|>"
Q = "What is two plus two?"
A = "Four."
CTX = "Two plus two is four."
COURTESY = (
    " That is a great question. Four. Let me know if you have any other questions."
)
# Prompt, reply, padding length (negative means dynamic), input label policy.
# Prefix and reply concatenate verbatim. Spaces that merge with reply text belong to it.
CASES = [
    (f"<recipe_generation> {Q} <recipe_generation>", " " + A, 128, "mask"),
    (Q + EOS, A, -512, "separator"),
    (
        "Skill Level: Beginner\nOriginal Text: cat\nTyped Text: car\nFeedback:\n",
        "<BOS_FB>\n- Check the final letter.\n<EOS_FB>",
        192,
        "mask",
    ),
    ("\n\nHuman: " + Q + "\n\nAssistant:", " " + A, 512, "assistant"),
    (Q, A, 128, "separate"),
    ("summarise:" + CTX, A, -512, "separate"),
    (Q + "\n", A, -512, "plain"),
    ("You: " + Q + " Bot:", " " + A, 128, "tensor"),
    (
        "Patient: " + Q + "\nDoctor:",
        " "
        + A
        + "\nDisclaimer: This response is for informational purposes only and does not replace professional medical advice.",
        256,
        "plain",
    ),
    ("User: " + Q + "\nAssistant:", " " + A, -256, "plain"),
    ("User: " + Q + "\nAssistant:", " " + A, 256, "plain"),
    (
        "Instruction: Explain the cancellation policy.\nResponse:",
        " Please cancel at least 24 hours before the appointment.",
        128,
        "plain",
    ),
    ("Q: " + Q + "\nA:", COURTESY, 256, "copy"),
    (f"Context: {CTX} Question: {Q} Answer:", " " + A, 512, "plain"),
    ("Q: " + Q + " A:", " " + A + "\n", 128, "no_attention"),
    ("Question: " + Q + "\nAnswer:", COURTESY, 256, "plain"),
    (
        "Q: What is RAG? A:",
        " RAG stands for Retrieval Augmented Generation. It retrieves relevant documents and injects them into the LLM prompt as context to reduce hallucination.",
        128,
        "copy",
    ),
    (f"Question: {Q}\nContext: {CTX}\nAnswer:", " " + A, 128, "copy"),
    ("Q: " + Q + " A:", " " + A, 1024, "plain"),
    ("User: " + Q + "\nAssistant:", " I cannot answer that.", -128, "copy"),
]


def replay(n, tokenizer_file, folder, trace):
    prompt, reply, size, policy = CASES[n - 1]
    tok = GPT2TokenizerFast(tokenizer_file=str(tokenizer_file))
    tok.pad_token = tok.eos_token
    if n == 1:
        tok.add_tokens(["<recipe_generation>"])
    if n == 3:
        tok.add_special_tokens({"additional_special_tokens": ["<BOS_FB>", "<EOS_FB>"]})
    if n == 6:
        tok.padding_side = "left"
    tok.save_pretrained(folder / "tok")
    separate = policy == "separate"
    masked = policy in {"mask", "separator", "assistant"}
    text = prompt if separate else prompt + reply
    tokens = dict(
        tok(
            text,
            truncation=True,
            max_length=abs(size),
            padding="max_length" if size > 0 else True,
        )
    )
    start = len(tok.encode(prompt))
    ids = tokens["input_ids"]
    active = sum(tokens["attention_mask"])
    assert ids[:start] == tok.encode(prompt) and active == len(tok.encode(text))
    raw = dict(tokens)
    if separate:
        raw["labels"] = tok(
            reply, padding="max_length", max_length=128, truncation=True
        )["input_ids"]
    elif masked:
        boundary = start - int(policy == "separator")
        raw["labels"] = [-100] * boundary + ids[boundary:]
        if policy == "assistant":
            raw["labels"] = [
                -100 if v == tok.pad_token_id else v for v in raw["labels"]
            ]
    elif policy in {"copy", "no_attention"}:
        raw["labels"] = ids.copy()
        if policy == "no_attention":
            del raw["attention_mask"]

    collate = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
    original = collate([torch.tensor(ids) if policy == "tensor" else raw])
    # Step 2 accepts IDs and attention only. Prove that normalization leaves
    # the effective labels unchanged, including when the source passed labels.
    normalized = collate([tokens])
    for key in ("input_ids", "labels"):
        assert torch.equal(original[key], normalized[key])
    labels = original["labels"][0].tolist()
    supervised = [i for i in range(1, start) if labels[i] != -100]
    if masked:
        assert supervised and all(raw["labels"][i] == -100 for i in supervised)
    if separate:
        other = dict(
            raw,
            labels=tok("Nine.", padding="max_length", max_length=128, truncation=True)[
                "input_ids"
            ],
        )
        assert raw["labels"] != other["labels"]
        assert torch.equal(original["labels"], collate([other])["labels"])
    if not (masked or separate):
        assert all(labels[i] == ids[i] for i in range(1, active))
        assert all(v == -100 for v in labels[active:])

    def run(features, collator, loss):
        (folder / "row.jsonl").write_text(
            json.dumps(dict(features, reply_start=start)) + "\n"
        )
        config = folder / "config.yaml"
        config.write_text(
            json.dumps(
                {
                    "tokenizer": "tok",
                    "data": "row.jsonl",
                    "collator": collator,
                    "loss": loss,
                }
            )
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = check(config)
        return rc, [json.loads(line) for line in buf.getvalue().splitlines()]

    rc, events = run(
        raw if masked or separate else tokens,
        "transformers",
        "reply" if masked else "unknown" if separate else "full",
    )
    if events:
        assert [t["label"] for t in events[0]["tokens"]] == labels
    expected = ["reply_discarded"] if separate else ["prompt"] if masked else []
    assert [e["check"] for e in events] == expected and rc == int(masked or separate)
    if separate or masked:
        trl_raw = Preserve(pad_token_id=tok.pad_token_id)([raw])
        before = trl_raw["labels"][0].tolist()
        assert before == raw["labels"]
        if separate:
            assert len(before) != len(ids) or active == start
        else:
            assert not any(before[i] != -100 for i in supervised)
        print(
            f"{n:02} TRL raw: {len(ids)} inputs, {len(before)} labels, "
            f"{sum(v != -100 for v in before[active:])} unmasked prepad positions"
            if len(ids) == len(before)
            else f"{n:02} TRL raw: length mismatch {len(ids)}/{len(before)}"
        )
        fixed_ids = ids[:active] + (tok.encode(reply) if separate else [])
        fixed = {"input_ids": fixed_ids, "labels": [-100] * start + fixed_ids[start:]}
        assert run(fixed, "trl", "reply") == (0, [])
        fixed_labels = Preserve(pad_token_id=tok.pad_token_id)([fixed])["labels"][
            0
        ].tolist()
        assert fixed_labels[:start] == [-100] * start and fixed_labels[
            start:
        ] == tok.encode(reply)
    print(
        f"{n:02} active={active} prompt_targets={len(supervised)} reply_targets={sum(v != -100 for v in labels[start:active])} exit={rc} checks={','.join(expected) or '-'}"
    )
    if trace:
        print(
            json.dumps({"before": raw.get("labels"), "after": labels, "events": events})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--case", type=int, choices=range(1, 21))
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable replay checks")
    assert (
        hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
        == "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    )
    for index in [args.case] if args.case else range(1, 21):
        with tempfile.TemporaryDirectory() as tmp:
            replay(index, args.tokenizer, Path(tmp), args.trace)
