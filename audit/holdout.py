"""Frozen public label-path probes. Uses the same local tokenizer as replay.py."""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

from replay import EOS
from transformers import DataCollatorForLanguageModeling, GPT2TokenizerFast

from preflight import check

# Each pair has an independently specified prompt/reply boundary.
CASES = [
    ("Instruction: Add two and two. Response:", " Four.", 0),
    ("Q: Two plus two?\nA:", " Four." + EOS, 128),
    ("[BOS]Patient: Two plus two?\n    AI:", " Four.[EOS]", 128),
    ("<|startoftext|>Two plus two?", " Four." + EOS, 512),
    ("### Instruction:\nTwo plus two?\n\n### Response:\n", "Four." + EOS, 256),
    ("Instruction: Two plus two?\nAnswer:", " Four. " + EOS, 128),
    ("Q: Two plus two?\nA:", " Four.", 0),
    (
        "You are a legal assistant. Read the question and provide a clear and accurate answer.\n\nQuestion: two plus two\nAnswer:",
        " four",
        512,
    ),
    ("Emotion: happy\nResponse:", " Great!\n", 128),
    ("Human: Two plus two?\n\nAssistant: ", "Four." + EOS, 512),
]


def run(tok, features, start, loss, train_end=None):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        tok.save_pretrained(d / "tok")
        (d / "data").write_text(json.dumps(dict(features, reply_start=start)))
        cfg = {
            "data": "data",
            "tokenizer": "tok",
            "collator": "transformers",
            "loss": loss,
        }
        if train_end is not None:
            cfg["train_end"] = train_end
        (d / "cfg").write_text(json.dumps(cfg))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = check(d / "cfg")
        assert rc in (0, 1)
        return [json.loads(l)["check"] for l in buf.getvalue().splitlines()]


def tokenizer(root):
    tok = GPT2TokenizerFast(tokenizer_file=str(root / "tokenizer.json"))
    tok.pad_token = EOS
    return tok


def main(root):
    for i, (p, a, size) in enumerate(CASES, 1):
        t = tokenizer(root)
        if i == 3:
            t.add_special_tokens(
                {"pad_token": "[PAD]", "bos_token": "[BOS]", "eos_token": "[EOS]"}
            )
        if i == 4:
            t.add_special_tokens(
                {
                    "pad_token": "<|pad|>",
                    "bos_token": "<|startoftext|>",
                    "eos_token": EOS,
                }
            )
        prefix = t.encode(p)
        ids = prefix + t.encode(a)
        if i != 10:
            assert ids == t.encode(p + a)
        k = len(prefix)
        pad = max(0, size - len(ids))
        f = {
            "input_ids": ids + [t.pad_token_id] * pad,
            "attention_mask": [1] * len(ids) + [0] * pad,
        }
        if i == 2:
            f["labels"] = f["input_ids"].copy()
        if i == 10:
            t.padding_side = "left"
            f["labels"] = [-100] * k + ids[k:] + [-100] * pad
        y = DataCollatorForLanguageModeling(t, mlm=False)([f])["labels"][0].tolist()
        expected = []
        if i == 10 and any(v != -100 for v in y[1:k]):
            expected.append("prompt")
        if ids[-1] == t.eos_token_id and y[len(ids) - 1] == -100:
            expected.append("end_masked")
        assert all(v == -100 for v in y[len(ids) :]) and y[k] != -100
        loss = "reply" if i == 10 else "full"
        observed = run(t, f, k, loss)
        print(i, expected, observed, flush=True)
    t = tokenizer(root)
    rows = json.loads((root / "gsm8k.json").read_text())["rows"]
    for e in rows[:2]:
        row = e["row"]
        q = row["question"].strip()
        k = len(t.encode(q))
        for append in (False, True):
            ids = t.encode(q + EOS + row["answer"].strip() + EOS * append)
            f = {"input_ids": ids, "labels": [-100] * k + ids[k:]}
            y = DataCollatorForLanguageModeling(t, mlm=False)([f])["labels"][0].tolist()
            print(
                e["row_idx"],
                append,
                k,
                [(j, y[j]) for j, v in enumerate(ids) if v == t.eos_token_id],
                run(t, f, k + 1, "reply"),
                run(t, f, k + 1, "reply", True),
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
