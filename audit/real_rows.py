"""Replay public first-rows JSON, one example per batch. No dataset scripts."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from replay import EOS
from transformers import GPT2TokenizerFast

from preflight import check


def probe(root, tok, n, row):
    if n == 2:
        q = row["question"].strip()
        answer = row["answer"].strip()
        features = dict(
            tok(q + EOS + answer, truncation=True, max_length=512, padding=True)
        )
        boundary = len(tok(q)["input_ids"])
        features["labels"] = [-100] * boundary + features["input_ids"][boundary:]
        features["reply_start"] = boundary + 1
    else:
        features = dict(
            tok(
                "summarise:" + row["article"],
                truncation=True,
                max_length=512,
                padding=True,
            )
        )
        features["labels"] = tok(
            text_target=row["highlights"],
            max_length=128,
            truncation=True,
            padding="max_length",
        )["input_ids"]
        features["reply_start"] = len(features["input_ids"])
    (root / "row").write_text(json.dumps(features) + "\n")
    (root / "cfg").write_text(
        json.dumps(
            {
                "data": "row",
                "tokenizer": "tok",
                "collator": "transformers",
                "loss": "reply" if n == 2 else "unknown",
            }
        )
    )
    assert check(root / "cfg") == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    tokenfile = args.folder / "tokenizer.json"
    assert (
        hashlib.sha256(tokenfile.read_bytes()).hexdigest()
        == "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    )
    for n, name in [(2, "gsm8k"), (6, "cnn_dailymail")]:
        tok = GPT2TokenizerFast(tokenizer_file=str(tokenfile))
        tok.pad_token = tok.eos_token
        if n == 6:
            tok.padding_side = "left"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok.save_pretrained(root / "tok")
            rows = json.loads((args.folder / (name + ".json")).read_text())["rows"]
            for i in range(2):
                entry = rows[i]
                assert not entry["truncated_cells"] and entry["row_idx"] == i
                print(
                    json.dumps(
                        {
                            "case": n,
                            "row_idx": i,
                            "sha256": hashlib.sha256(
                                json.dumps(entry["row"], sort_keys=True).encode()
                            ).hexdigest(),
                        }
                    )
                )
                probe(root, tok, n, entry["row"])
