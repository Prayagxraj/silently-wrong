"""Replay two GSM8K rows with local Qwen3 and SmolLM3 tokenizer directories."""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

from preflight import check


def run(root):
    rows = json.loads((root / "gsm8k.json").read_text())["rows"][:2]
    for name in ["Qwen3-0.6B", "SmolLM3-3B"]:
        path = (root / name).resolve()
        t = AutoTokenizer.from_pretrained(
            path, trust_remote_code=False, local_files_only=True
        )
        samples = []
        for entry in rows:
            q = entry["row"]["question"]
            a = entry["row"]["answer"]
            messages = [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
            text = t.apply_chat_template(
                messages, tokenize=False, enable_thinking=False
            )
            ids = t.apply_chat_template(messages, tokenize=True, enable_thinking=False)
            prefix = t.encode(text[: text.rindex(a)], add_special_tokens=False)
            assert (
                ids[: len(prefix)] == prefix
                and ids[-2] == t.eos_token_id
                and t.decode(ids[-1:]) == "\n"
            )
            samples.append({"input_ids": ids, "reply_start": len(prefix)})
        for mode in ["correct", "masked", "transformers"]:
            features = []
            for s in samples:
                k = s["reply_start"]
                labels = [-100] * k + s["input_ids"][k:]
                if mode == "masked":
                    labels[-2] = -100
                features.append(dict(s, labels=labels) if mode != "transformers" else s)
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                (d / "data").write_text("".join(json.dumps(r) + "\n" for r in features))
                full = mode == "transformers"
                (d / "cfg").write_text(
                    json.dumps(
                        {
                            "tokenizer": str(path),
                            "data": "data",
                            "loss": "full" if full else "reply",
                            "collator": "transformers" if full else "trl",
                            "train_end": True,
                        }
                    )
                )
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = check(d / "cfg")
                findings = [
                    (json.loads(l)["row"], json.loads(l)["check"])
                    for l in buf.getvalue().splitlines()
                ]
                expected = mode == "masked" or (
                    full and t.pad_token_id == t.eos_token_id
                )
                print(name, mode, rc, findings, flush=True)
                assert rc == int(expected) and findings == (
                    [(1, "end_masked"), (2, "end_masked")] if expected else []
                )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
