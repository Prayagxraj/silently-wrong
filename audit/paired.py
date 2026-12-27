"""Run two small GPT-2 CPU experiments on local, public CNN/DailyMail rows."""

import argparse
import gc
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
)


def overlap(a, b):
    x, y = [re.findall(r"\w+", s.lower()) for s in [a, b]]
    return 2 * sum((Counter(x) & Counter(y)).values()) / (len(x) + len(y))


def main(root):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for f, digest in [
        (
            "model.safetensors",
            "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
        ),
        (
            "tokenizer.json",
            "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        ),
    ]:
        with (root / f).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f)
    tok = GPT2TokenizerFast(tokenizer_file=str(root / "tokenizer.json"))
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    collate = DataCollatorForLanguageModeling(tok, mlm=False)
    rows = json.loads((root / "cnn_dailymail.json").read_text())["rows"][2:14]
    assert len({e["row"]["id"] for e in rows}) == 12 and all(
        not e["truncated_cells"] for e in rows
    )
    data = []
    for entry in rows:
        r = entry["row"]
        item = dict(
            tok(
                "summarise:" + r["article"],
                max_length=512,
                truncation=True,
                padding=True,
            )
        )
        item["labels"] = tok(
            text_target=r["highlights"],
            max_length=128,
            truncation=True,
            padding="max_length",
        )["input_ids"]
        raw = collate([item])
        assert torch.equal(raw["labels"], raw["input_ids"])
        answer = [t for t in item["labels"] if t != tok.pad_token_id]
        prompt = item["input_ids"] + [tok.eos_token_id]
        fixed = {
            "input_ids": torch.tensor([prompt + answer]),
            "labels": torch.tensor([[-100] * len(prompt) + answer]),
        }
        data.append((raw, fixed, torch.tensor([prompt]), tok.decode(answer)))
    print(json.dumps([e["row"]["id"] for e in rows]), flush=True)
    for arm in (0, 1):
        torch.manual_seed(42)
        model = GPT2LMHeadModel.from_pretrained(
            root, local_files_only=True, use_safetensors=True
        )
        opt = torch.optim.AdamW(
            model.parameters(), lr=5e-5, weight_decay=0, foreach=False
        )
        model.train()
        for i, pair in enumerate(data[:8]):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = 5e-5 * (8 - i) / 8
            loss = model(**pair[arm], use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            print(arm, i, loss.item(), flush=True)
            del loss
        opt.zero_grad(set_to_none=True)
        del opt
        model.eval()
        with torch.inference_mode():
            for i, (_, fixed, prompt, ref) in enumerate(data[8:], 10):
                nll = model(**fixed, use_cache=False).loss.item()
                ids = model.generate(
                    prompt,
                    attention_mask=torch.ones_like(prompt),
                    max_new_tokens=40,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                output = tok.decode(ids[0, prompt.size(1) :], skip_special_tokens=True)
                print(
                    json.dumps(
                        {
                            "arm": arm,
                            "row": i,
                            "nll": nll,
                            "unigram_f1": overlap(output, ref),
                            "output": output,
                        }
                    ),
                    flush=True,
                )
        del model
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
