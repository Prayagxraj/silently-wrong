"""Audit the loss targets of unpacked, single-reply causal SFT batches."""

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

PUZZLES = "https://github.com/Prayagxraj/silently-wrong/blob/main/PLAY.md#case-"
RULES = {
    "reply_discarded": (
        "23",
        "The separately supplied reply labels were replaced by input IDs. No reply remains in the sequence.",
        "Append the reply, mask the prompt and padding, and use a collator that preserves aligned labels.",
    ),
    "empty_reply": (
        "23",
        "No reply content was supplied to supervise.",
        "Verify the token boundary or skip intentionally empty replies.",
    ),
    "end_unclear": (
        "07",
        "The specified end token is absent at the reply boundary. Its loss cannot be checked.",
        "Verify end_token_id and the exported template.",
    ),
    "end_masked": (
        "07",
        "The model gets no stop signal.",
        "Keep the real end label. Mask padding by position.",
    ),
    "padding": (
        "07",
        "Padding contributes to loss.",
        "Set labels at attention_mask=0 to -100.",
    ),
    "prompt": (
        "23",
        "The model learns to reproduce the prompt.",
        "Mask prompt labels with -100 or enable completion-only loss.",
    ),
    "reply_masked": (
        "23",
        "No reply content contributes to loss.",
        "Check the completion boundary and preserve reply labels.",
    ),
    "reply_truncated": (
        "08",
        "Truncation removed the reply.",
        "Shorten the prompt or raise max_length.",
    ),
    "end_truncated": (
        "07",
        "Truncation removed the stop signal.",
        "Reserve room for the final end token.",
    ),
}


@dataclass
class Sample:
    row: int
    features: dict
    attention: list
    start: int
    end: int | None
    length: int


def prepare(row, data, tok, cfg):
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    if "input_ids" in data and cfg.get("append_eos"):
        raise ValueError("append_eos is only for text pairs")
    if "input_ids" not in data:
        if set(data) != {"prompt", "completion"} or not all(
            isinstance(v, str) for v in data.values()
        ):
            raise ValueError("expected prompt and completion strings")
        prompt = tok.encode(data["prompt"], add_special_tokens=False)
        ids = tok.encode(data["prompt"] + data["completion"], add_special_tokens=False)
        if ids[: len(prompt)] != prompt:
            raise ValueError(
                "tokenization crosses the boundary. Supply pretokenized input_ids and reply_start"
            )
        if cfg.get("append_eos", False) and ids[len(prompt) :][-1:] != [
            tok.eos_token_id
        ]:
            if tok.eos_token_id is None:
                raise ValueError("tokenizer has no EOS")
            ids.append(tok.eos_token_id)
        data = {"input_ids": ids, "reply_start": len(prompt)}
    ids = data["input_ids"]
    vocab_size = len(tok)
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(x) is not int or not 0 <= x < vocab_size for x in ids)
    ):
        raise ValueError("invalid input_ids")
    start = data.get("reply_start")
    attention = data.get("attention_mask", [1] * len(ids))
    if (
        not isinstance(attention, list)
        or len(attention) != len(ids)
        or any(type(x) is not int or x not in (0, 1) for x in attention)
    ):
        raise ValueError("invalid attention_mask")
    length = sum(attention)
    if not length or attention != sorted(attention, reverse=True):
        raise ValueError("only nonempty right-padded samples are supported")
    if type(start) is not int or not 0 <= start <= length:
        raise ValueError("reply_start must be a token offset in the original row")
    end_id = cfg.get("end_token_id", tok.eos_token_id)
    # Some chat templates leave a newline after the assistant's end marker.
    # Keep the suffix in the batch, but exclude it from reply supervision.
    end = None
    for i in range(length - 1, start - 1, -1):
        if ids[i] == end_id:
            if (
                i == length - 1
                or tok.decode(
                    ids[i + 1 : length],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ).isspace()
            ):
                end = i
            break
    limit = cfg.get("max_length", len(ids))
    features = {"input_ids": ids[:limit]}
    if cfg["collator"] == "trl":
        for key in ("labels", "completion_mask", "assistant_masks"):
            if key in data:
                values = data[key]
                if not isinstance(values, list) or len(values) != len(ids):
                    raise ValueError(f"invalid {key}")
                if key == "labels":
                    if any(
                        type(x) is not int or (x != -100 and not 0 <= x < vocab_size)
                        for x in values
                    ):
                        raise ValueError("invalid labels")
                elif any(type(x) is not int or x not in (0, 1) for x in values):
                    raise ValueError(f"invalid {key}")
                features[key] = values[:limit]
        if cfg.get("make_completion_mask", False):
            features.setdefault(
                "completion_mask",
                [int(start <= i < length) for i in range(len(ids[:limit]))],
            )
    else:
        features["attention_mask"] = attention[:limit]
        if "labels" in data:
            labels = data["labels"]
            if (
                not isinstance(labels, list)
                or not labels
                or any(
                    type(x) is not int or (x != -100 and not 0 <= x < vocab_size)
                    for x in labels
                )
            ):
                raise ValueError("invalid labels")
            if len(labels) != len(ids) and start != length:
                raise ValueError("unaligned labels require a prompt-only input")
            if start == length and limit < length:
                raise ValueError(
                    "export the truncated prompt before supplying separate targets"
                )
            features["labels"] = labels if start == length else labels[:limit]
    unknown = set(data) - {"input_ids", "reply_start", "attention_mask"} - set(features)
    if unknown:
        raise ValueError(f"unsupported row fields {sorted(unknown)}")
    return Sample(row, features, attention[:limit], start, end, length)


def inspect_batch(samples, collator, tok, cfg):
    if any(s.features.keys() != samples[0].features.keys() for s in samples):
        raise ValueError("inconsistent fields within a batch")
    batch = collator([s.features for s in samples])
    for n, s in enumerate(samples):
        ids = batch["input_ids"][n].tolist()
        labels = batch["labels"][n].tolist()
        mask = batch["attention_mask"][n].tolist()
        pad = len(ids) - len(s.attention)
        offset = (
            pad
            if cfg["collator"] == "transformers" and tok.padding_side == "left"
            else 0
        )
        if ids[offset : offset + len(s.attention)] != s.features["input_ids"]:
            raise ValueError("collator changed token order")
        # Preserve pre-existing padding even when TRL rebuilds attention from lengths.
        real = {
            i + offset
            for i, flag in enumerate(s.attention)
            if flag and mask[i + offset]
        }
        # Causal LM loss pairs logits[:-1] with labels[1:].
        trained = {i for i, value in enumerate(labels) if i and value != -100}
        start = offset + s.start
        stop = offset + (s.end if s.end is not None else s.length)
        reply = {i for i in real if start <= i < stop}
        intent = cfg.get("loss", "unknown")
        findings = []
        if trained - real:
            findings.append(("padding", "error", trained - real))
        prompt = {i for i in trained & real if i < start}
        supplied = s.features.get("labels")
        discarded = False
        if cfg["collator"] == "transformers" and supplied is not None and start == stop:
            # Ignore target padding on either side. A copied or selectively
            # masked input is not evidence of a distinct answer.
            target = [v for v in supplied if v not in (-100, tok.pad_token_id)]
            aligned = len(supplied) == len(s.features["input_ids"]) and all(
                a in (-100, b) for a, b in zip(supplied, s.features["input_ids"])
            )
            effective = [labels[i] for i in sorted(real) if labels[i] != -100]
            if target and not aligned and target != effective and intent != "full":
                findings.append(("reply_discarded", "error", prompt))
                discarded = True
        if prompt and intent != "full" and not discarded:
            findings.append(
                ("prompt", "error" if intent == "reply" else "warning", prompt)
            )
        if start < stop and not reply:
            findings.append(("reply_truncated", "error", set()))
        elif reply and not trained.intersection(reply):
            findings.append(("reply_masked", "error", reply))
        elif start == stop and not discarded:
            findings.append(("empty_reply", "warning", set()))
        if reply and s.end is None and cfg.get("train_end"):
            findings.append(("end_unclear", "warning", set()))
        if (
            reply
            and s.end is not None
            and cfg.get("train_end") is not False
            and stop not in trained
        ):
            rule = "end_masked" if stop in real else "end_truncated"
            findings.append(
                (rule, "error" if cfg.get("train_end") else "warning", {stop} & real)
            )
        for rule, severity, positions in findings:
            case, why, fix = RULES[rule]
            trace = [
                {
                    "index": i,
                    "id": token,
                    "token": tok.decode([token], skip_special_tokens=False),
                    "label": labels[i],
                    "attention": mask[i],
                    "padding": i not in real,
                    "flag": i in positions,
                }
                for i, token in enumerate(ids)
            ]
            evidence = {}
            if discarded:
                evidence["supplied_labels"] = supplied
                evidence["discarded_reply"] = tok.decode(target)
            yield {
                **evidence,
                "row": s.row,
                "severity": severity,
                "check": rule,
                "tokens": trace,
                "reply_start": s.start,
                "original_length": s.length,
                "why": why,
                "fix": fix,
                "puzzle": PUZZLES + case,
            }


def _check(path):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    allowed = {
        "tokenizer",
        "data",
        "collator",
        "loss",
        "train_end",
        "end_token_id",
        "append_eos",
        "max_length",
        "batch_size",
        "completion_only_loss",
        "make_completion_mask",
    }
    if (
        not isinstance(cfg, dict)
        or set(cfg) - allowed
        or not {"tokenizer", "data", "collator"} <= cfg.keys()
    ):
        raise ValueError("missing required or unknown config keys")
    if cfg.get("loss", "unknown") not in ("unknown", "reply", "full"):
        raise ValueError("loss must be reply, full or unknown")
    for key in (
        "append_eos",
        "train_end",
        "completion_only_loss",
        "make_completion_mask",
    ):
        if key in cfg and type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("batch_size", "max_length"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 1):
            raise ValueError(f"{key} must be positive")
    directory = path.parent / cfg["tokenizer"]
    if not directory.is_dir():
        raise ValueError("provide a local tokenizer directory")
    tok = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    if tok.pad_token_id is None:
        raise ValueError("save the tokenizer with the training pad token configured")
    if "end_token_id" in cfg and (
        type(cfg["end_token_id"]) is not int or not 0 <= cfg["end_token_id"] < len(tok)
    ):
        raise ValueError("invalid end_token_id")
    if cfg["collator"] == "trl":
        from trl.trainer.sft_trainer import (
            DataCollatorForLanguageModeling as SFTCollator,
        )

        legacy_masks = (
            "completion_only_loss" in inspect.signature(SFTCollator).parameters
        )
        options = {}
        if legacy_masks:
            options["completion_only_loss"] = cfg.get("completion_only_loss", True)
        elif {"make_completion_mask", "completion_only_loss"} & cfg.keys():
            raise ValueError("this TRL version requires precomputed labels")
        collator = SFTCollator(pad_token_id=tok.pad_token_id, **options)
    elif (
        cfg["collator"] == "transformers"
        and not {"completion_only_loss", "make_completion_mask"} & cfg.keys()
    ):
        collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
    else:
        raise ValueError("choose trl or transformers with compatible options")
    pending = []
    count = 0
    errors = warnings = 0

    def audit():
        nonlocal errors, warnings
        if (
            cfg["collator"] == "trl"
            and not legacy_masks
            and any(
                {"completion_mask", "assistant_masks"} & s.features.keys()
                for s in pending
            )
        ):
            raise ValueError("this TRL version requires precomputed labels")
        for finding in inspect_batch(pending, collator, tok, cfg):
            print(json.dumps(finding, ensure_ascii=False))
            if finding["severity"] == "error":
                errors += 1
            else:
                warnings += 1
        pending.clear()

    with (path.parent / cfg["data"]).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                pending.append(prepare(number, json.loads(line), tok, cfg))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"row {number}: {exc}") from exc
            count += 1
            if len(pending) == cfg.get("batch_size", 8):
                audit()
    if pending:
        audit()
    if not count:
        raise ValueError("empty dataset")
    status = "FAIL" if errors else "WARN" if warnings else "PASS"
    print(
        f"{status}: {count} row{'s' if count != 1 else ''}, {errors} error{'s' if errors != 1 else ''}, {warnings} warning{'s' if warnings != 1 else ''}",
        file=sys.stderr,
    )
    return int(bool(errors))


def check(path):
    try:
        return _check(path)
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        KeyError,
        IndexError,
        OverflowError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        print(f"SKIPPED: audit incomplete: {exc}", file=sys.stderr)
        return 2


def main():
    parser = argparse.ArgumentParser(prog="preflight")
    parser.add_argument("command", choices=["check"])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    return check(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
