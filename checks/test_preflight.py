import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from preflight import check


def tokenizer(family):
    model, trainer = {
        "BPE": (models.BPE(), trainers.BpeTrainer),
        "WordPiece": (models.WordPiece(), trainers.WordPieceTrainer),
        "Unigram": (models.Unigram(), trainers.UnigramTrainer),
    }[family]
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.train_from_iterator(
        ["hello world answer", "hello reply yes"] * 10,
        trainer(
            vocab_size=40,
            special_tokens=["<pad>", "<end>", "<unk>"],
            show_progress=False,
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<end>",
        unk_token="<unk>",
    )


class Batches(unittest.TestCase):
    def test_families(self):
        for family in ("BPE", "WordPiece", "Unigram"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                self.exercise(tokenizer(family), Path(tmp))

    def exercise(self, tok, root):
        eos, pad = tok.eos_token_id, tok.pad_token_id
        a, b, c = tok.encode("h")[0], tok.encode("w")[0], tok.encode("a")[0]
        ids = [a, b, c, eos]
        row = {"input_ids": ids, "reply_start": 2}
        longer = {"input_ids": [a, b, c, c, eos], "reply_start": 2}
        config = root / "config.yaml"

        def run(rows, expected, **kwargs):
            tok.save_pretrained(root / "tok")
            settings = {
                "tokenizer": "tok",
                "data": "rows.jsonl",
                "collator": "trl",
                "loss": "reply",
                "train_end": True,
            }
            settings.update(kwargs)
            if settings["train_end"] is None:
                del settings["train_end"]
            config.write_text(yaml.safe_dump(settings))
            (root / "rows.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            out = io.StringIO()
            with (
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = check(config)
            events = [json.loads(line) for line in out.getvalue().splitlines()]
            self.assertEqual(
                [(f["row"], f["check"], f["severity"]) for f in events], expected
            )
            self.assertEqual(code, int(any(e[-1] == "error" for e in expected)))
            for event in events:
                self.assertTrue(
                    event["tokens"]
                    and event["why"]
                    and event["fix"]
                    and event["puzzle"]
                )
                self.assertTrue(
                    all("label" in t and "token" in t for t in event["tokens"])
                )
            return events

        run([row, longer], [], make_completion_mask=True)
        run([row], [(1, "prompt", "error")])
        run([row], [(1, "prompt", "warning")], loss="unknown")
        run([row], [], loss="full")
        run(
            [row],
            [(1, "reply_truncated", "error")],
            max_length=2,
            make_completion_mask=True,
        )
        run(
            [row],
            [(1, "end_truncated", "error")],
            max_length=3,
            make_completion_mask=True,
        )
        run([row | {"assistant_masks": [0, 0, 0, 1]}], [(1, "reply_masked", "error")])
        run([row | {"assistant_masks": [0, 0, 1, 1]}], [])
        padded = row | {"input_ids": ids + [pad], "attention_mask": [1, 1, 1, 1, 0]}
        run([row, padded], [(2, "padding", "error")], loss="full")
        run([padded | {"labels": [-100, -100, c, eos, -100]}], [])
        run([row, longer], [], collator="transformers", loss="full")
        run(
            [{"prompt": "hello ", "completion": "world"}],
            [],
            append_eos=True,
            make_completion_mask=True,
        )
        source = {"input_ids": [a, b], "reply_start": 2}
        for labels in ([c, pad], [pad, pad, c]):
            result = run(
                [source | {"labels": labels}],
                [(1, "reply_discarded", "error")],
                collator="transformers",
                loss="unknown",
            )
            self.assertEqual(result[0]["supplied_labels"], labels)
        run(
            [source | {"labels": [a, b]}],
            [(1, "empty_reply", "warning")],
            collator="transformers",
            loss="full",
        )
        run([row | {"labels": ids}], [], collator="transformers", loss="full")
        for unsupported in (
            row | {"seq_lengths": [2, 2]},
            row | {"attention_mask": [0, 1, 1, 1]},
            row | {"labels": [a]},
            {"messages": []},
        ):
            (root / "rows.jsonl").write_text(
                json.dumps(row) + "\n" + json.dumps(unsupported)
            )
            err = io.StringIO()
            with (
                contextlib.redirect_stderr(err),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(check(config), 2)
            self.assertIn("SKIPPED", err.getvalue())
            self.assertNotIn("PASS", err.getvalue())
        tok.add_tokens(["\n"])
        newline = tok.convert_tokens_to_ids("\n")
        chat = row | {"input_ids": ids + [newline]}
        run([chat | {"labels": [-100, -100, c, eos, -100]}], [])
        run(
            [chat | {"labels": [-100, -100, c, -100, -100]}],
            [(1, "end_masked", "error")],
        )
        run(
            [chat | {"labels": [-100, -100, -100, eos, newline]}],
            [(1, "reply_masked", "error")],
        )
        run(
            [row | {"input_ids": [a, b, c, eos, c]}],
            [(1, "end_unclear", "warning")],
            make_completion_mask=True,
        )
        tok.pad_token = tok.eos_token
        bad = run(
            [row, longer],
            [(1, "end_masked", "error"), (2, "end_masked", "error")],
            collator="transformers",
            loss="full",
        )
        self.assertEqual([t["index"] for t in bad[0]["tokens"] if t["flag"]], [3])
        run([row, longer], [], make_completion_mask=True)
        run([row], [], collator="transformers", loss="full", train_end=False)
        run([row | {"completion_mask": [0, 0, 1, 0]}], [(1, "end_masked", "error")])
        run(
            [{"input_ids": [a, b, c, eos], "reply_start": 1}],
            [],
            make_completion_mask=True,
        )
        run(
            [row],
            [(1, "end_masked", "warning")],
            collator="transformers",
            loss="full",
            train_end=None,
        )
        run(
            [row | {"input_ids": ids[:-1]}],
            [(1, "end_unclear", "warning")],
            make_completion_mask=True,
        )
        run(
            [row | {"reply_start": 3}],
            [(1, "empty_reply", "warning")],
            make_completion_mask=True,
        )
        run(
            [row | {"completion_mask": [0, 0, 1, 1]}],
            [(1, "prompt", "error")],
            completion_only_loss=False,
        )
        run([row | {"labels": [a, -100, c, eos]}], [])
        run(
            [row | {"labels": [-100, -100, -100, -100]}],
            [(1, "reply_masked", "error"), (1, "end_masked", "error")],
        )
