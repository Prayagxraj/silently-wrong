# Preflight · independent replay checks

## One known label overwrite, six affected configurations

All six scripts use the Transformers causal collator. TRL is a comparison, not the original training path. I inspected the installed [4.57.1 implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/data/data_collator.py#L1049-L1052) and [5.27.1 implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/data/data_collator.py#L798-L801). Both execute this in DataCollatorForLanguageModeling.torch_call when mlm=False.

```python
labels = batch["input_ids"].clone()
if self.tokenizer.pad_token_id is not None:
    labels[labels == self.tokenizer.pad_token_id] = -100
batch["labels"] = labels
```

This is documented [Transformers behavior](https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForLanguageModeling). [Issue 26357](https://github.com/huggingface/transformers/issues/26357) reports this exact mask loss. [PR 26438](https://github.com/huggingface/transformers/pull/26438) proposed preserving masks and closed unmerged. The six examples are downstream configuration errors. The old checker omitted incoming labels in its normalized replay, so it could detect empty replies but lacked the evidence to identify discarded answers.

[TRL issue 4147](https://github.com/huggingface/trl/issues/4147) concerns conversational prompt boundaries, a related but distinct problem. [Merged PR 6037](https://github.com/huggingface/trl/pull/6037) moved label construction to dataset preparation. [TRL 1.20.0 line 180](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/sft_trainer.py#L180) takes supplied labels when present. [Trainer documentation](https://huggingface.co/docs/trl/en/sft_trainer#train-on-completion-only) describes completion-only loss at trainer level. Passing old mask options straight to the new collator is unsupported.

## Same short inputs, two installed collators

[Source pins and synthetic probes](FINDINGS.md). Counts exclude causal position zero. TRL received the original preprocessed features directly, without trainer preprocessing. All six repaired controls passed after removing prepadding, joining separate targets and providing aligned prompt-masked labels.

| ID | Transformers 5.27.1 | TRL 1.20.0 direct swap |
|---|---|---|
| 01 Robot-Barista | FAIL · 8 prompt targets | Prompt preserved, 117 padding targets |
| 02 GSM8K baseline | FAIL · 5 prompt targets | Prompt preserved, EOS separator still supervised |
| 03 Typing tutor | FAIL · 20 prompt targets | Prompt preserved, 161 padding targets |
| 04 llm-lab | FAIL · 13 prompt targets | Prompt and padding ignored correctly |
| 05 Analytics chatbot | FAIL · answer discarded | 128 target IDs misaligned to question, 122 labels over input padding |
| 06 Summarization | FAIL · summary discarded | Incompatible lengths, 10 inputs and 128 labels |

## Real train rows

The first two rows of each dataset were fetched as JSON. The replay uses the scripts’ GPT-2 fast tokenizer with EOS as padding, one example at a time, and reproduces only preprocessing and collation. No weights, remote code or training. The dataset hashes below identify the observed rows independently of mutable dataset viewer URLs. Position zero is excluded from counts. Label -100 is ignored.

| Dataset and index | Active length | Result |
|---|---:|---|
| GSM8K main 0 | 82 | 35 prompt targets restored |
| GSM8K main 1 | 80 | 27 prompt targets restored |
| CNN/DailyMail 3.0.0 0 | 512 | 511 input targets, zero summary targets |
| CNN/DailyMail 3.0.0 1 | 512 | 511 input targets, zero summary targets |

GSM8K row 0, token and incoming → outgoing label. The question ends at position 35.

```text
 1  "alia"            -100 → 9752
 2  " sold"           -100 → 2702
35  "?"               -100 → 30
36  "<|endoftext|>"  50256 → -100
37  "Nat"            47849 → 47849
```

CNN/DailyMail row 0, decoded input and outgoing label. Incoming labels are a separate left-padded 128-ID highlights sequence beginning after padding with “Harry Potter star Daniel Radcliffe”. Its positions are not aligned to the article.

```text
  1  "mar"        3876
  2  "ise"         786
  3  ":"            25
  4  "L"            43
  5  "ONDON"     47383
511  " now"        783
```

## Repeat on the latest pair tested

Use an isolated Python 3.12 environment with CPU PyTorch 2.13.0. Run from the checkout. The normal package pins remain unchanged.

```sh
python -m pip install transformers==5.27.1 trl==1.20.0 tokenizers==0.23.3 PyYAML
export PYTHONPATH=. HF_HUB_OFFLINE=1
curl -fsSL https://huggingface.co/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json -o /tmp/tokenizer.json
curl -fsSL 'https://datasets-server.huggingface.co/first-rows?dataset=openai/gsm8k&config=main&split=train' -o /tmp/gsm8k.json
curl -fsSL 'https://datasets-server.huggingface.co/first-rows?dataset=abisee/cnn_dailymail&config=3.0.0&split=train' -o /tmp/cnn_dailymail.json
python audit/replay.py /tmp/tokenizer.json
python audit/real_rows.py /tmp
```

Each dataset marker precedes a full decoded trace. Row SHA-256 values use Python json.dumps(row, sort_keys=True) encoded as UTF-8.

    {"case": 2, "row_idx": 0, "sha256": "ca002c0752ef5655e59bd767e52f501c591d0a3e5e2f8fffd23204716d4ed544"}
    {"case": 2, "row_idx": 1, "sha256": "284293a3972590b15345932efab6576d4925079493994470268268a0292844b2"}
    {"case": 6, "row_idx": 0, "sha256": "89c8294553453a86fe71e0250369d5012cb641b23615d3f7a2ee5ac315c8aca7"}
    {"case": 6, "row_idx": 1, "sha256": "73770f906d82c38a4c0128dbdd9ff7533280d6f1669ca08c07e45dc827a26d98"}
