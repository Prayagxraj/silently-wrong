# Inspect causal SFT batches

Use Python 3.12 with CPU PyTorch installed. Run `python -m pip install .`, then
`preflight check config.yaml`. The checker loads local tokenizer files only.
It never loads weights or calls a trainer. Match the preprocessing in your training job.
A clean result covers only the supplied rows, collator and settings.

## config.yaml

```yaml
tokenizer: ./tokenizer
data: ./rows.jsonl
collator: trl
loss: reply
train_end: true
batch_size: 8
max_length: 512
completion_only_loss: true
make_completion_mask: true
append_eos: true
```

Paths resolve relative to the YAML file. Save the tokenizer with its actual training
pad token. Use a single prompt and completion per JSONL line.

```json
{"prompt":"Question?\nAnswer:","completion":" Paris"}
```

Text mode encodes the concatenation without automatic special tokens. It requires
the prompt encoding to be an exact prefix. Set append_eos only if your pipeline
appends EOS. No chat template is applied. For formatted data, remove append_eos
and export the original IDs **before** truncation, with a zero-based reply_start
derived independently of the masks under test.

```json
{"input_ids":[18,32,1],"reply_start":1,"completion_mask":[0,1,1]}
```

These IDs are illustrative. Use your own vocabulary. Supply attention_mask for
existing right padding. Keep optional fields consistent within a batch. No packed
sequences, left-prepadded rows, multiple turns or custom collators. The checker
identifies a single end token at the last active position or before trailing whitespace using end_token_id
(default tokenizer EOS). Omit max_length for no truncation. Otherwise the checker
keeps the leftmost tokens. A reply error means no content target survived,
even if EOS did. Partial content loss is outside scope.

* trl accepts optional labels, completion_mask and assistant_masks. The default
  completion_only_loss is true. A missing completion_mask stays missing unless
  make_completion_mask is true. Only enable synthesis when training does the same.
* transformers uses causal language modeling with mlm disabled. Remove the two
  TRL mask settings. Export original labels when available. For prompt-only
  input with separately encoded targets, set reply_start to the active length
  and include the target IDs as labels. Without these labels the checker
  cannot distinguish discarded targets from intentionally empty responses.
* loss describes intent independently of collation. Use full to allow prompt
  targets, reply to forbid them or omit for warnings. Set train_end to true to
  require supervision of a present end token, false to allow masking, or omit for
  warnings. Missing end markers with train_end enabled give warnings.
* Each stdout line is a JSON finding with a one-based row and zero-based batch
  token positions. Decoded text can contain private data. Keep logs local.
  The attention field comes from the collator. The padding field also accounts
  for padding declared by the input. FAIL exits 1 for findings. SKIPPED exits 2 for invalid or unsupported
  inputs. WARN and PASS exit 0. Discard partial output for skipped audits.
  TRL 1.20.0 requires already prepared labels for selective loss. The legacy
  completion and assistant mask options are unsupported in that collator.

## Verification

Run `python -m unittest discover -s checks -v` for small, locally trained BPE,
WordPiece and Unigram fixtures. Run `python -m unittest discover -s tests -v`
and `python tools/build.py --check` for the puzzles.

Source checked against the installed releases:

* [Transformers 4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/data/data_collator.py#L1049-L1052) masks all pad IDs in causal mode.
* [Causal loss](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/loss/loss_utils.py#L57-L67) shifts targets and excludes the first label.
* [TRL 0.24.0](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/sft_trainer.py#L157-L223) pads labels with -100 and applies completion and assistant masks.
