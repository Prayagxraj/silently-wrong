# Preflight follow-up · CPU training and new examples

## Paired GPT-2 experiment

[Published example](https://github.com/rishabhg97/memorization-682proj/blob/fcb9d27fdb967931802313c4042d8bb1eb348287/gpt2_summarise_ft.py#L33-L115) · [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) · [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)

Both arms fine-tuned the same pretrained GPT-2 weights on CPU. Seed 42, single pass over train indices 2–9 in order, batch size one, eight full-model AdamW steps, 5e-5 linearly decayed, zero weight decay, gradient clipping at 1.0. Held-out train indices 10–13 were never used for updates or checkpoint selection. The published path recreates the script's preprocessing and causal collator in a small loop. It does not replicate the six-epoch Trainer schedule or checkpoint policy.

Both arms use the same 512-token article limit including the published prefix and 128-token highlights limit. The published collator discarded all highlights, leaving 3987 shifted article/prefix targets. The fix appends a separator and the reference highlights to each input, ignores the article and separator for loss, and trains on 409 summary tokens. The budget matches examples and optimizer steps. The corrected inputs require 417 additional forward-pass tokens. This is a practical pipeline correction, not an isolated label-only ablation.

Evaluation uses the same article plus EOS separator for both arms. Reference loss is negative log likelihood in nats per summary token, averaged equally across rows. Generated text uses greedy decoding up to 40 new tokens. Unigram F1 measures lowercased word overlap with the reference using multiset counts. It does not measure truthfulness. The separator is a document boundary in GPT-2 and can encourage a new unrelated continuation. The published training path never teaches a summary after this separator.

| Held-out row | Published loss ↓ | Fixed loss ↓ | Published F1 ↑ | Fixed F1 ↑ |
|---|---:|---:|---:|---:|
| 10 | 3.9711 | 3.3774 | 0.1389 | 0.1159 |
| 11 | 4.8798 | 4.2570 | 0.1143 | 0.0606 |
| 12 | 3.1465 | 2.6991 | 0.1212 | 0.0870 |
| 13 | 3.7354 | 3.1708 | 0.0909 | 0.1562 |
| Mean | 3.9332 | 3.3761 | 0.1163 | 0.1049 |

Reference loss improved on all four rows, but overlap fell on three. Neither arm produced faithful summaries. With four held-out rows and one seed this supports a change in supervision, without establishing a generation-quality gain.


## Generated continuations

These are raw model outputs and may contain false claims.

### Row 10 · Bush speech to veterans

**Published**

```text
The first time I saw the new "The Walking Dead" trailer, I was so excited. I was so excited to see the first trailer for the upcoming season of AMC's zombie drama. I was
```

**Fixed**

```text
The first time I saw the new "Titanic" trailer, I was so excited. I was so excited to see the new trailer, I was so excited to see the new trailer, I
```

### Row 11 · London car bombs

**Published**

```text
The U.S. Supreme Court on Monday struck down a law that would have allowed gay couples to marry in the state of Texas.

The ruling, which was announced by Chief Justice John Roberts
```

**Fixed**

```text
The U.S. military has been accused of using a drone to kill a U.S. citizen in Yemen, but the U.S. military has denied that it was involved.
```

### Row 12 · Werder Bremen transfer

**Published**

```text
The U.S. Department of Justice has filed a lawsuit against the National Security Agency (NSA) over the NSA's bulk collection of phone records, which it says is "unconstitutional."
```

**Fixed**

```text
The first time I saw the new "Star Wars" movie, I was so excited. I was so excited to see the new "Star Wars" movie. I was so excited to see the new
```

### Row 13 · Presidential medical procedure

**Published**

```text
The U.S. Department of Justice has filed a lawsuit against the National Security Agency (NSA) over its bulk collection of phone records, saying the agency violated the Fourth Amendment by collecting the phone records
```

**Fixed**

```text
The U.S. military has been accused of using a drone to kill a U.S. citizen in Yemen, but the U.S. military has not been accused of using a drone to
```

## Does the GSM8K example hide EOS?

The [baseline](https://github.com/theodorewang0731-hash/quickly-check-for-mulit-teacher-kava-ache/blob/a90b8c80b37481bb66615e007cf1b5b8413e84b2/experiments/train_baseline.py#L66-L95) builds question + EOS + answer. GPT-2 adds no final EOS. In the first two GSM8K train rows, the only EOS (50256) occurs at position 36 or 28, respectively. It is a real non-padding separator. Its label becomes -100 because the pad and EOS IDs coincide. Ignoring a separator can be intentional.

Preflight reports prompt leakage on both rows. It does not report the internal separator as a masked reply end. With train_end enabled it also warns end_unclear. As a positive control I appended a terminal EOS at index 82 or 80. Both labels became -100. Preflight flagged end_masked both times, as a warning by default and an error with train_end enabled.

## Ten new source configurations

I froze the checker at 19e508a. I reviewed public GPT-2 family scripts and replayed the relevant formatting and collator options with short synthetic examples on Transformers 5.27.1. I ran no third-party training code. These are distinct from the original 20. This is a targeted convenience sample with one tokenizer family. Each link pins the source used.

The reference checks inspect actual collated labels independently of Preflight. Full-text loss is assumed unless the source masks the prompt. A masked explicit final EOS counts as a detectable event. Without confirmed intent to supervise it, the appropriate result is a warning. Absence of an explicit final EOS alone is outside this test. Case 3 uses a representative text line because the script points to a placeholder data file.

| ID | Pinned example | Policy or signal | Preflight |
|---|---|---|---|
| 1 | [sandarunihara/LLM-From-Scratch-and-Fine-Tuning](https://github.com/sandarunihara/LLM-From-Scratch-and-Fine-Tuning/blob/80471bdb42cf6bb8ac3bbca5a354d12fba0b3d25/gpt2_lora_finetuning.py) | Full sequence | PASS |
| 2 | [s1729-ai/ClearMed_IIIT_Delhi](https://github.com/s1729-ai/ClearMed_IIIT_Delhi/blob/99bb46149addaa254fc4544ddd867d42e2d4fa45/train_gpt2_gpu.py) | Shared PAD/EOS | WARN · end_masked |
| 3 | [ammar-770/AI-ES-Project-dental-diagnosis-system](https://github.com/ammar-770/AI-ES-Project-dental-diagnosis-system/blob/63881f764d707fc60d002f120d1b5586d87d54ee/code/finetune_gpt2.py) | Separate [PAD] and [EOS] | PASS |
| 4 | [er-fo/llm-from-scratch](https://github.com/er-fo/llm-from-scratch/blob/68b31a5ec1add4f51b4353953916814d1a5ef9db/bot_3_t5/support_gpt2.py) | Separate pad and end tokens | PASS |
| 5 | [olumideadekunle/LLM-Finetuning](https://github.com/olumideadekunle/LLM-Finetuning/blob/c5edc7b64dbae9b9d1a10ebb55fb6a7d5b90be65/finetune_gpt2_generation.py) | Shared PAD/EOS | WARN · end_masked |
| 6 | [rohit-64bit/project_1_csbs26_group_8_ai_model](https://github.com/rohit-64bit/project_1_csbs26_group_8_ai_model/blob/b8b33191b606b827144462bf43304c8e84e0377c/train_gpt2.py) | Shared PAD/EOS | WARN · end_masked |
| 7 | [MadhumithaK21/Finance_Q-A-RAG-LLM](https://github.com/MadhumithaK21/Finance_Q-A-RAG-LLM/blob/21b4f17e8feba1597907d8a4478ba6de02fc0cec/src/finetune/train_gpt2_adapters.py) | Full sequence | PASS |
| 8 | [QuratulAin20/internship](https://github.com/QuratulAin20/internship/blob/502f2cf65681dd5bf1600eff11d2dfc26ce31689/finetune_gpt_on_legal_docs/ready_fine_tune_gpt2.py) | Full sequence | PASS |
| 9 | [SLR1130/MAGIREM-AI](https://github.com/SLR1130/MAGIREM-AI/blob/dbc8b25ab081f9dc18bf0b53977489d87bf79ebd/ml_service/train_response_model.py) | Full sequence | PASS |
| 10 | [xinyuandada/llm-homework1](https://github.com/xinyuandada/llm-homework1/blob/e894af927b1bea4b598320a2c92546e780cd6732/hw1-code/finetune/myscript/gpt2_finetune.py) | Explicit prompt mask and shared PAD/EOS | FAIL · prompt + end_masked warning |

One explicit prompt mask was overwritten. Four masked EOS positions, including one in that same example, produced warnings. Six examples had no findings. Across the five reference events there were zero missed events and zero extra findings. Counting only definite errors, the sample has just one positive. Neither result estimates accuracy on other training pipelines.

## Reproduction

Run from the checkout with Python 3.12. Use separate environments for the pinned training dependencies and the newer collator probes. The two scripts read only local files. No model upload, tracking service or external training job is involved.

```sh
mkdir -p /tmp/sw-pair
cd /tmp/sw-pair
for f in config.json model.safetensors tokenizer.json; do
  curl -fsSL "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/$f" -o "$f"
done
curl -fsSL 'https://datasets-server.huggingface.co/first-rows?dataset=abisee/cnn_dailymail&config=3.0.0&split=train' -o cnn_dailymail.json
curl -fsSL 'https://datasets-server.huggingface.co/first-rows?dataset=openai/gsm8k&config=main&split=train' -o gsm8k.json
cd -
export HF_HUB_OFFLINE=1 PYTHONPATH=.
# Training environment with torch 2.13.0 CPU, transformers 4.57.1, tokenizers 0.22.1
python audit/paired.py /tmp/sw-pair
# In the probe environment with transformers 5.27.1 and tokenizers 0.23.3
python audit/holdout.py /tmp/sw-pair
```

The data viewer is mutable. Compare the printed CNN/DailyMail article IDs with the run record below before interpreting a repeat. The training script checks the model and tokenizer SHA-256 hashes. The checkpoint was downloaded only for this separate experiment. Preflight itself requires no model weights.


## Run record

Article IDs in order, then arm (0 published, 1 fixed), step index and training loss. Training losses have different targets and should not be compared directly.

```text
06352019a19ae31e527f37f7571c6dd7f0c5da37
24521a2abb2e1f5e34e6824e0f9e56904a2b0e88
7fe70cc8b12fab2d0a258fababf7d9c6b5e1262a
a1ebb8bb4d370a1fdf28769206d572be60642d70
7c0e61ac829a3b3b653e2e3e7536cc4881d1f264
f0d73bdab711763e745cdc75850861c9018f235d
5e22bbfc7232418b8d2dd646b952e404df5bd048
613d6311ec2c1985bd44707d1796d275452fe156
017d27d00eb43678c15cb4a8dd4723a035323219
85f55a3e0dd672857aaaaa80954934a57b7a2fbf
77d7c8cf2a9432e395d629371a12790c563c19f7
35f0e33de7923036a97ac245d899f990bda5e242
0 0 3.204165458679199
0 1 3.1692020893096924
0 2 3.147656202316284
0 3 3.0197534561157227
0 4 3.335108995437622
0 5 2.949099063873291
0 6 2.76908278465271
0 7 3.26602840423584
1 0 4.212762355804443
1 1 5.4907121658325195
1 2 4.406061172485352
1 3 3.642191171646118
1 4 3.7986319065093994
1 5 3.4282820224761963
1 6 4.347662448883057
1 7 4.12972354888916
```
