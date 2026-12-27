# Preflight audit · 20 public GPT-2 fine-tuning examples

**Six errors (two previously warning-only), and fourteen intended full-text controls.** Six real bugs at the collator boundary, all involving one Transformers behavior. No false positives observed under the declared policies. This targeted search for GPT-2 scripts using the same collator cannot estimate prevalence.

## Scope

I read the pinned source paths and reconstructed one short example per script. I ran the installed collators and Preflight's Python check entry point on CPU. I did not run repository scripts, download weights, enable remote code or train models. Cases 12 and 17 use inline examples. The other rows are synthetic probes. The replays standardize on the fast GPT-2 tokenizer and single-row batches. They do not establish whether a particular script runs end to end, which versions its authors used, or whether any released weights are affected.

Transformers 4.57.1 [causal collation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/data/data_collator.py) with `mlm=False` rebuilds labels from input IDs and ignores IDs equal to the pad ID. The replay compares the original feature form against the normalized checker input, asserting identical output IDs and labels.

- **01–04** pass explicit prompt masks. With reply-only intent, previously ignored prompt positions become prediction targets. The shared EOS/pad separator in 02 remains ignored.
- **05–06** supply a separate target. When given the actual separate labels, Preflight now reports reply_discarded. Without labels the original warnings remain. The independent check changes the target from “Four.” to “Nine.” and verifies distinct incoming labels but identical outgoing labels. The intended answer never enters the input.
- **07–20** use full-text loss as inferred from joined text without selective masking. “Intended” means consistent with that setup, without author confirmation. Each sampled reply remains supervised and any padding is ignored. Long-row truncation, actual corpus distributions and end-token intent were not evaluated here.

For all six bugs a comparison batch with the reply in the same sequence, padding removed, prompt labels set to -100 and TRL preserving labels produced exactly the reply targets and no findings. These are local controls, not upstream fixes.

## Reproduce

From the repository root in a fresh Python 3.12 environment, install the project and fetch only the checksum-verified tokenizer. Tested with CPU PyTorch 2.13.0, Transformers 4.57.1, TRL 0.24.0 and tokenizers 0.22.1.

```sh
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install . tokenizers==0.22.1
curl -fLsS https://huggingface.co/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json -o /tmp/sw-gpt2.json
export HF_HUB_OFFLINE=1
python audit/replay.py /tmp/sw-gpt2.json
```

Append the option in each row and `--trace` for incoming labels, outgoing labels and finding details. Exit is the checker return code. The harness succeeds when observed outcomes match expectations. P/R counts supervised prompt/reply positions after excluding position zero for causal shifting. Each source link includes the full commit and inspected line range.

| Replay | Pinned source | Input policy | P/R | Exit and findings | Classification |
|---|---|---|---|---|---|
| `--case 1` | [jeyoung78/Robot-Barista @ 838f5b1c49](https://github.com/jeyoung78/Robot-Barista/blob/838f5b1c4932977a0acb075a2744919a369362b3/training/gpt2/finetuning.py#L32-L81) | Mask through the second recipe marker | 8/2 | 1 · prompt | real bug |
| `--case 2` | [theodorewang0731-hash/quickly-check-for-mulit-teacher-kava-ache @ a90b8c80b3](https://github.com/theodorewang0731-hash/quickly-check-for-mulit-teacher-kava-ache/blob/a90b8c80b37481bb66615e007cf1b5b8413e84b2/experiments/train_baseline.py#L66-L114) | Prompt mask before the EOS separator | 5/2 | 1 · prompt | real bug |
| `--case 3` | [Dynamic-ctrl/Smart-Typing-Tutor @ 8db8226e1f](https://github.com/Dynamic-ctrl/Smart-Typing-Tutor/blob/8db8226e1fa5b5c2b091af99a30932ef7f72a071/Backend/train_feedback_model.py#L74-L140) | Typing prompt mask before BOS_FB | 20/10 | 1 · prompt | real bug |
| `--case 4` | [denisa-c/llm-lab @ e1f031c02b](https://github.com/denisa-c/llm-lab/blob/e1f031c02bf1397b5a49fc4f58bcba6e94f05a3b/step1_sft.py#L61-L157) | Human turn masked through the final Assistant marker | 13/2 | 1 · prompt | real bug |
| `--case 5` | [sriram7737/Multi-Source-Data-Analytics-Chatbot @ b970fa03c3](https://github.com/sriram7737/Multi-Source-Data-Analytics-Chatbot/blob/b970fa03c3434c2c55b6eaab0d1868c0741f296b/fine_tune_gpt2.py#L49-L81) | Question alone as input, answer supplied separately | 5/0 | 1 · reply_discarded | real bug |
| `--case 6` | [rishabhg97/memorization-682proj @ fcb9d27fdb](https://github.com/rishabhg97/memorization-682proj/blob/fcb9d27fdb967931802313c4042d8bb1eb348287/gpt2_summarise_ft.py#L35-L115) | Article alone as input, highlights supplied separately | 9/0 | 1 · reply_discarded | real bug |
| `--case 7` | [youngbryan97/aura @ 61fa70ae29](https://github.com/youngbryan97/aura/blob/61fa70ae29dd6516785103cadbbd354c7e7b617f/scripts/run_finetune_gpt2.py#L17-L64) | Question and answer on separate lines | 6/2 | 0 · - | intended |
| `--case 8` | [JustinLuft/chatbot @ 3e62699ab5](https://github.com/JustinLuft/chatbot/blob/3e62699ab52c56e4ec46ccd8da8b96f2065eec71/train_gpt2.py#L34-L111) | You/Bot dialogue tensor | 9/2 | 0 · - | intended |
| `--case 9` | [Ask-812/Mediguide @ 58aab702a3](https://github.com/Ask-812/Mediguide/blob/58aab702a3003721ffb4b869d8df64ae3d7b5d8f/scripts/finetune_gpt2_peft.py#L14-L72) | Patient/Doctor pair with disclaimer | 11/20 | 0 · - | intended |
| `--case 10` | [Serbirial/ai-framework @ 765b7de676](https://github.com/Serbirial/ai-framework/blob/765b7de676f34c3f18bbc258e2802b3599f2f86c/training_finetuning/lora_finetune_gpt2.py#L20-L108) | Dynamic User/Assistant dialogue | 10/2 | 0 · - | intended |
| `--case 11` | [Ikpia/outlook-ai-email-bot @ 6148198e50](https://github.com/Ikpia/outlook-ai-email-bot/blob/6148198e50500b1c30ef2f6589e48d8d91cfd7e4/backend/scripts/fine_tune_gpt2.py#L12-L64) | Fixed-length User/Assistant dialogue | 10/2 | 0 · - | intended |
| `--case 12` | [bonigarcia/context-engineering @ 913ceaf4c5](https://github.com/bonigarcia/context-engineering/blob/913ceaf4c5ecc0c3e4444ca01b35d294dbc5ca3d/ch09/fine_tuning/fine_tuning.py#L20-L66) | Inline cancellation instruction and response | 10/10 | 0 · - | intended |
| `--case 13` | [Jovnic/Post-training-an-LLM- @ c21406afe3](https://github.com/Jovnic/Post-training-an-LLM-/blob/c21406afe3935c34a76725d5baf8d095c5f31127/app/train_gpt2_squad.py#L9-L58) | Q/A with copied input labels | 10/18 | 0 · - | intended |
| `--case 14` | [sspasojevic/Book_Tutor @ 111de73e0d](https://github.com/sspasojevic/Book_Tutor/blob/111de73e0da192a8ca8b55b4820a0e94d0ca7ade/finetune_gpt2_qa.py#L25-L77) | Context, question and answer | 17/2 | 0 · - | intended |
| `--case 15` | [Shivam-ag0225/gpt2-finetune-triviaqa @ 7dbfaf9247](https://github.com/Shivam-ag0225/gpt2-finetune-triviaqa/blob/7dbfaf924709925aa96373036d2f09128b9529dd/finetune_gpt2_hf_qa_Version2.py#L45-L121) | Trivia Q/A with newline and copied IDs | 9/3 | 0 · - | intended |
| `--case 16` | [milochapman/assignment5-llm-posttraining @ 85cf375f56](https://github.com/milochapman/assignment5-llm-posttraining/blob/85cf375f56f33ac94e1aeef0f2a9ccaf5a82bf69/training/fine_tune_gpt2_squad.py#L36-L118) | Question and expanded answer | 10/18 | 0 · - | intended |
| `--case 17` | [Kevin20AP/ai-ml-projects @ a57ac1f4bd](https://github.com/Kevin20AP/ai-ml-projects/blob/a57ac1f4bdb3694f7c07bd12556bb5048b2e7665/huggingface-fine-tuning/finetune_gpt2.py#L18-L107) | Inline RAG example with copied IDs | 8/32 | 0 · - | intended |
| `--case 18` | [Samzcw/sps_genai @ 5b8e9c6274](https://github.com/Samzcw/sps_genai/blob/5b8e9c62744d6ddadd5c8c1bd79f0c8d24ecf3ac/helper_lib/gpt2_squad_trainer.py#L16-L133) | Question, context and answer with copied IDs | 19/2 | 0 · - | intended |
| `--case 19` | [Santhosh339/Farmingassistchatbot @ 5edf0a10b9](https://github.com/Santhosh339/Farmingassistchatbot/blob/5edf0a10b983562dd8ab1fabf366da54c5045780/mainllm.py#L15-L62) | Fixed-length Q/A | 9/2 | 0 · - | intended |
| `--case 20` | [zehao-zhao/cot_eq @ 2f88a51a4a](https://github.com/zehao-zhao/cot_eq/blob/2f88a51a4a866b17dd72b762082ec7c27a92896b/finetunegpt2.py#L24-L96) | User turn and refusal with copied IDs | 10/5 | 0 · - | intended |
