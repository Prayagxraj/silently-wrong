<img src="assets/hero.svg" width="100%" alt="Silently Wrong — NumPy and PyTorch debugging puzzles">

<p align="center">
  <a href="https://prayagxraj.github.io/silently-wrong/"><img src="assets/play.svg" width="244" alt="Play the live quiz"></a>
</p>

<p align="center">
  <a href="https://github.com/Prayagxraj/silently-wrong/actions/workflows/check.yml"><img src="https://github.com/Prayagxraj/silently-wrong/actions/workflows/check.yml/badge.svg?branch=main" alt="Verify puzzles"></a>
  <img src="https://img.shields.io/badge/Python-3.12-393ee9" alt="Python 3.12">
  <img src="https://img.shields.io/badge/30-puzzles-d2fc79?labelColor=171929" alt="30 puzzles">
</p>

**Every program runs. Can you spot where the result goes wrong?** Predict the output, open the explanation, then compare the original and corrected code. The browser quiz keeps score on your device. No account or GPU required.

**[Play here on GitHub](PLAY.md)** · [Choose a topic](#pick-a-challenge) · [All 30 puzzles](#case-index) · [Contribute](CONTRIBUTING.md)

## 01 · The perfect classifier

All three predictions match their labels. What accuracy does this print?

```python
import numpy as np

truth = np.array([0, 1, 2])
pred = np.array([[0], [1], [2]])
score = (pred == truth).mean()
print(f"{score:.0%}")
```

**A** 100%   **B** 33%   **C** 0%

<details>
<summary>Reveal the answer and the fix</summary>

**B · 33%**. The two arrays have shapes `(3, 1)` and `(3,)`. Broadcasting compares each prediction with every label. Only three cells in the resulting nine-cell table match.

| | Label 0 | Label 1 | Label 2 |
|---|:---:|:---:|:---:|
| Prediction 0 | ✓ | · | · |
| Prediction 1 | · | ✓ | · |
| Prediction 2 | · | · | ✓ |

```python
pred = pred.squeeze(axis=1)
assert pred.shape == truth.shape
print(f"{(pred == truth).mean():.0%}")  # 100%
```

[Run the case](cases/01_accuracy.py) · [Read the broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html)

</details>

**[Continue in order →](PLAY.md#case-02)** · [See the comparison grid in the quiz](https://prayagxraj.github.io/silently-wrong/#case-1)

## 24 · The moving teacher

Only the student should learn. What does PyTorch put in the teacher’s gradient?

```python
import torch

t = torch.tensor(3., requires_grad=True)
s = torch.tensor(1., requires_grad=True)
target = t
((s - target) ** 2).backward()
g = t.grad
print(None if g is None else g.item())
```

**A** `None`　 **B** `0.0`　 **C** `4.0`

<details>
<summary>Reveal the answer and trace the gradients</summary>

**C · 4.0**. Naming a tensor `target` leaves it connected to the computation. The loss is `(s - t)²`, so its derivative with respect to the teacher is `2 × (3 - 1) = 4`.

| Target in a fresh run | Student gradient | Teacher gradient |
| --- | ---: | ---: |
| `target = t` | `-4.0` | `4.0` |
| `target = t.detach()` | `-4.0` | `None` |

Use `target = t.detach()` when you want only the student to receive gradients from this loss. A fresh teacher's `None` means no gradient accumulated. A computed zero would be a different result.

[Run both versions](cases/24_teacher.py) · [Read about detach](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html)

</details>

[Try this puzzle in the browser →](https://prayagxraj.github.io/silently-wrong/#case-24)

## Pick a challenge

| If you work on… | Start with… | What to look for |
|---|---|---|
| Evaluation | [Three votes, two counts](PLAY.md#case-13) | Repeated indices in a class histogram |
| Language models | [A glimpse of the future](PLAY.md#case-30) | The boundary of a causal mask |
| Training | [The moving teacher](PLAY.md#case-24) | Which weights receive gradients |
| Vision | [A one-way label swap](PLAY.md#case-29) | Two writes to the same mask |
| Retrieval | [Rank or document ID?](PLAY.md#case-26) | Direction of a permutation |
| Inference | [The inference switch](PLAY.md#case-10) | What changes in evaluation mode |
| Precision | [A photo finish](PLAY.md#case-05) | When a ranking becomes a tie |

## Other ways to play

- **Browser** — Download [index.html](index.html) with GitHub’s *Download raw file* button and open the saved file in a browser. No installation, keys or account. Press A, B or C. Tap the original or fixed diagram to switch code, then open **Show the calculation**. You can save a puzzle or your score as an image. Use **All cases** to filter by topic, unanswered cases or missed answers. Reading mode works without JavaScript.
- **Terminal** — Run `python quiz.py` with Python 3.12. For one challenge, use `python quiz.py --case 7`. The quiz reads local case files with the standard library.
- **Run the Python examples** — Use the Python instructions below. Both quizzes use precomputed, tested outputs. Neither runs Python supplied by a player.

On an HTTPS copy, **Copy link** opens one puzzle for anyone with access to the site. For example, append `#case-7` to the page URL to open the token masking challenge.

## Case index

<!-- cases:start -->

| # | Challenge | Area | Source | Reference |
|---|---|---|---|---|
| 01 | [The perfect classifier](PLAY.md#case-01) | Evaluation | [NumPy](cases/01_accuracy.py) | [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) |
| 02 | [One last batch](PLAY.md#case-02) | Evaluation | [NumPy](cases/02_batch_mean.py) | [Average](https://numpy.org/doc/stable/reference/generated/numpy.average.html) |
| 03 | [The longer document vector](PLAY.md#case-03) | Retrieval | [NumPy](cases/03_retrieval.py) | [Cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html) |
| 04 | [Red, green, or both?](PLAY.md#case-04) | Vision | [NumPy](cases/04_image_layout.py) | [Reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html) |
| 05 | [A photo finish](PLAY.md#case-05) | Precision | [NumPy](cases/05_ranking.py) | [Float16](https://numpy.org/doc/stable/reference/arrays.scalars.html) |
| 06 | [A threshold of 256](PLAY.md#case-06) | Precision | [PyTorch](cases/06_threshold.py) | [PyTorch promotion](https://docs.pytorch.org/docs/stable/tensor_attributes.html) |
| 07 | [The missing stop token](PLAY.md#case-07) | LLMs | [PyTorch](cases/07_eos.py) | [Padding and EOS](https://huggingface.co/docs/transformers/en/tasks/language_modeling) |
| 08 | [A perfect language model?](PLAY.md#case-08) | LLMs | [PyTorch](cases/08_token_shift.py) | [Token shift](https://huggingface.co/docs/transformers/en/perplexity) |
| 09 | [Yesterday’s weights](PLAY.md#case-09) | Training | [PyTorch](cases/09_snapshot.py) | [Detach](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html) |
| 10 | [The inference switch](PLAY.md#case-10) | Inference | [PyTorch](cases/10_batch_norm.py) | [BatchNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) |
| 11 | [Whose probability is it?](PLAY.md#case-11) | Inference | [PyTorch](cases/11_softmax.py) | [Softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html) |
| 12 | [Attention to padding](PLAY.md#case-12) | LLMs | [PyTorch](cases/12_attention.py) | [Attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) |
| 13 | [Three votes, two counts](PLAY.md#case-13) | Evaluation | [NumPy](cases/13_histogram.py) | [Unbuffered updates](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html) |
| 14 | [The edit that disappeared](PLAY.md#case-14) | Vision | [NumPy](cases/14_pixel_write.py) | [Views and copies](https://numpy.org/doc/stable/user/basics.copies.html) |
| 15 | [Which way is the edge?](PLAY.md#case-15) | Vision | [NumPy](cases/15_edges.py) | [Discrete differences](https://numpy.org/doc/stable/reference/generated/numpy.diff.html) |
| 16 | [A test set that moves the baseline](PLAY.md#case-16) | Evaluation | [NumPy](cases/16_centering.py) | [Data leakage](https://scikit-learn.org/stable/common_pitfalls.html) |
| 17 | [The invisible class](PLAY.md#case-17) | Evaluation | [NumPy](cases/17_recall.py) | [Balanced accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html) |
| 18 | [A gradient from yesterday](PLAY.md#case-18) | Training | [PyTorch](cases/18_grad_reset.py) | [Backward](https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html) |
| 19 | [When padding wins](PLAY.md#case-19) | LLMs | [PyTorch](cases/19_masked_max.py) | [Masked fill](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html) |
| 20 | [A threshold in the wrong units](PLAY.md#case-20) | Inference | [PyTorch](cases/20_logits.py) | [Sigmoid](https://docs.pytorch.org/docs/stable/generated/torch.sigmoid.html) |
| 21 | [The second softmax](PLAY.md#case-21) | Training | [PyTorch](cases/21_two_softmaxes.py) | [Cross entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) |
| 22 | [The diluted embedding](PLAY.md#case-22) | Retrieval | [PyTorch](cases/22_mean_pool.py) | [Tensor mean](https://docs.pytorch.org/docs/stable/generated/torch.mean.html) |
| 23 | [An ignored label still counts](PLAY.md#case-23) | LLMs | [PyTorch](cases/23_ignore_index.py) | [Negative log-likelihood](https://docs.pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html) |
| 24 | [The moving teacher](PLAY.md#case-24) | Training | [PyTorch](cases/24_teacher.py) | [Detach](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html) |
| 25 | [The last token moved](PLAY.md#case-25) | LLMs | [PyTorch](cases/25_left_pad.py) | [Argmax](https://docs.pytorch.org/docs/stable/generated/torch.argmax.html) |
| 26 | [Rank or document ID?](PLAY.md#case-26) | Retrieval | [NumPy](cases/26_rank_inverse.py) | [Argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html) |
| 27 | [Two middle values](PLAY.md#case-27) | Evaluation | [PyTorch](cases/27_median.py) | [Median](https://docs.pytorch.org/docs/stable/generated/torch.median.html) |
| 28 | [Two crops per image](PLAY.md#case-28) | Vision | [PyTorch](cases/28_augment.py) | [Repeat interleave](https://docs.pytorch.org/docs/stable/generated/torch.repeat_interleave.html) |
| 29 | [A one-way label swap](PLAY.md#case-29) | Vision | [NumPy](cases/29_swap.py) | [Where](https://numpy.org/doc/stable/reference/generated/numpy.where.html) |
| 30 | [A glimpse of the future](PLAY.md#case-30) | LLMs | [PyTorch](cases/30_causal.py) | [Lower triangle](https://docs.pytorch.org/docs/stable/generated/torch.tril.html) |

<!-- cases:end -->

These are original, minimal teaching examples. The mistakes are in the way the sample uses the library for the stated goal. The same API behavior can be correct for a different goal. In particular, the byte comparison in case 06 distinguishes the mathematical threshold from the exact behavior a compiler must preserve.

## Reproduce the outputs

Use a fresh Python 3.12 environment. For a lightweight start, cases 01–05 only require NumPy.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.3,<3"
python cases/01_accuracy.py
```

For all 30, install PyTorch in that environment. CPU is enough. On Windows, use `.venv\Scripts\activate` for activation. The [PyTorch installer](https://pytorch.org/get-started/locally/) offers platform-specific builds.

```sh
python -m pip install -r requirements.txt
python cases/12_attention.py
python -m unittest discover -s tests -v
python tools/build.py --check
```

The tests run all 60 original and corrected functions, execute the 60 snippets shown to players, and compare their intermediate values with the diagrams. They also check scoring, the Markdown edition and the offline build. Local checks used Python 3.12, NumPy 2.5.5 and CPU builds of PyTorch 2.11.0 and 2.13.0.

## Contribution roadmap

- [x] Publish 30 runnable cases with tested fixes and diagrams.
- [x] Offer a browser quiz, a terminal quiz and a GitHub edition.
- [ ] Add a five-question quick round for short practice sessions.
- [ ] Add community cases on attention masks, retrieval ranking and evaluation leakage.

**Have a candidate?** [Suggest a puzzle](https://github.com/Prayagxraj/silently-wrong/issues/new?template=puzzle.md) with the goal, actual output and expected output.

## Add a case

Have a better example? [Contribute a reproducible puzzle](CONTRIBUTING.md). A small counterexample that teaches one habit is ideal.

Created by [Prayag Raj](https://github.com/Prayagxraj) with assistance from OpenAI Codex.
