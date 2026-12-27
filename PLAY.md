# Silently Wrong

Predict the output before opening each answer. Give yourself one point for every correct guess. [Browse the index](README.md#case-index).

## Case 01

**The perfect classifier** · Evaluation

Score three predictions against their labels, one pair at a time.

```python
import numpy as np

truth = np.array([0, 1, 2])
pred = np.array([[0], [1], [2]])
score = (pred == truth).mean()
print(f"{score:.0%}")
```

**A** `100%`　**B** `33%`　**C** `0%`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `33%`.

A column with shape (3, 1) meets a vector with shape (3,). NumPy makes a 3 × 3 table of all pairs. Just the three diagonal entries match, so it counts three hits out of nine.

```python
import numpy as np

truth = np.array([0, 1, 2])
pred = np.array([[0], [1], [2]])
pred = pred.squeeze(axis=1)
assert pred.shape == truth.shape
score = (pred == truth).mean()
print(f"{score:.0%}")
```

The corrected version prints `100%`.

Remove only the known singleton axis. Assert that the two shapes match before scoring.

<details><summary>Inspect the intermediate values</summary>

**Which pairs match?**

**Original** · `[[1, 0, 0], [0, 1, 0], [0, 0, 1]]`  
Nine comparisons. Only the diagonal matches.

**Fixed** · `[1, 1, 1]`  
Three comparisons. Each prediction meets just its own label.

</details>

[Runnable example](cases/01_accuracy.py) · [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)

</details>

[Next case →](#case-02)

## Case 02

**One last batch** · Evaluation

Report accuracy across all four examples. A one marks a correct prediction.

```python
import numpy as np

batches = [[0, 0, 0], [1]]
scores = [np.mean(b) for b in batches]
accuracy = np.mean(scores)
print(f"{accuracy:.0%}")
```

**A** `50%`　**B** `25%`　**C** `75%`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `50%`.

The first batch scores zero and the second scores one. Averaging the two scores gives one example the same weight as the other three combined.

```python
import numpy as np

batches = [[0, 0, 0], [1]]
scores = [np.mean(b) for b in batches]
sizes = [len(b) for b in batches]
accuracy = np.average(scores, weights=sizes)
print(f"{accuracy:.0%}")
```

The corrected version prints `25%`.

Count correct predictions and examples across the epoch, or weight each batch mean by its size.

<details><summary>Inspect the intermediate values</summary>

**Weight of each example**

**Original** · `[0.1667, 0.1667, 0.1667, 0.5]`  
The last example gets half the vote.

**Fixed** · `[0.25, 0.25, 0.25, 0.25]`  
All four examples contribute equally.

</details>

[Runnable example](cases/02_batch_mean.py) · [Average](https://numpy.org/doc/stable/reference/generated/numpy.average.html)

</details>

[Next case →](#case-03)

## Case 03

**The longer document vector** · Retrieval

Find the document with the closest direction to the query using cosine similarity.

```python
import numpy as np

q = np.array([1., 0.])
docs = np.array([[1., 0.], [5., 12.]])
scores = docs @ q
best = "AB"[scores.argmax()]
print("Tie" if scores[0] == scores[1] else best)
```

**A** `A`　**B** `Tie`　**C** `B`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `B`.

The raw dot products are 1 and 5. B wins on length. After normalization, A points exactly along the query and B scores only 5/13.

```python
import numpy as np

q = np.array([1., 0.])
docs = np.array([[1., 0.], [5., 12.]])
norms = np.linalg.norm(docs, axis=1)
length = np.linalg.norm(q)
assert length > 0 and (norms > 0).all()
scores = (docs @ q) / (norms * length)
best = "AB"[scores.argmax()]
print("Tie" if scores[0] == scores[1] else best)
```

The corrected version prints `A`.

For cosine retrieval, normalize both vectors and define how to handle zero vectors. A raw dot product is valid when that is your intended metric.

<details><summary>Inspect the intermediate values</summary>

**Document scores**

**Original** · `[1.0, 5.0]`  
Length pushes B into first place.

**Fixed** · `[1.0, 0.3846]`  
A wins once both directions are normalized.

</details>

[Runnable example](cases/03_retrieval.py) · [Cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)

</details>

[Next case →](#case-04)

## Case 04

**Red, green, or both?** · Vision

Convert an HWC image to CHW and read the first channel across two pixels.

```python
import numpy as np

rgb = np.array([[[1, 10, 100],
                 [2, 20, 200]]])
chw = rgb.reshape(3, 1, 2)
print(chw[0, 0].tolist())
```

**A** `[1, 2]`　**B** `[1, 10]`　**C** `[1, 100]`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `[1, 10]`.

Reshape reads the existing order. It groups red and green from the first pixel together. Moving the channel axis puts the two red values together.

```python
import numpy as np

rgb = np.array([[[1, 10, 100],
                 [2, 20, 200]]])
chw = rgb.transpose(2, 0, 1)
print(chw[0, 0].tolist())
```

The corrected version prints `[1, 2]`.

Use a patterned test image where every channel is different. A shape check alone misses this bug.

<details><summary>Inspect the intermediate values</summary>

**Channels by pixel**

**Original** · `[[1, 10], [100, 2], [20, 200]]`  
The first row mixes red and green.

**Fixed** · `[[1, 2], [10, 20], [100, 200]]`  
Each row tracks one channel across the two pixels.

</details>

[Runnable example](cases/04_image_layout.py) · [Reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)

</details>

[Next case →](#case-05)

## Case 05

**A photo finish** · Precision

Return the index of the higher original score. The first index is zero.

```python
import numpy as np

scores = np.array([0.5, 0.5001])
ranked = scores.astype(np.float16)
print(ranked.argmax())
```

**A** `1`　**B** `[0, 1]`　**C** `0`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `0`.

Both scores round to 0.5 in float16. NumPy returns the first index when maxima tie. Casting the rounded values back up cannot recover the lead.

```python
import numpy as np

scores = np.array([0.5, 0.5001])
ranked = scores.astype(np.float32)
print(ranked.argmax())
```

The corrected version prints `1`.

Keep the original scores at sufficient precision through ranking. Include near-ties in the test set.

<details><summary>Inspect the intermediate values</summary>

**Scores after casting**

**Original** · `[0.5, 0.5]`  
The gap vanishes and the first index wins.

**Fixed** · `[0.5, 0.5001]`  
The second score is still larger.

</details>

[Runnable example](cases/05_ranking.py) · [Float16](https://numpy.org/doc/stable/reference/arrays.scalars.html)

</details>

[Next case →](#case-06)

## Case 06

**A threshold of 256** · Precision

Count all bytes below the mathematical integer 256.

```python
import torch

x = torch.tensor([0, 255], dtype=torch.uint8)
count = (x < 256).sum()
print(count.item())
```

**A** `0`　**B** `1`　**C** `2`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `0`.

In this operation PyTorch compares in uint8. The scalar 256 wraps to 0, so even the zero fails the test. The original tensor contains two valid bytes.

```python
import torch

x = torch.tensor([0, 255], dtype=torch.uint8)
count = (x.to(torch.int32) < 256).sum()
print(count.item())
```

The corrected version prints `2`.

Widen before a comparison that requires a larger integer range. A converter that promises PyTorch equivalence must instead reproduce the original behavior.

<details><summary>Inspect the intermediate values</summary>

**Bytes below the threshold**

**Original** · `[0, 0]`  
Both comparisons are false. The threshold wrapped.

**Fixed** · `[1, 1]`  
Both bytes qualify after widening.

</details>

[Runnable example](cases/06_threshold.py) · [PyTorch promotion](https://docs.pytorch.org/docs/stable/tensor_attributes.html)

</details>

[Next case →](#case-07)

## Case 07

**The missing stop token** · LLMs

Keep the real end token in the training labels. The final two positions are padding and share its ID.

```python
import torch

ids = torch.tensor([7, 2, 2, 2])
keep = torch.tensor([True, True, False, False])
labels = ids.clone()
labels[ids == 2] = -100
print((labels != -100).sum().item())
```

**A** `2`　**B** `3`　**C** `1`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `1`.

The real end token and the two padding positions all have ID 2. Masking by ID removes three positions, including the one that should teach the model to stop.

```python
import torch

ids = torch.tensor([7, 2, 2, 2])
keep = torch.tensor([True, True, False, False])
labels = ids.clone()
labels[~keep] = -100
print((labels != -100).sum().item())
```

The corrected version prints `2`.

Keep the original position mask before padding. Set only padding labels to the loss ignore index, here −100.

<details><summary>Inspect the intermediate values</summary>

**Training labels**

**Original** · `[7, -100, -100, -100]`  
The end token at position 1 is ignored too.

**Fixed** · `[7, 2, -100, -100]`  
The end token survives. Only the padded positions receive −100.

</details>

[Runnable example](cases/07_eos.py) · [Padding and EOS](https://huggingface.co/docs/transformers/en/tasks/language_modeling)

</details>

[Next case →](#case-08)

## Case 08

**A perfect language model?** · LLMs

Score next-token accuracy for a model that simply copies the current token. These are raw predictions.

```python
import torch

tokens = torch.tensor([3, 7, 9, 2])
pred = tokens.clone()
hits = pred == tokens
print(f"{hits.float().mean().item():.0%}")
```

**A** `0%`　**B** `100%`　**C** `25%`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `100%`.

Every prediction equals the token at the same position. Predicting the next token correctly requires matching the following position. This copy model gets all three transitions wrong.

```python
import torch

tokens = torch.tensor([3, 7, 9, 2])
pred = tokens.clone()
hits = pred[:-1] == tokens[1:]
print(f"{hits.float().mean().item():.0%}")
```

The corrected version prints `0%`.

Compare the first T−1 predictions to the last T−1 labels. Check whether your model already shifts labels internally before computing a loss.

<details><summary>Inspect the intermediate values</summary>

**Which predictions match?**

**Original** · `[1, 1, 1, 1]`  
Every token matches itself.

**Fixed** · `[0, 0, 0]`  
The next-token targets expose three misses.

</details>

[Runnable example](cases/08_token_shift.py) · [Token shift](https://huggingface.co/docs/transformers/en/perplexity)

</details>

[Next case →](#case-09)

## Case 09

**Yesterday’s weights** · Training

Keep a snapshot of a parameter before an in-place update.

```python
import torch

w = torch.tensor([7.], requires_grad=True)
saved = w.detach()
with torch.no_grad():
    w.zero_()
print(saved.item())
```

**A** `0.0`　**B** `7.0`　**C** `None`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `0.0`.

detach() stops gradient tracking but shares the tensor’s storage. When the update writes zero to the parameter, the snapshot sees that same zero.

```python
import torch

w = torch.tensor([7.], requires_grad=True)
saved = w.detach().clone()
with torch.no_grad():
    w.zero_()
print(saved.item())
```

The corrected version prints `7.0`.

Clone the detached value when you need an independent copy. Test the snapshot after a real in-place update.

<details><summary>Inspect the intermediate values</summary>

**Live and saved weights**

**Original** · `[0.0, 0.0]`  
Both values change together.

**Fixed** · `[0.0, 7.0]`  
The saved value stays at seven.

</details>

[Runnable example](cases/09_snapshot.py) · [Detach](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html)

</details>

[Next case →](#case-10)

## Case 10

**The inference switch** · Inference

Evaluate using BatchNorm’s initial running mean of 0 and variance of 1. Round to one decimal place.

```python
import torch

bn = torch.nn.BatchNorm1d(1)
x = torch.tensor([[2.], [6.]])
with torch.no_grad():
    y = bn(x)
print(round(y[0, 0].item(), 1))
```

**A** `2.0`　**B** `-1.0`　**C** `0.0`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `-1.0`.

A new BatchNorm layer starts in training mode. It normalizes the first sample using this batch’s mean of 4 and standard deviation of 2. Disabling gradients leaves training mode unchanged.

```python
import torch

bn = torch.nn.BatchNorm1d(1)
x = torch.tensor([[2.], [6.]])
bn.eval()
with torch.no_grad():
    y = bn(x)
print(round(y[0, 0].item(), 1))
```

The corrected version prints `2.0`.

Call eval() before inference when you want stored statistics. Use no_grad() independently to avoid building a gradient graph.

<details><summary>Inspect the intermediate values</summary>

**Normalized outputs**

**Original** · `[-1.0, 1.0]`  
Batch statistics center the outputs around zero.

**Fixed** · `[2.0, 6.0]`  
The initial running statistics preserve the values to four decimals.

</details>

[Runnable example](cases/10_batch_norm.py) · [BatchNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html)

</details>

[Next case →](#case-11)

## Case 11

**Whose probability is it?** · Inference

Compute each sample’s probability distribution over three classes. Report the first row’s sum.

```python
import torch

logits = torch.zeros(2, 3)
p = torch.softmax(logits, dim=0)
print(round(p[0].sum().item(), 1))
```

**A** `1.5`　**B** `1.0`　**C** `0.5`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `1.5`.

Dimension zero runs down the two samples. Each class assigns half its mass to each sample. Three halves in a row add up to 1.5.

```python
import torch

logits = torch.zeros(2, 3)
p = torch.softmax(logits, dim=-1)
print(round(p[0].sum().item(), 1))
```

The corrected version prints `1.0`.

Normalize along the class axis. Check that each sample sums to one, using an unequal number of samples and classes.

<details><summary>Inspect the intermediate values</summary>

**Class probabilities**

**Original** · `[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]`  
Each column sums to one.

**Fixed** · `[[0.3333, 0.3333, 0.3333], [0.3333, 0.3333, 0.3333]]`  
Each sample gets a row that sums to one before rounding.

</details>

[Runnable example](cases/11_softmax.py) · [Softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)

</details>

[Next case →](#case-12)

## Case 12

**Attention to padding** · LLMs

Average the two real values with equal attention. The last key is padding.

```python
import torch
import torch.nn.functional as F

q = torch.zeros(1, 1, 1, 1)
k = torch.zeros(1, 1, 3, 1)
v = torch.tensor([2., 6., 99.]).view_as(k)
pad = torch.tensor([[False, False, True]])
y = F.scaled_dot_product_attention(
    q, k, v, attn_mask=pad
)
print(round(y.item(), 1))
```

**A** `4.0`　**B** `35.7`　**C** `99.0`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `99.0`.

The boolean mask passed to scaled_dot_product_attention uses True for positions that may participate. The code lets only the padded value through. The zero logits otherwise give all allowed keys equal weight.

```python
import torch
import torch.nn.functional as F

q = torch.zeros(1, 1, 1, 1)
k = torch.zeros(1, 1, 3, 1)
v = torch.tensor([2., 6., 99.]).view_as(k)
pad = torch.tensor([[False, False, True]])
y = F.scaled_dot_product_attention(
    q, k, v, attn_mask=~pad
)
print(round(y.item(), 1))
```

The corrected version prints `4.0`.

Convert padding flags to an allow mask when calling this API. Use a conspicuous padding value in tests so a reversed mask stands out.

<details><summary>Inspect the intermediate values</summary>

**Keys allowed to participate**

**Original** · `[[0, 0, 1]]`  
Only the padding key passes.

**Fixed** · `[[1, 1, 0]]`  
The first two keys share the attention.

</details>

[Runnable example](cases/12_attention.py) · [Attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

</details>

[Next case →](#case-13)

## Case 13

**Three votes, two counts** · Evaluation

Count every vote for each class. Class 1 received two votes.

```python
import numpy as np

counts = np.zeros(3, dtype=int)
votes = [1, 1, 2]
counts[votes] += 1
print(counts.sum())
```

**A** `2`　**B** `3`　**C** `1`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `2`.

Advanced indexing reads both copies of bin 1 before writing either update. Both writes store 1. The three votes become two counts.

```python
import numpy as np

counts = np.zeros(3, dtype=int)
votes = [1, 1, 2]
np.add.at(counts, votes, 1)
print(counts.sum())
```

The corrected version prints `3`.

Use add.at for repeated indices. Check that the total equals the number of votes.

<details><summary>Inspect the intermediate values</summary>

**Class histogram**

**Original** · `[0, 1, 1]`  
The repeated vote for class 1 is lost.

**Fixed** · `[0, 2, 1]`  
The middle bin gets both votes.

</details>

[Runnable example](cases/13_histogram.py) · [Unbuffered updates](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html)

</details>

[Next case →](#case-14)

## Case 14

**The edit that disappeared** · Vision

Set channel 0 to zero in the first and third pixels. Report the first channel’s sum.

```python
import numpy as np

x = np.array([[2, 1], [3, 1], [4, 1]])
rows = [0, 2]
x[rows][:, 0] = 0
print(x[:, 0].sum())
```

**A** `3`　**B** `0`　**C** `9`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `9`.

Selecting rows by a list makes a copy. The second set of brackets edits that temporary array. The source still holds 2, 3 and 4.

```python
import numpy as np

x = np.array([[2, 1], [3, 1], [4, 1]])
rows = [0, 2]
x[rows, 0] = 0
print(x[:, 0].sum())
```

The corrected version prints `3`.

Assign to rows and columns in one indexing operation. Test both selected and untouched pixels.

<details><summary>Inspect the intermediate values</summary>

**Pixels by channel**

**Original** · `[[2, 1], [3, 1], [4, 1]]`  
The source keeps its original first column.

**Fixed** · `[[0, 1], [3, 1], [0, 1]]`  
Pixels 0 and 2 change in the source.

</details>

[Runnable example](cases/14_pixel_write.py) · [Views and copies](https://numpy.org/doc/stable/user/basics.copies.html)

</details>

[Next case →](#case-15)

## Case 15

**Which way is the edge?** · Vision

Measure the signed brightness change from a light pixel to a darker one.

```python
import numpy as np

pixels = np.array([10, 3], dtype=np.uint8)
edge = np.diff(pixels)
print(edge[0])
```

**A** `-7`　**B** `249`　**C** `7`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `249`.

Both pixels are unsigned bytes. Subtraction keeps that type, so a difference of −7 wraps to 249.

```python
import numpy as np

pixels = np.array([10, 3], dtype=np.uint8)
edge = np.diff(pixels.astype(np.int16))
print(edge[0])
```

The corrected version prints `-7`.

Convert to a signed type before taking the difference. Include a darkening edge in the test image.

<details><summary>Inspect the intermediate values</summary>

**Brightness change**

**Original** · `[249]`  
The wrapped value suggests a brightening.

**Fixed** · `[-7]`  
The minus sign preserves the edge direction.

</details>

[Runnable example](cases/15_edges.py) · [Discrete differences](https://numpy.org/doc/stable/reference/generated/numpy.diff.html)

</details>

[Next case →](#case-16)

## Case 16

**A test set that moves the baseline** · Evaluation

Center a new reading using only the training set.

```python
import numpy as np

train = np.array([1., 2., 3.])
test = np.array([10.])
center = np.r_[train, test].mean()
print((test - center)[0])
```

**A** `8.0`　**B** `6.0`　**C** `0.0`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `6.0`.

Including the test value raises the fitted mean from 2 to 4. The held-out reading changes its own baseline.

```python
import numpy as np

train = np.array([1., 2., 3.])
test = np.array([10.])
center = train.mean()
print((test - center)[0])
```

The corrected version prints `8.0`.

Fit transforms on training data. Changing a test example should leave every fitted statistic unchanged.

<details><summary>Inspect the intermediate values</summary>

**Mean and centered reading**

**Original** · `[4.0, 6.0]`  
The test sample pulls the center up to 4.

**Fixed** · `[2.0, 8.0]`  
The center stays at the training mean of 2.

</details>

[Runnable example](cases/16_centering.py) · [Data leakage](https://scikit-learn.org/stable/common_pitfalls.html)

</details>

[Next case →](#case-17)

## Case 17

**The invisible class** · Evaluation

Report balanced accuracy. Each class should have equal influence.

```python
import numpy as np

y = np.array([0, 0, 0, 1])
pred = np.zeros_like(y)
hits = y == pred
score = hits.mean()
print(f"{score:.0%}")
```

**A** `75%`　**B** `50%`　**C** `25%`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `75%`.

Predicting zero every time gets three examples right but misses the entire minority class. The two class recalls are 100% and 0%.

```python
import numpy as np

y = np.array([0, 0, 0, 1])
pred = np.zeros_like(y)
hits = y == pred
recalls = [hits[y == k].mean() for k in (0, 1)]
score = np.mean(recalls)
print(f"{score:.0%}")
```

The corrected version prints `50%`.

Report per-class recall alongside its average. Decide how to handle missing classes before evaluating.

<details><summary>Inspect the intermediate values</summary>

**Values going into the mean**

**Original** · `[1, 1, 1, 0]`  
Each correct majority example contributes a vote.

**Fixed** · `[1.0, 0.0]`  
Each class contributes a single recall value.

</details>

[Runnable example](cases/17_recall.py) · [Balanced accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)

</details>

[Next case →](#case-18)

## Case 18

**A gradient from yesterday** · Training

Measure only the second loss gradient with respect to w. The two measurements are independent.

```python
import torch

w = torch.tensor(2., requires_grad=True)
(w ** 2).backward()
before = 0. if w.grad is None else w.grad.item()
(3 * w).backward()
print(w.grad.item())
```

**A** `4.0`　**B** `7.0`　**C** `3.0`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `7.0`.

The first derivative is 2w, which gives 4. The next backward pass adds 3 to the existing gradient buffer.

```python
import torch

w = torch.tensor(2., requires_grad=True)
(w ** 2).backward()
w.grad = None
before = 0. if w.grad is None else w.grad.item()
(3 * w).backward()
print(w.grad.item())
```

The corrected version prints `3.0`.

Clear the gradient between independent measurements. Keep it only for deliberate accumulation.

<details><summary>Inspect the intermediate values</summary>

**Gradient before and after backward**

**Original** · `[4.0, 7.0]`  
The old gradient survives and the second adds 3.

**Fixed** · `[0.0, 3.0]`  
Clearing the buffer isolates the second gradient.

</details>

[Runnable example](cases/18_grad_reset.py) · [Backward](https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html)

</details>

[Next case →](#case-19)

## Case 19

**When padding wins** · LLMs

Take the maximum over two real token scores. The last position is padding.

```python
import torch

s = torch.tensor([-3., -1., 7.])
keep = torch.tensor([True, True, False])
valid = s * keep
print(valid.max().item())
```

**A** `-1.0`　**B** `-3.0`　**C** `0.0`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `0.0`.

Multiplying the last score by zero leaves a new contender. Zero outranks both real scores, which are negative.

```python
import torch

s = torch.tensor([-3., -1., 7.])
keep = torch.tensor([True, True, False])
valid = s.masked_fill(~keep, -torch.inf)
print(valid.max().item())
```

The corrected version prints `-1.0`.

Fill excluded scores with negative infinity before a maximum. Define a separate policy for all-padding rows.

<details><summary>Inspect the intermediate values</summary>

**Contenders for the maximum**

**Original** · `[-3.0, -1.0, 0.0]`  
The padding slot at zero wins.

**Fixed** · `[-3.0, -1.0, '-inf']`  
Negative infinity excludes the last slot.

</details>

[Runnable example](cases/19_masked_max.py) · [Masked fill](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html)

</details>

[Next case →](#case-20)

## Case 20

**A threshold in the wrong units** · Inference

Count predictions with sigmoid probability at least 0.5. The model returns raw logits.

```python
import torch

z = torch.tensor([-1., 0.2, 1.])
positive = z >= 0.5
print(positive.sum().item())
```

**A** `1`　**B** `2`　**C** `3`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `1`.

A logit of zero maps to a probability of 0.5. The logit 0.2 already qualifies, but a threshold of 0.5 on the raw outputs rejects it.

```python
import torch

z = torch.tensor([-1., 0.2, 1.])
positive = z.sigmoid() >= 0.5
print(positive.sum().item())
```

The corrected version prints `2`.

Name the units of every threshold. Check a logit just above zero and one just below it.

<details><summary>Inspect the intermediate values</summary>

**Positive predictions**

**Original** · `[0, 0, 1]`  
The middle sample misses the threshold.

**Fixed** · `[0, 1, 1]`  
The middle and last samples cross the probability cutoff.

</details>

[Runnable example](cases/20_logits.py) · [Sigmoid](https://docs.pytorch.org/docs/stable/generated/torch.sigmoid.html)

</details>

[Next case →](#case-21)

## Case 21

**The second softmax** · Training

Compute cross-entropy from the raw model scores for the correct class, class 0.

```python
import torch

logits = torch.tensor([[2., 0.]])
y = torch.tensor([0])
x = logits.softmax(dim=1)
loss = torch.nn.CrossEntropyLoss()(x, y)
print(round(loss.item(), 3))
```

**A** `0.127`　**B** `0.693`　**C** `0.383`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `0.383`.

CrossEntropyLoss applies log-softmax internally. Feeding in probabilities compresses a two-point logit gap to about 0.762 before that step. The correct class pays a larger loss.

```python
import torch

logits = torch.tensor([[2., 0.]])
y = torch.tensor([0])
x = logits
loss = torch.nn.CrossEntropyLoss()(x, y)
print(round(loss.item(), 3))
```

The corrected version prints `0.127`.

Pass raw logits to this loss. Check a two-class example by taking the negative log of the correct class probability.

<details><summary>Inspect the intermediate values</summary>

**Probabilities used by the loss**

**Original** · `[0.6817, 0.3183]`  
The extra softmax weakens class 0.

**Fixed** · `[0.8808, 0.1192]`  
The loss sees the full logit gap.

</details>

[Runnable example](cases/21_two_softmaxes.py) · [Cross entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

</details>

[Next case →](#case-22)

## Case 22

**The diluted embedding** · Retrieval

Average the two real token values. Both zero positions are padding.

```python
import torch

x = torch.tensor([2., 6., 0., 0.])
keep = torch.tensor([1, 1, 0, 0]).bool()
pooled = x.mean()
print(pooled.item())
```

**A** `4.0`　**B** `2.0`　**C** `8.0`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `2.0`.

The padding contributes nothing to the sum, yet it doubles the divisor from two to four. The pooled value shrinks by half.

```python
import torch

x = torch.tensor([2., 6., 0., 0.])
keep = torch.tensor([1, 1, 0, 0]).bool()
assert keep.any()
pooled = x[keep].mean()
print(pooled.item())
```

The corrected version prints `4.0`.

Use the valid-token count as the divisor. Appending padding should leave the pooled vector unchanged.

<details><summary>Inspect the intermediate values</summary>

**Tokens in the divisor**

**Original** · `[2.0, 6.0, 0.0, 0.0]`  
Four entries count toward the mean.

**Fixed** · `[2.0, 6.0]`  
Only the two real tokens count.

</details>

[Runnable example](cases/22_mean_pool.py) · [Tensor mean](https://docs.pytorch.org/docs/stable/generated/torch.mean.html)

</details>

[Next case →](#case-23)

## Case 23

**An ignored label still counts** · LLMs

Report the mean negative log-likelihood over valid targets. The final target is ignored.

```python
import torch

p = torch.full((2, 2), 0.5).log()
y = torch.tensor([1, -100])
loss_fn = torch.nn.NLLLoss(reduction="none")
loss = loss_fn(p, y).mean()
print(round(loss.item(), 3))
```

**A** `0.347`　**B** `0.693`　**C** `1.386`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `0.347`.

The unreduced loss puts a zero in the ignored slot. A plain mean includes that slot in its divisor. The built-in mean excludes the ignored target.

```python
import torch

p = torch.full((2, 2), 0.5).log()
y = torch.tensor([1, -100])
loss_fn = torch.nn.NLLLoss(reduction="mean")
loss = loss_fn(p, y).mean()
print(round(loss.item(), 3))
```

The corrected version prints `0.693`.

Use the loss’s own mean reduction for this unweighted batch. Test that extra ignored labels leave the loss unchanged.

<details><summary>Inspect the intermediate values</summary>

**Slots in the loss mean**

**Original** · `[0.6931, 0.0]`  
The ignored slot contributes a zero and counts in the mean.

**Fixed** · `[0.6931]`  
The valid target alone determines the loss.

</details>

[Runnable example](cases/23_ignore_index.py) · [Negative log-likelihood](https://docs.pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html)

</details>

[Next case →](#case-24)

## Case 24

**The moving teacher** · Training

Train only the student. Measure whether the teacher received a gradient.

```python
import torch

t = torch.tensor(3., requires_grad=True)
s = torch.tensor(1., requires_grad=True)
target = t
((s - target) ** 2).backward()
g = t.grad
print(None if g is None else g.item())
```

**A** `None`　**B** `0.0`　**C** `4.0`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `4.0`.

The loss connects to both scalars. Its derivative with respect to the teacher is twice the difference between 3 and 1. A fixed target should have no gradient path.

```python
import torch

t = torch.tensor(3., requires_grad=True)
s = torch.tensor(1., requires_grad=True)
target = t.detach()
((s - target) ** 2).backward()
g = t.grad
print(None if g is None else g.item())
```

The corrected version prints `None`.

Detach a fixed target. In a fresh step, verify the teacher gradient stays None while the student gradient exists.

<details><summary>Inspect the intermediate values</summary>

**Gradients present for teacher and student**

**Original** · `[1, 1]`  
Both the teacher and student receive gradients.

**Fixed** · `[0, 1]`  
Only the student receives a gradient.

</details>

[Runnable example](cases/24_teacher.py) · [Detach](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html)

</details>

[Next case →](#case-25)

## Case 25

**The last token moved** · LLMs

Read the last real token from a left-padded sequence. Zero marks padding.

```python
import torch

ids = torch.tensor([0, 0, 7, 9])
mask = (ids != 0).long()
last = mask.sum() - 1
print(ids[last].item())
```

**A** `9`　**B** `0`　**C** `7`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `0`.

There are two real tokens, but they occupy indices 2 and 3. Subtracting one from the count points to index 1. Reversing the mask finds the last valid position even with left padding.

```python
import torch

ids = torch.tensor([0, 0, 7, 9])
mask = (ids != 0).long()
assert mask.any()
last = len(ids) - 1 - mask.flip(0).argmax()
print(ids[last].item())
```

The corrected version prints `9`.

Use positions to find the last token. Test left padding, right padding and an empty sequence.

<details><summary>Inspect the intermediate values</summary>

**Selected token position**

**Original** · `[0, 1, 0, 0]`  
Index 1 holds padding.

**Fixed** · `[0, 0, 0, 1]`  
Index 3 contains the final real token.

</details>

[Runnable example](cases/25_left_pad.py) · [Argmax](https://docs.pytorch.org/docs/stable/generated/torch.argmax.html)

</details>

[Next case →](#case-26)

## Case 26

**Rank or document ID?** · Retrieval

Return the zero-based descending rank of document 0. Scores are distinct.

```python
import numpy as np

scores = np.array([10., 40., 20.])
order = np.argsort(-scores)
ranks = order
print(ranks[0])
```

**A** `2`　**B** `0`　**C** `1`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `1`.

The sorted order gives a document ID at each rank. Its first entry names the winner, document 1. Document 0 is last, at rank 2.

```python
import numpy as np

scores = np.array([10., 40., 20.])
order = np.argsort(-scores)
ranks = np.argsort(order)
print(ranks[0])
```

The corrected version prints `2`.

Invert the permutation to get a rank for each document. Check that ranks[order] counts upward from zero.

<details><summary>Inspect the intermediate values</summary>

**What each position means**

**Original** · `[1, 2, 0]`  
Each entry names a document in sorted order.

**Fixed** · `[2, 0, 1]`  
Each entry gives the rank of that document.

</details>

[Runnable example](cases/26_rank_inverse.py) · [Argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html)

</details>

[Next case →](#case-27)

## Case 27

**Two middle values** · Evaluation

Report the midpoint of the two middle latencies for this even-sized batch.

```python
import torch

ms = torch.tensor([1., 2., 8., 9.])
mid = ms.median()
print(mid.item())
```

**A** `2.0`　**B** `5.0`　**C** `8.0`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `2.0`.

For an even number of values, torch.median returns the lower middle element. The two middle values are 2 and 8, whose midpoint is 5.

```python
import torch

ms = torch.tensor([1., 2., 8., 9.])
mid = ms.quantile(0.5, interpolation="linear")
print(mid.item())
```

The corrected version prints `5.0`.

Specify the interpolation rule. Use the 0.5 quantile with linear interpolation when the goal is the midpoint.

<details><summary>Inspect the intermediate values</summary>

**Values used for the median**

**Original** · `2.0`  
Only the lower middle latency contributes.

**Fixed** · `[2.0, 8.0]`  
Both central values contribute equally.

</details>

[Runnable example](cases/27_median.py) · [Median](https://docs.pytorch.org/docs/stable/generated/torch.median.html)

</details>

[Next case →](#case-28)

## Case 28

**Two crops per image** · Vision

Label two adjacent crops of each image. The crop order is A, A, B, B.

```python
import torch

y = torch.tensor([0, 1])
crops = torch.tensor([0, 0, 1, 1])
labels = y.repeat(2)
print((labels == crops).sum().item())
```

**A** `2`　**B** `4`　**C** `0`

<details>
<summary>Reveal the answer and fix</summary>

**A** · The original prints `2`.

Repeating the whole label vector produces A, B, A, B. Only the first and last positions match the crop order.

```python
import torch

y = torch.tensor([0, 1])
crops = torch.tensor([0, 0, 1, 1])
labels = y.repeat_interleave(2)
print((labels == crops).sum().item())
```

The corrected version prints `4`.

Repeat each label consecutively for grouped crops. Test the output against source IDs after augmentation.

<details><summary>Inspect the intermediate values</summary>

**Labels in crop order**

**Original** · `[0, 1, 0, 1]`  
The labels alternate across crops.

**Fixed** · `[0, 0, 1, 1]`  
Two adjacent crops now get the same label.

</details>

[Runnable example](cases/28_augment.py) · [Repeat interleave](https://docs.pytorch.org/docs/stable/generated/torch.repeat_interleave.html)

</details>

[Next case →](#case-29)

## Case 29

**A one-way label swap** · Vision

Swap binary segmentation labels 0 and 1. Count foreground pixels after the swap.

```python
import numpy as np

mask = np.array([0, 1, 0])
mask[mask == 0] = 1
mask[mask == 1] = 0
print(mask.sum())
```

**A** `2`　**B** `3`　**C** `0`

<details>
<summary>Reveal the answer and fix</summary>

**C** · The original prints `0`.

The first replacement converts both zeros to ones. The second pass sees three ones and clears all of them. It cannot distinguish newly written values from original ones.

```python
import numpy as np

mask = np.array([0, 1, 0])
mask = np.where(mask == 0, 1, 0)
print(mask.sum())
```

The corrected version prints `2`.

Compute both branches from the original mask. Swapping labels twice should reproduce the input.

<details><summary>Inspect the intermediate values</summary>

**Labels after swapping**

**Original** · `[0, 0, 0]`  
The second replacement clears all pixels.

**Fixed** · `[1, 0, 1]`  
Each output is computed from its original label.

</details>

[Runnable example](cases/29_swap.py) · [Where](https://numpy.org/doc/stable/reference/generated/numpy.where.html)

</details>

[Next case →](#case-30)

## Case 30

**A glimpse of the future** · LLMs

Build a causal allow mask for three tokens. Count how many keys the first query can see, including itself.

```python
import torch

grid = torch.ones(3, 3, dtype=torch.bool)
allowed = torch.tril(grid, diagonal=1)
print(allowed[0].sum().item())
```

**A** `3`　**B** `2`　**C** `1`

<details>
<summary>Reveal the answer and fix</summary>

**B** · The original prints `2`.

A diagonal offset of one keeps the first superdiagonal. The first query can read token 1, and the second can read token 2. Both can peek at a future token.

```python
import torch

grid = torch.ones(3, 3, dtype=torch.bool)
allowed = torch.tril(grid, diagonal=0)
print(allowed[0].sum().item())
```

The corrected version prints `1`.

Check every row against the rule key index ≤ query index. With no cached prefix, row i must allow exactly i + 1 keys.

<details><summary>Inspect the intermediate values</summary>

**Tokens each query can see**

**Original** · `[[1, 1, 0], [1, 1, 1], [1, 1, 1]]`  
Two cells above the diagonal leak a future token.

**Fixed** · `[[1, 0, 0], [1, 1, 0], [1, 1, 1]]`  
The rightmost allowed cell in every row sits on the diagonal.

</details>

[Runnable example](cases/30_causal.py) · [Lower triangle](https://docs.pytorch.org/docs/stable/generated/torch.tril.html)

</details>

[Finished! Return to the index](README.md#case-index)
