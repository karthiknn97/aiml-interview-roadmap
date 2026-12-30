# Interview Gems — ML Coding & Behavioral
> How interviewers probe this topic:
> - **ML coding round (45–60 min):** "implement X from scratch in NumPy or PyTorch", then extend it (vectorise, handle edge cases, add a backward pass, make it streaming). They score correctness, numerical stability, shapes, tests, and complexity talk — not cleverness.
> - **Typical asks (2024–2026):** attention or MHA, sampling (top-k/top-p, beam), BPE, k-means/kNN/logistic regression, metrics (AUC, IoU/NMS), BN backward, and data tasks in SQL or pandas (window features, dedup, point-in-time joins).
> - **Behavioral for MLEs:** a 30–45 min project deep-dive with relentless "why" drilling (metric, baseline, failure, impact) plus conflict, ambiguity and ownership stories. At senior level it is often weighted as much as a technical round.
> - **Red flags:** no edge-case tests; `exp` without max-subtraction; Python loops where a vectorised op exists, with no comment on the complexity; "we" stories with no numbers; blaming others for a failed launch.

**How to run any coding round:** restate the inputs, outputs and shapes → write the naive correct version → test on a tiny hand-checked example plus one edge case → vectorise or optimise → state the complexity and the numerical issues. Say the shapes out loud as comments.

---

# Part A — ML coding rounds

## Numerics and core losses

### K-01. Implement softmax and logsumexp that never overflow or produce NaN, including fully masked rows.  `★☆☆` `code`
**Why it's asked:** It is the warm-up for attention and CE; the follow-up on masked rows catches most people.
**Strong answer:**
```python
def logsumexp(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)                # all -inf row -> avoid inf-inf
    return np.squeeze(m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)), axis)

def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
```
- Subtracting the max is exact (softmax is shift-invariant) and makes the largest exponent e⁰ = 1, so there is no overflow and the denominator is ≥ 1.
- A fully masked row (all −inf) gives max = −inf and −inf − (−inf) = NaN. Use a large finite negative (−1e9, or `finfo.min`) for masking, or zero out such rows explicitly.
**Follow-ups:**
- Why compute log-softmax as z − logsumexp(z) rather than log(softmax)? → softmax can underflow to 0 → log(0) = −inf; the subtraction form stays finite.
- In fp16, which mask value? → −1e9 overflows to −inf in fp16 (max ≈ 65504); use `torch.finfo(dtype).min` or −1e4.
**Trap:** "subtract the mean" or "clip the logits". Only subtracting the max guarantees no overflow.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md, https://cs231n.github.io/linear-classify/

### K-02. Implement batched cross-entropy from logits with integer labels, and return dL/dlogits.  `★☆☆` `code`
**Why it's asked:** The flashcard knows p − y; the round tests that you produce it with the correct reduction and indexing.
**Strong answer:**
```python
def ce_loss_grad(logits, y):            # logits (N,C), y int (N,)
    N = logits.shape[0]
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    loss = -logp[np.arange(N), y].mean()
    g = np.exp(logp)
    g[np.arange(N), y] -= 1
    return loss, g / N                  # /N because loss is a mean
```
- Gather with `logp[np.arange(N), y]`, not `logp[:, y]` (which is an N×N matrix — a classic bug).
- **Test with a finite-difference check:** perturb one logit by ε = 1e-5, compare (L(z+ε) − L(z−ε))/2ε with g; the relative error should be < 1e-6 in float64.
**Follow-ups:**
- Label smoothing ε? → target = (1−ε)·onehot + ε/C; gradient = softmax − target.
- `ignore_index` for padding tokens? → Mask those rows and divide by the number of valid rows, not N.
**Trap:** forgetting the 1/N on the gradient when the loss is a mean, so the effective learning rate scales with the batch size.
**Source:** https://cs231n.github.io/linear-classify/, https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-03. Implement logistic regression with gradient descent and L2. What are the numerical pitfalls?  `★☆☆` `code`
**Why it's asked:** It is the most common classic-ML coding ask; they check stable BCE and correct regularisation.
**Strong answer:**
```python
def fit_logreg(X, y, lr=0.1, l2=1e-3, epochs=500):
    n, d = X.shape; w = np.zeros(d); b = 0.0
    for _ in range(epochs):
        z = X @ w + b
        p = 0.5 * (1 + np.tanh(0.5 * z))                 # overflow-free sigmoid
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * w @ w
        gw = X.T @ (p - y) / n + l2 * w                  # no L2 on bias
        gb = np.mean(p - y)
        w -= lr * gw; b -= lr * gb
    return w, b
```
- BCE from logits = log(1 + eᶻ) − y·z = `logaddexp(0, z) − y*z`, which is stable for large |z|. Never compute `log(sigmoid(z))`.
- Standardise the features, or GD converges slowly (ill-conditioned Hessian).
- Without L2, on linearly separable data ‖w‖ → ∞ (the loss keeps decreasing) — say this.
**Follow-ups:**
- Newton/IRLS? → H = Xᵀ diag(p(1−p)) X / n + λI; converges in ~10 iterations, at O(d³) per step.
- Multiclass? → Softmax regression; gradient Xᵀ(P − Y)/n.
**Trap:** regularising the bias, or using `1/(1+np.exp(-z))`, which overflows for z ≪ 0 (a warning, plus NaN in the loss).
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html, https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-04. Implement AUC without sklearn, correctly handling ties.  `★★☆` `code`
**Why it's asked:** It tests whether you know AUC = P(score⁺ > score⁻), and O(n log n) vs O(n²).
**Strong answer:**
```python
def auc(y, s):                                # y in {0,1}, s scores
    o = np.argsort(s, kind="mergesort"); s_sorted = s[o]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):                          # average ranks over ties
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]: j += 1
        ranks[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
```
- This is the Mann–Whitney U statistic: U = Σranks⁺ − n₁(n₁+1)/2; AUC = U/(n₁n₀). Ties count as 1/2 via average ranks. O(n log n).
- Edge case: n₁ = 0 or n₀ = 0 → AUC is undefined; raise an error or return NaN.
**Follow-ups:**
- Streaming or huge n? → Bucket the scores into a histogram (e.g. 10⁴ bins) and sum TPR/FPR trapezoids; this is approximate.
- Group-AUC for recsys? → Compute AUC per user and take an impression-weighted average; this removes between-user score differences.
**Trap:** the O(n²) pairwise loop, or a trapezoid over thresholds that ignores ties (biased with discrete scores).
**Source:** https://huyenchip.com/ml-interviews-book/, https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

## Classic algorithms

### K-05. Implement k-means with k-means++ initialisation. What breaks in practice?  `★★☆` `code`
**Why it's asked:** The flashcard covers the objective; here they check that the init is correct, the code is vectorised, and the edge cases are handled.
**Strong answer:**
```python
def kmeans(X, k, iters=100, rng=np.random.default_rng(0)):
    C = [X[rng.integers(len(X))]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):                                   # k-means++: P ∝ D(x)^2
        i = rng.choice(len(X), p=d2 / d2.sum())
        C.append(X[i]); d2 = np.minimum(d2, ((X - X[i]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)   # (n,k) memory!
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j)
                         else X[d2.argmax()] for j in range(k)])   # empty cluster
        if np.allclose(newC, C): break
        C = newC
    return C, lab
```
- k-means++ gives an O(log k)-competitive expected objective; each init step costs O(nd).
- The (n, k, d) broadcast is memory-heavy → use ‖x‖² + ‖c‖² − 2x·c (as in K-06).
- Re-seed empty clusters (e.g. with the farthest point). If d2.sum() = 0 (duplicate points), fall back to a uniform choice.
**Follow-ups:**
- Mini-batch k-means? → Update the centroids with per-centroid learning rate 1/count on small batches; scales to 10⁸ points.
**Trap:** stopping on "labels unchanged" without a max-iteration cap, or initialising with k uniformly random points (poor local minima).
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html, https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-06. Implement kNN classification with fully vectorised distances.  `★☆☆` `code`
**Why it's asked:** The "no loops" distance trick appears in CS231n and in many screens.
**Strong answer:**
```python
def pairwise_sq(A, B):                     # (m,d),(n,d) -> (m,n)
    d = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0)                # float error can give tiny negatives

def knn_predict(Xtr, ytr, Xte, k):
    D = pairwise_sq(Xte, Xtr)
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]    # O(n) per row, unsorted
    return np.array([np.bincount(v).argmax() for v in ytr[idx]])
```
- `argpartition` is O(n) per row instead of O(n log n) for a full argsort.
- Clamp at 0 before `sqrt`, or you get NaN.
- Memory is m × n floats → process the test set in chunks.
**Follow-ups:**
- Tie-breaking in the vote? → Distance-weighted votes, or fall back to k−1.
- Large n? → KD-tree for d ≲ 20; ANN (HNSW/FAISS) for high d.
**Trap:** forgetting feature scaling; one large-range feature dominates the Euclidean distance.
**Source:** https://cs231n.github.io/classification/, https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html

### K-07. Find the best decision-tree split on a numeric feature in O(n log n).  `★★☆` `code`
**Why it's asked:** It reveals whether you understand how trees are actually trained (sort + prefix sums), not just Gini formulas.
**Strong answer:**
```python
def best_split(x, y):                          # y in {0,1}
    o = np.argsort(x); x, y = x[o], y[o]
    n = len(y); nl = np.arange(1, n); nr = n - nl
    pl = np.cumsum(y)[:-1]; pr = y.sum() - pl  # positives left/right
    gini = lambda p, m: 2 * (p / m) * (1 - p / m)
    w = (nl * gini(pl, nl) + nr * gini(pr, nr)) / n
    valid = x[1:] != x[:-1]                    # can't split equal values
    if not valid.any(): return None
    i = np.argmin(np.where(valid, w, np.inf))
    return (x[i] + x[i + 1]) / 2, w[i]
```
- After one sort, each candidate threshold is O(1) via prefix sums → O(n log n) per feature, versus O(n²) naively.
- For regression, use the SSE via prefix sums of y and y²: SSE = Σy² − (Σy)²/m.
- GBDT libraries (LightGBM, XGBoost hist) pre-bin features into ≤255 bins → O(n) histogram + O(bins) scan.
**Follow-ups:**
- Categorical features? → Sort the categories by their mean target (optimal for binary or regression targets, the Fisher result), then scan as numeric.
**Trap:** splitting between equal x values (a threshold that doesn't separate anything), or recomputing Gini from scratch at each threshold.
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html

### K-08. Implement vectorised IoU and greedy NMS. Make it class-aware without a per-class loop.  `★★☆` `code`
**Why it's asked:** It is a standard CV coding ask; the flashcards cover the definitions, the round tests the implementation details.
**Strong answer:**
```python
def iou_one_to_many(b, B):                       # boxes as x1,y1,x2,y2
    x1 = np.maximum(b[0], B[:, 0]); y1 = np.maximum(b[1], B[:, 1])
    x2 = np.minimum(b[2], B[:, 2]); y2 = np.minimum(b[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (area(b) + area(B) - inter + 1e-9)

def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        order = order[1:][iou_one_to_many(boxes[i], boxes[order[1:]]) <= thr]
    return keep
```
- **Class-aware trick:** offset each box by `cls * (boxes.max() + 1)` so boxes of different classes never overlap, then run one NMS (torchvision's `batched_nms` does this).
- Clip the intersection at 0 (separate boxes would otherwise give a negative × negative = positive area). Use the +1-pixel convention only if the dataset uses inclusive integer coordinates (old VOC).
- Worst case O(n²); pre-filter by a score threshold and cap at the top ~1000 boxes.
**Follow-ups:**
- Soft-NMS? → Decay scores by e^(−IoU²/σ) instead of removing; this helps with crowded scenes (pedestrians).
**Trap:** forgetting the clip, or sorting ascending; both silently give wrong results.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md, https://cs231n.github.io/convolutional-networks/

## Deep-learning building blocks

### K-09. Implement multi-head self-attention with a causal mask (NumPy or PyTorch).  `★★☆` `code`
**Why it's asked:** It is the #1 LLM-era coding ask (Anthropic and others per public reports); the bugs are all in reshape/transpose.
**Strong answer:**
```python
def mha(x, Wq, Wk, Wv, Wo, h, causal=True):      # x (B,T,D)
    B, T, D = x.shape; dk = D // h
    split = lambda t: t.reshape(B, T, h, dk).transpose(0, 2, 1, 3)   # (B,h,T,dk)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dk)                   # (B,h,T,T)
    if causal:
        s = np.where(np.tril(np.ones((T, T), bool)), s, -1e9)
    a = softmax(s, axis=-1)
    o = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, D)              # merge heads
    return o @ Wo
```
- Reshape to (B, T, h, dk) **then** transpose; reshaping straight to (B, h, T, dk) scrambles tokens and heads without any error.
- Merge heads: transpose back before reshape. In PyTorch, `.contiguous()` is needed before `.view` (see K-23).
- Cost: O(B·h·T²·dk) time, O(B·h·T²) memory for the scores.
**Follow-ups:**
- Add a padding mask? → Combine the key-padding mask (B,1,1,T) with the causal mask (1,1,T,T) by logical AND, via broadcasting.
- KV cache for decoding? → Append the new k, v of shape (B,h,1,dk) to the cache; the query is only the last token → O(T) per step.
**Trap:** applying softmax over the wrong axis (queries instead of keys), or masking after the softmax.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-10. Implement batch norm forward and backward (training mode) in compact form.  `★★★` `derive`
**Why it's asked:** It is the classic CS231n derivation; it tests chain rule through mean and variance.
**Strong answer:**
```python
def bn_forward(x, g, b, eps=1e-5):            # x (N,D)
    mu, var = x.mean(0), x.var(0)              # biased var in training
    xhat = (x - mu) / np.sqrt(var + eps)
    return g * xhat + b, (xhat, g, var, eps)

def bn_backward(dout, cache):
    xhat, g, var, eps = cache
    dg, db = (dout * xhat).sum(0), dout.sum(0)
    dxh = dout * g
    dx = (dxh - dxh.mean(0) - xhat * (dxh * xhat).mean(0)) / np.sqrt(var + eps)
    return dx, dg, db
```
- Derivation: dx = (1/σ)·(dx̂ − mean(dx̂) − x̂·mean(dx̂·x̂)). The two subtracted terms come from the gradient through μ and σ².
- Inference uses running statistics: running = m·running + (1−m)·batch (PyTorch momentum 0.1 weights the *new* batch stat). PyTorch stores the **unbiased** variance in the running estimate.
**Follow-ups:**
- Sanity property of dx? → Each column of dx sums to 0 and is orthogonal to x̂ (the normalisation removes those directions).
- Conv BN? → Treat (N, H, W) as the batch axis: reshape to (N·H·W, C).
**Trap:** forgetting the paths through μ and σ (treating them as constants), which gives dx = dx̂/σ and fails the gradient check.
**Source:** https://cs231n.github.io/neural-networks-2/

### K-11. Implement conv2d forward via im2col. What is the complexity and memory cost?  `★★☆` `code`
**Why it's asked:** It shows that you know conv = GEMM, which is how cuDNN-style kernels and the old Caffe worked.
**Strong answer:**
```python
def conv2d(x, w, stride=1, pad=0):              # x (N,C,H,W), w (F,C,kh,kw)
    N, C, H, W = x.shape; F, _, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))
    win = win[:, :, ::stride, ::stride]          # (N,C,Ho,Wo,kh,kw)
    Ho, Wo = win.shape[2:4]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * Ho * Wo, C * kh * kw)
    out = cols @ w.reshape(F, -1).T              # one big GEMM
    return out.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)
```
- Output size: Ho = ⌊(H + 2p − kh)/s⌋ + 1.
- FLOPs ≈ 2·N·F·Ho·Wo·C·kh·kw. The im2col buffer is kh·kw times larger than the input (9× for 3×3) — the price of using a fast GEMM.
- This is cross-correlation (no kernel flip), which is what DL frameworks call convolution.
**Follow-ups:**
- Backward? → dW = dOutᵀ·cols (reshaped); dX = col2im(dOut·W), where col2im **adds** the overlapping contributions.
- Depthwise conv? → groups = C; im2col per channel; FLOPs shrink by a factor of F.
**Trap:** making the reshape order of cols inconsistent with `w.reshape(F, -1)` (C, kh, kw order), which gives wrong output with no error.
**Source:** https://cs231n.github.io/convolutional-networks/

### K-12. Build a minimal scalar autograd (micrograd-style) supporting +, ×, and backward().  `★★☆` `code`
**Why it's asked:** It tests understanding of reverse-mode AD: graph, topological order, gradient accumulation.
**Strong answer:**
```python
class V:
    def __init__(s, d, prev=()): s.d, s.g, s.prev, s._b = d, 0.0, prev, lambda: None
    def __add__(s, o):
        o = o if isinstance(o, V) else V(o); out = V(s.d + o.d, (s, o))
        def b(): s.g += out.g; o.g += out.g
        out._b = b; return out
    def __mul__(s, o):
        o = o if isinstance(o, V) else V(o); out = V(s.d * o.d, (s, o))
        def b(): s.g += o.d * out.g; o.g += s.d * out.g
        out._b = b; return out
    def backward(s):
        topo, seen = [], set()
        def build(v):
            if v not in seen: seen.add(v); [build(c) for c in v.prev]; topo.append(v)
        build(s); s.g = 1.0; [v._b() for v in reversed(topo)]
```
- **`+=` not `=`:** a node used twice (x*x, or a shared weight) must accumulate gradients from every path.
- **Topological order** ensures a node's grad is complete before it propagates further.
**Follow-ups:**
- Add tanh? → out = tanh(x); backward: x.g += (1 − out.d²)·out.g.
- Why does PyTorch need `zero_grad()`? → For exactly this accumulation semantics; grads persist across `backward()` calls.
**Trap:** recursive backward without a topological sort, which double-counts or uses incomplete gradients for shared nodes.
**Source:** https://github.com/karpathy/micrograd

## LLM decoding and tokenisation

### K-13. Implement one BPE training merge step, and say what makes the naive version slow.  `★★☆` `code`
**Why it's asked:** The flashcard covers the BPE concept; the round checks the merge mechanics and complexity.
**Strong answer:**
```python
from collections import Counter
def bpe_step(vocab):                       # {tuple(symbols): freq}
    pairs = Counter()
    for w, f in vocab.items():
        for a, b in zip(w, w[1:]): pairs[(a, b)] += f
    best = max(pairs, key=pairs.get)       # tie-break: make deterministic
    new = {}
    for w, f in vocab.items():
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                out.append(w[i] + w[i + 1]); i += 2
            else: out.append(w[i]); i += 1
        new[tuple(out)] = new.get(tuple(out), 0) + f
    return new, best
```
- Work on **word types with counts**, not on the raw corpus. Merges are left-to-right and non-overlapping ("aaa" with (a,a) → "aa a").
- Naive cost is O(merges × vocabulary size); production tokenizers update only the pairs affected by the merge, using an index from pair → words and a heap.
- **Encoding** new text: apply the learned merges in **learned priority order** (rank), not by frequency in the new text.
**Follow-ups:**
- Why byte-level BPE (GPT-2)? → A base vocabulary of 256 bytes means there is never an unknown token; the pre-tokeniser regex keeps merges from crossing word/space boundaries.
**Trap:** non-deterministic tie-breaking (dict order or set iteration), so two runs give different vocabularies.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-14. Implement top-p (nucleus) sampling with temperature.  `★★☆` `code`
**Why it's asked:** It is a short task with several off-by-one traps.
**Strong answer:**
```python
def sample_top_p(logits, p=0.9, T=1.0, rng=np.random.default_rng()):
    probs = softmax(logits / max(T, 1e-6))
    o = np.argsort(-probs)
    c = np.cumsum(probs[o])
    cut = np.searchsorted(c, p) + 1      # smallest prefix with mass >= p
    keep = o[:cut]
    q = probs[keep] / probs[keep].sum()   # renormalise
    return rng.choice(keep, p=q)
```
- Always keep at least one token (the `+1` handles a top-1 token with mass > p).
- Order: temperature → (top-k) → top-p → renormalise → sample. T → 0 means greedy; handle T = 0 explicitly as argmax.
- Batched PyTorch version: sort, cumsum, mask `cumsum − probs > p` (shift by one so the token that crosses p is kept), then `scatter` back.
**Follow-ups:**
- min-p sampling? → Keep tokens with prob ≥ min_p × max_prob; it adapts to the model's confidence.
**Trap:** masking `cumsum > p` without the shift, which drops the token that crosses the threshold and can leave an empty set.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-15. Implement beam search with EOS handling and length normalisation.  `★★★` `code`
**Why it's asked:** Finished beams and length bias are where most implementations break.
**Strong answer:**
```python
def beam_search(step_logp, bos, eos, k=4, max_len=50, alpha=0.6):
    beams, done = [([bos], 0.0)], []
    for _ in range(max_len):
        cand = []
        for seq, s in beams:
            lp = step_logp(seq)                          # (V,) log-probs
            for t in np.argpartition(lp, -k)[-k:]:
                cand.append((seq + [int(t)], s + lp[t]))
        cand.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for seq, s in cand:
            (done if seq[-1] == eos else beams).append((seq, s))
            if len(beams) == k: break
        if not beams: break
    return max(done + beams, key=lambda c: c[1] / ((5 + len(c[0])) / 6) ** alpha)  # GNMT LP
```
- Sum **log**-probs (multiplying probs underflows). Keep k *live* beams; finished hypotheses move to `done`.
- Without length normalisation, beam search prefers short outputs (each token adds a negative log-prob).
- Batched implementations flatten to (B·k, V) and take a top-k over k·V.
**Follow-ups:**
- Early stopping? → Stop when the best finished normalised score ≥ the best possible score of any live beam.
- Why is beam search bad for chat? → It maximises likelihood, giving bland, repetitive text; use sampling.
**Trap:** keeping finished beams in the live set, so they get extended past EOS or take up beam slots.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

## Data structures and streaming

### K-16. Implement an LRU cache for embedding lookups. What changes in production?  `★☆☆` `code`
**Why it's asked:** It mixes DSA with ML serving (hot user/item embeddings).
**Strong answer:**
```python
from collections import OrderedDict
class LRU:
    def __init__(s, cap): s.cap, s.d = cap, OrderedDict()
    def get(s, k):
        if k not in s.d: return None
        s.d.move_to_end(k); return s.d[k]
    def put(s, k, v):
        s.d[k] = v; s.d.move_to_end(k)
        if len(s.d) > s.cap: s.d.popitem(last=False)
```
- O(1) for get and put (a hash map plus a doubly linked list). Without OrderedDict, implement the list with sentinel head and tail nodes.
- **Production:** thread safety (lock or sharded caches); a TTL, so embeddings are refreshed when the model version changes; the **cache key must include the model version**; size by bytes, not count.
**Follow-ups:**
- LRU vs LFU for embeddings? → Popularity is heavy-tailed and stable → LFU or TinyLFU admission does better; LRU is vulnerable to scans (a batch job evicts the hot set).
**Trap:** using a list and `list.remove`, which is O(n) per access.
**Source:** https://neetcode.io/roadmap

### K-17. Sample k items uniformly from a stream of unknown length (reservoir sampling), and prove it.  `★★☆` `code`
**Why it's asked:** It is a frequent "data at scale" coding question with a short proof.
**Strong answer:**
```python
def reservoir(stream, k, rng=random.Random(0)):
    R = []
    for i, x in enumerate(stream):
        if i < k: R.append(x)
        else:
            j = rng.randint(0, i)          # inclusive: P(j<k) = k/(i+1)
            if j < k: R[j] = x
    return R
```
- **Proof:** item i enters with probability k/(i+1); at a later step t it survives with probability 1 − (k/(t+1))·(1/k) = t/(t+1). The product telescopes: k/(i+1) · (i+1)/(i+2) ··· (n−1)/n = k/n. ✓
- O(n) time, O(k) memory. Algorithm L skips ahead geometrically, needing O(k log(n/k)) random numbers.
**Follow-ups:**
- Distributed? → Give each item a random key u ~ U(0,1) and keep the k smallest keys per shard, then merge (top-k of the union).
**Trap:** `randint(0, i-1)` (off by one) or `random() < k/i`, which biases the sample.
**Source:** https://en.wikipedia.org/wiki/Reservoir_sampling

### K-18. Weighted random sampling: one draw from fixed weights, many draws, and a weighted reservoir.  `★★☆` `code`
**Why it's asked:** It is used for negative sampling and data mixing; interviewers chain the three variants.
**Strong answer:**
```python
import bisect, itertools, random
cdf = list(itertools.accumulate(weights))                 # O(n) once
def draw(): return bisect.bisect_right(cdf, random.random() * cdf[-1])   # O(log n)
# without replacement / streaming (Efraimidis–Spirakis A-Res):
#   key_i = u_i ** (1 / w_i), u ~ U(0,1); keep the k largest keys in a min-heap
```
- Prefix sums + binary search: O(n) setup, O(log n) per draw. The **alias method** (Vose) gives O(1) per draw after O(n) setup — best for millions of draws (word2vec uses a big lookup table for unigram^0.75).
- A-Res handles a stream with O(n log k) time and gives weighted sampling **without** replacement.
- In log space for stability: key = log(u)/w.
**Follow-ups:**
- Weights change often? → Use a Fenwick (binary indexed) tree: O(log n) update and O(log n) sample.
**Trap:** `bisect_left` on a CDF that contains zero-weight items can select a zero-weight item when the random number lands exactly on a boundary.
**Source:** https://en.wikipedia.org/wiki/Reservoir_sampling

### K-19. Compute the mean and variance of a stream in one pass without catastrophic cancellation, and merge two partial results.  `★★☆` `code`
**Why it's asked:** It is a common follow-up for feature pipelines and BN statistics; E[x²] − E[x]² is the trap.
**Strong answer:**
```python
def welford(xs):
    n, mean, M2 = 0, 0.0, 0.0
    for x in xs:
        n += 1; d = x - mean
        mean += d / n
        M2 += d * (x - mean)            # uses updated mean
    return mean, (M2 / (n - 1) if n > 1 else float("nan"))

def merge(a, b):                         # (n, mean, M2) each — Chan et al.
    n = a[0] + b[0]; d = b[1] - a[1]
    return n, a[1] + d * b[0] / n, a[2] + b[2] + d * d * a[0] * b[0] / n
```
- E[x²] − E[x]² cancels catastrophically when mean ≫ std (e.g. timestamps around 1.7e9 with std 10 → the result can be garbage or even negative in float64).
- `merge` makes it parallel (map-reduce, per-GPU statistics, as in SyncBN).
**Follow-ups:**
- Exponentially weighted version? → mean ← mean + α·d; var ← (1−α)(var + α·d²).
**Trap:** the two-pass "sum then sum of squares" in float32 on large-offset data.
**Source:** https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance

## PyTorch gotchas

### K-20. Explain `model.eval()` vs `torch.no_grad()` vs `torch.inference_mode()`. Which do you need for validation?  `★☆☆` `trap`
**Why it's asked:** Confusing them gives wrong metrics or OOM; it is a top screen question.
**Strong answer:**
- `model.eval()` changes **layer behaviour**: dropout off, BatchNorm uses running statistics. It does *not* disable autograd.
- `torch.no_grad()` stops **graph recording** (saves memory and time). It does *not* change dropout or BN.
- `torch.inference_mode()` is a stricter, faster `no_grad`: its tensors can never enter autograd later.
- Validation needs **both** `model.eval()` and `no_grad`/`inference_mode`, then `model.train()` before training resumes.
**Follow-ups:**
- What happens if you forget `.eval()` with BN and batch size 1? → BN uses the statistics of that single batch (noisy predictions), and `BatchNorm1d` raises "Expected more than 1 value per channel when training".
- Fine-tuning with a frozen BN? → Call `.eval()` on the BN modules after `model.train()`, because `train()` resets all submodules.
**Trap:** "`no_grad` puts the model in eval mode". It doesn't; the validation metrics then include dropout noise.
**Source:** https://pytorch.org/docs/stable/notes/autograd.html

### K-21. Memory grows every iteration until OOM. The loop does `total_loss += loss`. Why, and what other `detach` pitfalls exist?  `★★☆` `debug`
**Why it's asked:** It is a real bug that every practitioner has hit.
**Strong answer:**
- `loss` is a tensor attached to the graph; summing it keeps **every iteration's graph alive**. Use `total_loss += loss.item()` (or `loss.detach()`).
- The same happens when storing logits or hidden states in a list for later metrics → `.detach().cpu()`.
- `detach()` shares **storage** with the original: modifying the detached tensor in place also changes the original, and autograd may raise a version-counter error. Use `.detach().clone()` for an independent copy.
- In RNNs or TBPTT, detach the hidden state between chunks, or backprop runs through the whole history.
**Follow-ups:**
- `.item()` cost? → It forces a GPU→CPU sync each step; for speed, accumulate on GPU with a detached tensor and sync once per log interval.
**Trap:** calling `torch.cuda.empty_cache()`; it doesn't free memory that tensors still reference.
**Source:** https://pytorch.org/docs/stable/notes/autograd.html

### K-22. "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation." Fix it.  `★★☆` `debug`
**Why it's asked:** It tests your understanding of saved tensors and version counters.
**Strong answer:**
- Autograd saves some tensors for backward (e.g. `sigmoid` and `tanh` save their **output**; `mul` saves its inputs). An in-place op (`x += 1`, `relu_(inplace=True)`, `x[mask] = 0`) bumps the version counter; backward detects the mismatch.
- **Fix:** use the out-of-place op (`x = x + 1`, `torch.where`), or `.clone()` before modifying. Use `torch.autograd.set_detect_anomaly(True)` to get the forward traceback of the culprit.
- `nn.ReLU(inplace=True)` is safe only when nothing else needs its input (common in CNNs right after BN).
**Follow-ups:**
- Why use in-place ops at all? → To save activation memory; the win is usually small compared with the risk, outside tight memory budgets.
**Trap:** "wrap it in `no_grad`". That silences the error by cutting off the gradient, so the model stops learning.
**Source:** https://pytorch.org/docs/stable/notes/autograd.html

### K-23. `.view()` throws "view size is not compatible with input tensor's size and stride". Explain `.contiguous()`, `.view` vs `.reshape`.  `★☆☆` `trap`
**Why it's asked:** It appears in every attention implementation (merging heads after a transpose).
**Strong answer:**
- `transpose` and `permute` only change **strides**; the memory layout stays the same, so the tensor is no longer contiguous in row-major order.
- `.view` never copies, so it needs strides compatible with the new shape → fails after a transpose. `.contiguous()` makes a copy in the new order; `.reshape` = view if possible, otherwise copy.
- Pattern: `o.transpose(1, 2).contiguous().view(B, T, D)`, or `.reshape(B, T, D)`.
**Follow-ups:**
- Why care whether reshape copies? → A hidden copy costs memory and bandwidth in hot loops, and a view shares storage — writes propagate to the original.
**Trap:** "use reshape everywhere, they're the same". Aliasing semantics differ: a write through a view mutates the original; a copy doesn't.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-24. List the DataLoader pitfalls that silently hurt training (randomness, Windows, memory, speed).  `★★☆` `debug`
**Why it's asked:** Data-loading bugs don't crash; they degrade results.
**Strong answer:**
- **Duplicate augmentation randomness:** forked workers copy the parent's RNG state. Old PyTorch versions (before 1.9) gave every worker the same NumPy random state, so "random" crops were identical across workers. Seed NumPy and `random` in `worker_init_fn` from `torch.initial_seed()`, and pass a `generator` for reproducibility.
- **Windows/macOS spawn:** `num_workers > 0` needs the `if __name__ == "__main__":` guard; the dataset and lambdas must be picklable.
- **Memory growth with workers:** Python lists of objects in the Dataset get copied on access (refcounts touch the pages) → store metadata as NumPy arrays or Arrow.
- **Speed:** `pin_memory=True` + `.to(device, non_blocking=True)`, `persistent_workers=True`, and enough `prefetch_factor`; check GPU utilisation.
- **`drop_last`** with BN and tiny last batches; `shuffle=True` only for the training set.
**Follow-ups:**
- How do you detect a data-loading bottleneck? → GPU utilisation drops between steps; time `next(iter)` vs the step time; the profiler shows idle GPU time.
**Trap:** "set `torch.manual_seed` once and everything is reproducible". Workers, cuDNN algorithm choice and atomics still introduce non-determinism.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

### K-25. Implement gradient accumulation over 4 micro-batches correctly (with AMP).  `★★☆` `code`
**Why it's asked:** It is a common "make it fit in memory" follow-up; the scaling and zero_grad placement are often wrong.
**Strong answer:**
```python
accum = 4
scaler = torch.amp.GradScaler("cuda"); opt.zero_grad(set_to_none=True)
for i, (x, y) in enumerate(loader):
    with torch.autocast("cuda", dtype=torch.float16):
        loss = crit(model(x), y) / accum          # scale so grads average
    scaler.scale(loss).backward()                 # grads accumulate
    if (i + 1) % accum == 0:
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
```
- Divide by `accum`, or the effective learning rate is ×4.
- Unscale **before** clipping, or you clip scaled gradients.
- BatchNorm still sees the micro-batch size (the statistics don't accumulate) → use GroupNorm/LayerNorm or SyncBN if that matters.
- In DDP, use `model.no_sync()` on the non-final micro-steps to skip redundant all-reduces.
**Follow-ups:**
- Is the result identical to a 4× batch? → For mean losses with equal micro-batch sizes, yes up to floating-point error (except BN and dropout randomness).
**Trap:** `zero_grad()` every iteration, which throws away the accumulation.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md

## SQL / pandas for applied ML

### K-26. Write SQL for a "transactions in the previous 7 days" feature per transaction, without leakage.  `★★☆` `code`
**Why it's asked:** Window functions are the bread and butter of feature engineering, and the frame clause is the trap.
**Strong answer:**
```sql
SELECT t.txn_id, t.user_id, t.ts,
       COUNT(*) OVER w - 1          AS txn_7d,      -- minus current row
       SUM(amount) OVER w - amount  AS amt_7d
FROM txns t
WINDOW w AS (PARTITION BY user_id ORDER BY ts
             RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW);
```
- **ROWS vs RANGE:** `ROWS 6 PRECEDING` = the last 6 *rows*, not 7 days. You need `RANGE` with an interval (Postgres 11+, BigQuery uses `RANGE` on UNIX seconds).
- **Leakage:** the current row and its **same-timestamp peers** are included in a `RANGE` frame → subtract the current row, or use Postgres `EXCLUDE GROUP`, or a self-join with `t2.ts < t1.ts`.
- If the label is decided at authorisation time, exclude events that arrived **after** the decision time (ingestion lag), not just after the event time.
**Follow-ups:**
- Time since the previous transaction? → `ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts)`.
- At 10⁹ rows? → Precompute daily aggregates and combine them with an intraday streaming counter (a "lambda" feature).
**Trap:** `GROUP BY user_id` over the whole table, which uses future transactions for past rows.
**Source:** https://docs.feast.dev/getting-started/concepts/point-in-time-joins

### K-27. Deduplicate an event table where the same event is ingested multiple times, keeping the latest version.  `★☆☆` `code`
**Why it's asked:** Duplicate events inflate labels and features; it is a screen-level SQL task.
**Strong answer:**
```sql
SELECT * FROM (
  SELECT e.*, ROW_NUMBER() OVER (PARTITION BY event_id
                                 ORDER BY ingested_at DESC) AS rn
  FROM events e) x
WHERE rn = 1;
```
- `ROW_NUMBER` picks exactly one row; `RANK` keeps ties (duplicates survive if `ingested_at` is equal) → add a tie-breaker column.
- With no `event_id`: dedupe on a business key (user, type, ts rounded to the second, payload hash).
- pandas: `df.sort_values("ingested_at").drop_duplicates("event_id", keep="last")`.
**Follow-ups:**
- Near-duplicate clicks (double-clicks within 2 s)? → `LAG(ts)` per user and item, and drop rows where the gap is < 2 s.
**Trap:** `SELECT DISTINCT *`, which fails when any column (e.g. `ingested_at`) differs between copies.
**Source:** https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html

### K-28. Join labels to the latest feature snapshot *as of* each label time, in pandas and SQL.  `★★☆` `code`
**Why it's asked:** It is the coding form of point-in-time correctness.
**Strong answer:**
```python
train = pd.merge_asof(labels.sort_values("ts"), feats.sort_values("ts"),
                      on="ts", by="user_id", direction="backward",
                      allow_exact_matches=False,          # strictly before
                      tolerance=pd.Timedelta("30D"))      # stale -> NaN
```
```sql
SELECT l.*, f.*
FROM labels l
LEFT JOIN LATERAL (SELECT * FROM feats f
                   WHERE f.user_id = l.user_id AND f.ts < l.ts
                   ORDER BY f.ts DESC LIMIT 1) f ON TRUE;
```
- Both inputs must be sorted on the `on` key for `merge_asof`. `tolerance` prevents joining a 2-year-old snapshot.
- Without LATERAL (e.g. BigQuery/Spark): join on `f.ts < l.ts`, then `ROW_NUMBER()` partitioned by the label row, ordered by `f.ts DESC`, and keep rn = 1 (watch out for the blow-up on big tables).
**Follow-ups:**
- Features land with a 6 h delay? → Shift: compare with `l.ts - INTERVAL '6 hours'` to mimic availability at serving time.
**Trap:** a regular join on user_id with the *current* feature table.
**Source:** https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html, https://docs.feast.dev/getting-started/concepts/point-in-time-joins

### K-29. Implement target (mean) encoding for a high-cardinality categorical feature without leakage.  `★★☆` `code`
**Why it's asked:** Naive target encoding is the classic Kaggle-to-production leak.
**Strong answer:**
- **Leak:** encoding row i with a mean that includes y_i → rare categories get an encoding ≈ their own label → train AUC is huge, test AUC collapses.
- **Out-of-fold:** split into K folds; encode fold k using statistics from the other folds only. For temporal data, use **expanding means from the past** (`groupby().cumsum().shift()`).
- **Smoothing:** enc = (n·mean_c + m·global_mean)/(n + m), with m ≈ 10–100, which shrinks rare categories toward the prior.
```python
g = df.groupby("cat")["y"]
s, c = g.cumsum() - df["y"], g.cumcount()           # past-only (sorted by time)
df["te"] = (s + m * prior) / (c + m)
```
**Follow-ups:**
- At serving time? → Use statistics computed from all training data (or the online store), with the same smoothing; unseen categories → the prior.
**Trap:** `df.groupby("cat")["y"].transform("mean")` on the full training set.
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html

---

# Part B — Behavioral for ML engineers

## STAR + Metrics answer template (memorise it)
- **S — Situation (15 s):** company or team, product, scale (users, QPS, data volume).
- **T — Task (15 s):** *your* responsibility; the measurable goal; the constraint (latency, deadline, data).
- **A — Action (60–75 s, about 60% of the answer):** 2–4 decisions **you** made, each with *why* and the alternative you rejected. Mention one hard moment.
- **R — Result (20 s):** numbers at three levels — **offline** (AUC 0.81 → 0.86), **online** (+3.2% CTR, A/B with p < 0.01, 2 weeks), **business** (≈ $X M/yr, −30% review cost) — plus what shipped and who uses it.
- **+ L — Learning (10 s):** what you would do differently; what you changed in the process afterwards.
- **Red flags:** "we" everywhere; no baseline; no numbers or only offline numbers; blaming the PM or the data team; no failure story at all; >3 min monologue; can't explain the model choice beyond "it's state of the art".

### K-30. "Walk me through the ML project you're most proud of."  `★★☆` `scenario`
**Why it's asked:** It is the core of every MLE loop; the interviewer will drill down on any vague sentence for 30+ minutes.
**Strong answer:**
- **Choose** a project where you owned decisions end to end (problem framing → data → model → deployment → impact), with a measurable result and at least one hard trade-off.
- **Structure:** 2-minute STAR+M overview first, then *offer* the deep-dive areas ("I can go into the labelling strategy, the latency work, or the A/B design").
- Prepare a one-page sheet for the project: the metric and why, the baseline, the dataset (size, label source, split), the model iterations with deltas, serving architecture, latency and cost, the A/B result, what failed, and what you'd do next.
**Follow-ups:**
- "What was your specific contribution vs the team's?" → Name your decisions and artefacts explicitly.
- "If you had 2× the time?" → A concrete next experiment with its expected impact.
**Trap:** picking the most technically fancy project where you were a minor contributor; the drill-down exposes it in five minutes.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md, https://huyenchip.com/ml-interviews-book/contents/2.3.1-behavioral-questions.html

### K-31. Drill-down: "Why that metric? How did it connect to the business outcome?"  `★★☆` `why`
**Why it's asked:** It tests whether you chose metrics deliberately or by default.
**Strong answer:**
- Give the chain: business goal → online metric → offline proxy, and **evidence that they correlate** (e.g. "past launches showed +1% offline recall@50 ≈ +0.3% online add-to-cart").
- Explain the rejected alternatives: "Accuracy was useless at 0.5% positives; we used recall at 1% FPR because the ops team can review 1% of traffic."
- Mention the guardrails you tracked and one time a guardrail stopped a launch.
**Follow-ups:**
- "What if the offline metric improved but online didn't?" → Describe how you diagnosed it (skew, proxy mismatch) — see file 07, S-11 and S-33.
**Trap:** "AUC, because it's standard". There is no link to the decision the model drives.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-32. Drill-down: "What was the baseline, and how much better was ML?"  `★★☆` `why`
**Why it's asked:** Many "ML wins" are only better than nothing; interviewers look for intellectual honesty.
**Strong answer:**
- Name the **simplest credible baseline**: the existing rules, popularity, logistic regression, or the previous production model. Report the delta against it, not against random.
- Show the ladder: heuristic → GBDT (+X) → deep model (+Y), and explain why the extra complexity was worth Y (or why you stopped at the GBDT).
- If the baseline was strong, say so; "GBDT got 90% of the gain at 10% of the serving cost, so we shipped it" is a senior answer.
**Follow-ups:**
- "Was the improvement statistically significant?" → CIs from bootstrap or several seeds offline; A/B p-value and duration online.
**Trap:** comparing the final model with a weak strawman, or having no baseline because "the problem was new".
**Source:** https://developers.google.com/machine-learning/guides/rules-of-ml

### K-33. "Tell me about a model that failed in production."  `★★☆` `scenario`
**Why it's asked:** It tests ownership, debugging and the process improvements that followed.
**Strong answer:**
- **Situation:** what broke, how it was detected (monitoring vs a customer complaint — be honest), and the blast radius (users or $ affected, duration).
- **Actions:** immediate mitigation (rollback or fallback within X min), root cause (e.g. a training–serving skew from a timezone bug, or an upstream schema change), and the fix.
- **Prevention:** what you added — a feature-parity test, slice-level gates, drift alerts with runbooks, a canary stage. **This is the part they score most.**
- Show a blameless tone even if another team caused it.
**Follow-ups:**
- "How would you have caught it earlier?" → A specific check, and the time it would have saved.
**Trap:** a "failure" that is really a humblebrag ("we were too successful"), or blaming the data team.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-34. "Tell me about a disagreement with a PM (or manager) about what to build or ship."  `★★☆` `scenario`
**Why it's asked:** MLEs constantly negotiate scope, metrics and launch criteria.
**Strong answer:**
- Frame it as different **goals or information**, not personalities. Example: the PM wanted to ship a model with +2% CTR; you saw −8% recall for new users (a guardrail slice).
- **Actions:** quantified the risk with data, proposed options (ship with a fallback for new users; a 1-week fix; ship to 50%), and agreed a decision rule in advance (a "disagree and commit" threshold).
- **Result:** the outcome with numbers, and how the relationship or process improved (e.g. slice guardrails added to the launch checklist).
**Follow-ups:**
- "What if they overruled you?" → Commit, document the risk, add monitoring, and revisit with data.
**Trap:** a story where you were simply right and the PM was wrong, with no empathy for their constraints.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-35. "Tell me about shipping something under high ambiguity (unclear labels, unclear success metric)."  `★★☆` `scenario`
**Why it's asked:** Applied AI roles (especially GenAI and startups) are mostly ambiguity.
**Strong answer:**
- Show how you **reduced the ambiguity** quickly: stakeholder interviews → a written problem statement plus a definition of success; labelling 100–200 examples yourself to learn the task; a heuristic or prompted-LLM baseline in days, not weeks.
- Time-box exploration with explicit decision points ("by week 2 we either hit 70% precision on the golden set or we change approach").
- Ship an MVP behind a flag, then instrument and iterate.
**Follow-ups:**
- "How did you decide when it was good enough?" → An agreed threshold on the golden set plus a cost-of-error analysis with the stakeholders.
**Trap:** waiting for perfect requirements, or building the elaborate model before agreeing on what "good" means.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-36. "Tell me about a trade-off between accuracy and latency (or cost) that you made."  `★★☆` `scenario`
**Why it's asked:** It tests engineering judgement and the ability to quantify both sides.
**Strong answer:**
- Put both sides in the same currency: "the large model gave +1.1 mAP but 38 ms vs a 25 ms budget on the ECU" or "+0.4% CTR but 3× GPU cost ≈ $1.2M/yr vs an estimated $0.5M/yr revenue gain".
- Describe the options you explored: distillation, INT8 quantisation (measured accuracy drop), cascades, caching, and which one won.
- Close with the decision rule, and whether you revisited it later (e.g. new hardware changed the answer).
**Follow-ups:**
- "How did you measure latency?" → p50/p99 on target hardware under realistic batch sizes and concurrency, not a notebook timing.
**Trap:** "we chose accuracy because it matters most", with no numbers on cost or latency.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-37. "Tell me about a time you mentored someone or raised the bar of your team."  `★★☆` `scenario`
**Why it's asked:** Senior and staff signal; multiplier effect.
**Strong answer:**
- A concrete person or situation (a new grad's first model launch), what you did (pairing on the evaluation design, code-review standards, a small scoped project), and the measurable outcome (they shipped X independently within N months; the onboarding time for the team dropped).
- **Team-level:** templates or tooling you created (an evaluation harness, a launch checklist, a reading group) and their adoption (used by N teams, prevented a known class of bugs).
**Follow-ups:**
- "How do you mentor someone more senior in another area?" → Mutual exchange; you bring ML evaluation rigour, they bring systems knowledge.
**Trap:** "I answered their questions on Slack". It is passive, with no outcome.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-38. "Tell me about a project you stopped, or where you argued against using ML."  `★★★` `scenario`
**Why it's asked:** Judgement: knowing when *not* to build is rare and valued.
**Strong answer:**
- Example: a requested deep model where a 20-line rule reached 95% of the value; or an LLM feature whose evaluation showed a 12% hallucination rate on critical fields with no feasible mitigation within the deadline.
- Show the evidence you gathered (a quick baseline, cost estimate, error analysis), how you communicated it (options with numbers), and what happened next (the resources moved to a higher-ROI project; the rule shipped and is still in production).
**Follow-ups:**
- "How did you handle the sponsor's disappointment?" → Offered an alternative path and criteria for revisiting (e.g. once labels exist).
**Trap:** a story where you stopped because the work was hard, without a cost/benefit argument.
**Source:** https://developers.google.com/machine-learning/guides/rules-of-ml, https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md

### K-39. "What was the hardest bug you found in an ML pipeline?"  `★★☆` `scenario`
**Why it's asked:** It distinguishes hands-on practitioners from people who have only managed ML work.
**Strong answer:**
- Choose a bug that is **silent** (no crash): label leakage via a feature, a shuffled-labels bug from misaligned joins, augmentation applied to the validation set, wrong image channel order (RGB vs BGR), normalisation stats from a different dataset, a timezone shift in features.
- Tell the investigation as hypotheses → tests: "overfit a single batch", "check the label distribution per split", "compare the served features with the training features for 100 request IDs".
- End with the guardrail you added (a unit test, data validation rule, or parity check).
**Follow-ups:**
- "How long did it take, and how would you find it faster now?" → An honest number, plus the tool or check you would now run first.
**Trap:** a bug that was a simple exception with a stack trace; it gives no signal of ML debugging skill.
**Source:** https://huyenchip.com/ml-interviews-book/

### K-40. "How did you measure the impact of your work?" (attribution drill-down)  `★★★` `why`
**Why it's asked:** Impact numbers are often borrowed or confounded; senior interviewers probe how the number was produced.
**Strong answer:**
- **Best:** a randomised A/B with a pre-registered primary metric, the duration and the CI; plus a long-term holdback if possible.
- **When an A/B wasn't possible** (safety-critical automotive, B2B): offline replay on held-out drives or periods, pre/post with a control group (difference-in-differences), or expert evaluation with inter-rater agreement — and say the limitations.
- Translate into business units only with your stated assumptions ("+0.5% conversion × traffic × AOV ≈ $X/yr; finance validated").
**Follow-ups:**
- "Could anything else explain the lift?" → Seasonality, a concurrent launch, novelty → how you ruled each one out.
**Trap:** quoting a dollar number you can't derive, or the whole team's impact as yours.
**Source:** https://www.exp-platform.com/Documents/2017-08%20KDDMetricInterpretationPitfalls.pdf

### K-41. "Why this role (applied AI) and this company? Where do you see AI engineering going?"  `★☆☆` `scenario`
**Why it's asked:** Motivation and fit; at AI labs and startups, also whether you follow the field critically.
**Strong answer:**
- Connect your past (shipped ML in automotive or perception, MLOps) to their product problem specifically ("your fleet data engine / your RAG product has problem X; I solved a similar Y").
- Give one informed opinion about the field (e.g. "evaluation is the bottleneck for LLM apps, more than modelling"; "small distilled models on edge hardware"), with a concrete example of how you keep current (papers you reproduced, side projects).
**Follow-ups:**
- "What would you work on in your first 90 days?" → Learn the evaluation and data pipeline, ship one small improvement end to end, then propose a roadmap.
**Trap:** generic praise ("great culture, cutting-edge AI") that could apply to any company.
**Source:** https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md, https://huyenchip.com/ml-interviews-book/contents/2.3.1-behavioral-questions.html

---

## Rapid-fire (one-liners)
- Stable softmax trick? → Subtract the row max; the result is identical.
- BCE from logits stably? → `logaddexp(0, z) − y·z`.
- CE gradient w.r.t. logits (mean over N)? → (softmax − onehot)/N.
- `logp[:, y]` bug? → It gives N×N; use `logp[np.arange(N), y]`.
- AUC in O(n log n)? → Rank-sum (Mann–Whitney) with average ranks for ties.
- Vectorised squared distances? → ‖a‖² + ‖b‖² − 2abᵀ, clamped at 0.
- k-means++ sampling probability? → ∝ D(x)², the squared distance to the nearest chosen centre.
- Class-aware NMS in one call? → Offset boxes by class_id × (max_coord + 1).
- MHA head split? → reshape (B,T,h,dk) then transpose (0,2,1,3).
- BN backward one-liner? → dx = (dx̂ − mean(dx̂) − x̂·mean(dx̂·x̂))/σ.
- im2col memory blow-up? → kh·kw× the input (9× for 3×3).
- Autograd accumulation? → `+=` grads; topological order; that is why `zero_grad` exists.
- Top-p off-by-one? → Keep the token that crosses p; always keep ≥ 1.
- Beam search length bias fix? → Divide by ((5+L)/6)^α.
- Reservoir replace rule? → j = randint(0, i); replace if j < k.
- Weighted sampling O(1) per draw? → Alias method.
- Welford update? → d = x − mean; mean += d/n; M2 += d·(x − mean).
- `eval()` vs `no_grad()`? → Layer behaviour vs graph recording; use both for validation.
- OOM from a growing loss sum? → `loss.item()`.
- After `permute`, `.view` fails? → `.contiguous()` or `.reshape`.
- Gradient accumulation scaling? → loss / accum; unscale before clipping.
- ROWS vs RANGE? → Row count vs value (time) interval.
- Point-in-time join in pandas? → `merge_asof(direction="backward", allow_exact_matches=False)`.
- Behavioral result line? → Offline → online (A/B) → business numbers, plus your role.

## Best sources for this topic
- https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/MLC/ml-coding.md — A 132-question ML coding bank with tested answers and company tags (attention, sampling, BPE, KV cache, classic ML).
- https://raw.githubusercontent.com/alirezadir/AIMLInterviews/main/src/behavioral/behavior.md — Behavioral themes for AI roles, including AI-specific judgment questions.
- https://huyenchip.com/ml-interviews-book/ — Chip Huyen's interview book: process, behavioral, and graded classic-ML questions.
- https://cs231n.github.io/convolutional-networks/ — im2col, conv shapes and FLOPs; the canonical source for vectorised conv and kNN tasks.
- https://cs231n.github.io/neural-networks-2/ — Batch norm and preprocessing details behind the BN backward derivation.
- https://github.com/karpathy/micrograd — The ~100-line autograd that interviewers expect you to be able to reproduce.
- https://pytorch.org/docs/stable/notes/autograd.html — Official notes on no_grad, inference_mode, in-place correctness and version counters.
- https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance — Welford and Chan's parallel merge, with the cancellation examples.
- https://en.wikipedia.org/wiki/Reservoir_sampling — Algorithm R/L and weighted A-Res (Efraimidis–Spirakis) with proofs.
- https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html — The as-of join API (direction, tolerance, exact matches) for leakage-free training sets.
- https://docs.feast.dev/getting-started/concepts/point-in-time-joins — A clear illustration of point-in-time feature joins.
- https://www.mit.edu/~amidi/teaching/data-science-tools/study-guide/data-retrieval-with-sql/ — MIT 15.003 SQL study guide: joins, grouping sets and window functions (ROW_NUMBER/RANK/LAG) on one page; refresh it before K-26–29.
- https://developers.google.com/machine-learning/guides/rules-of-ml — Google's Rules of ML; great ammunition for "baseline" and "don't use ML" stories.
