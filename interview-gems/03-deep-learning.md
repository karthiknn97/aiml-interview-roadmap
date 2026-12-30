# Interview Gems — Deep Learning
> How interviewers probe this topic:
> - **Mechanics under the hood:** they skip "what is BatchNorm" and ask what breaks when it meets small batches, `eval()`, gradient accumulation or weight decay. They test for causal understanding, not definitions.
> - **Debugging scenarios dominate onsite rounds** ("loss is NaN at step 2k", "val loss below train loss", "can't overfit one batch"). They want a *triage order* and hypotheses you can test, not a list of buzzwords.
> - **Back-of-envelope numbers:** bytes per parameter, activation memory, fp16 range, all-reduce volume. Staff-level loops expect you to size a training job on the whiteboard.
> - **Derivations:** He init, ELBO, the Adam vs AdamW update, loss scaling, the InfoNCE bound. Being able to derive these in 2–3 lines separates the people who have used a technique from the people who understand it.
> - **Red flags:** "just lower the LR", "bf16 is strictly better", "gradient accumulation is identical to a big batch", "dropout is off at inference so it doesn't matter", confusing L2 with weight decay in Adam.

## Initialization & signal propagation

### D-01. You initialize every weight of an MLP to the same constant (say 0 or 0.01). What happens? Is zero-init ever correct?  `★☆☆` `trap`
**Why it's asked:** It tests whether you understand symmetry breaking versus "small weights are safe".
**Strong answer:**
- Every hidden unit in a layer computes the same function and receives the same gradient, so the units stay identical forever. The layer effectively has width 1, and SGD cannot break the symmetry (dropout breaks it only weakly).
- With all zeros and ReLU, the hidden gradients are exactly 0 and only the output bias learns.
- Zero-init is correct and even helpful for **biases**, the **last layer of a residual branch** (the block starts as identity), the **last BN γ in each ResNet block** (Goyal et al.), and the output projection in some transformer recipes, or in LoRA's B matrix.
**Follow-ups:**
- Why does zero-init of LoRA's B matrix not cause a symmetry problem? → A is random. Since ΔW = BA, B's gradient = (upstream grad)·(A x)ᵀ, which is nonzero and differs across rows, so symmetry is broken through A.
- Why zero-init the last BN γ in each ResNet block? → Each block then starts as identity, so the effective depth is shallow at init and large-batch training is more stable.
**Trap:** Saying "small constant is fine because it's small". Small is irrelevant; *identical* is the problem.
**Source:** https://arxiv.org/abs/1706.02677, https://cs231n.github.io/neural-networks-3/

### D-02. Derive He initialization. Why the factor 2, and when do you use fan_in vs fan_out?  `★★☆` `derive`
**Why it's asked:** It is the canonical signal-propagation derivation; it shows you can reason about variance through layers.
**Strong answer:**
- For y = Σᵢ wᵢxᵢ with n inputs, independent zero-mean w: Var(y) = n·Var(w)·E[x²].
- If x = ReLU(z) with z symmetric, then E[x²] = Var(z)/2 (half the mass is zeroed).
- So Var(z_{l+1}) = n·Var(w)·Var(z_l)/2. Holding the variance constant needs **Var(w) = 2/n_in**.
- Using fan_in preserves forward activation variance; using fan_out preserves backward gradient variance. For ReLU either works in practice, because the product over depth only differs by a constant ratio.
- Other activations change the gain: tanh ≈ 5/3, SELU 3/4 (PyTorch `calculate_gain`). For GELU/SiLU people usually just use the ReLU gain.
**Follow-ups:**
- Uniform version? → U(−b, b) has variance b²/3, so b = √(6/n_in).
- What does Xavier's 2/(fan_in + fan_out) compromise on? → It averages the forward and backward conditions for linear/tanh units and ignores ReLU's halving.
**Trap:** Quoting "Var = 2/n" without being able to say where the 2 comes from (the ReLU halving of the second moment).
**Source:** https://arxiv.org/abs/1502.01852

### D-03. At init, the per-layer activation std of your 20-layer ReLU MLP (no normalization, default PyTorch `nn.Linear`) goes 1.0 → 0.4 → 0.16 → … What's going on?  `★★☆` `debug`
**Why it's asked:** It checks whether you know framework defaults and can compute variance decay.
**Strong answer:**
- PyTorch's default `nn.Linear` init is `kaiming_uniform_(a=√5)`, i.e. U(−1/√fan_in, 1/√fan_in), so **Var(w) = 1/(3·fan_in)**, not 2/fan_in.
- Per layer, the pre-activation variance is multiplied by fan_in·(1/(3 fan_in))·(1/2) = **1/6**. The std therefore shrinks by about √6 ≈ 2.45× per layer and vanishes after a handful of layers.
- Fix: `nn.init.kaiming_normal_(w, nonlinearity='relu')`, or add normalization or residual connections (which is why most real nets don't notice).
- Diagnose by logging the per-layer activation mean/std and the gradient norm at step 0 (Karpathy's "init well" step).
**Follow-ups:**
- Same experiment with a transformer? → Pre-LN plus residuals keep it trainable, but the residual stream variance grows about linearly with depth. That is why GPT-2 scales residual-output init by 1/√(2L).
- Why did nobody notice in CNNs? → BN after each conv re-standardizes activations.
**Trap:** Assuming framework defaults implement He init. They don't, for historical reasons.
**Source:** http://karpathy.github.io/2019/04/25/recipe/, https://arxiv.org/abs/1502.01852

### D-04. Post-LN vs Pre-LN transformers: which one needs warmup and why?  `★★★` `why`
**Why it's asked:** It connects normalization placement, gradient scale and optimizer schedule. It comes up often in LLM-team interviews.
**Strong answer:**
- **Post-LN** (original Transformer: x ← LN(x + F(x))) has large expected gradients for parameters near the output at init. Without warmup, Adam's first big steps blow it up, so it *needs* a careful warmup and a smaller LR.
- **Pre-LN** (x ← x + F(LN(x))) keeps an un-normalized residual path, so gradients are well-scaled at init. It can train without warmup and with a larger LR (Xiong et al. 2020).
- Cost of Pre-LN: the residual-stream norm grows with depth, deep layers contribute relatively less, and a final LN is required. Remedies include DeepNorm and residual init scaling.
- Modern LLMs use Pre-RMSNorm, often with QK-norm to stop attention-logit growth.
**Follow-ups:**
- So does Pre-LN make warmup useless? → No. Adam's second-moment estimate is still noisy early, and most recipes keep a short warmup.
- What is QK-norm? → Normalizing q and k before the dot product, which bounds the attention logits and prevents softmax collapse and loss spikes.
**Trap:** Saying "warmup is needed because the LR is large", without connecting it to the gradient scale of the Post-LN architecture.
**Source:** https://arxiv.org/abs/2002.04745, https://arxiv.org/abs/2309.14322

### D-05. You tuned the LR on a 100M-param model; the same LR diverges at 1B (same depth, 4× width). Why, and how do teams transfer hyperparameters?  `★★★` `why`
**Why it's asked:** Scaling-aware tuning is a 2023–2025 expectation at labs.
**Strong answer:**
- Under standard parameterization, as width grows, the update to each hidden weight matrix changes its output by an amount that grows with fan_in. The optimal LR therefore *shrinks* with width, and the "same LR" overshoots.
- **μP (maximal update parameterization)** rescales init and per-layer LR (e.g. Adam LR for hidden matrices ∝ 1/width, output logits multiplied by 1/width) so that the optimal hyperparameters stay roughly constant across width. You tune on a small proxy and transfer ("μTransfer").
- Alternatives: fit LR-vs-size scaling laws from a sweep of small runs; or, in practice, lower the LR, lengthen the warmup, add QK-norm and z-loss.
**Follow-ups:**
- Does μP transfer across depth? → Not by itself. Depth transfer needs extra residual scaling (later "depth-μP" work).
- What are the small-scale symptoms of a too-high LR? → Attention-logit growth and output-logit divergence (Wortsman et al.). Both are reproducible at small scale by raising the LR.
**Trap:** Saying "LR should scale with model size linearly". The direction is the opposite, and the dependence is per layer.
**Source:** https://arxiv.org/abs/2203.03466, https://arxiv.org/abs/2309.14322

## Normalization

### D-06. Model hits 95% train accuracy but 40% at eval, and validation on the *training* images is also bad. List BN-related causes in order of likelihood.  `★★☆` `debug`
**Why it's asked:** It is the single most common real-world BN bug family.
**Strong answer:**
1. **Train/eval statistics mismatch:** in training BN uses batch statistics; in eval it uses running EMA statistics. If those EMAs are stale or wrong, eval differs even on train data. Causes:
   - Small or non-i.i.d. batches (e.g. sorted by class or sequence) make batch statistics unrepresentative.
   - Too few steps for the EMA to converge (momentum 0.1 ≈ a 10-step memory, but early weights are still moving).
   - The running statistics were computed under a different preprocessing or augmentation than eval.
2. **Forgot `model.train()`** after an eval loop, or called `eval()` during fine-tuning, so running statistics froze at ImageNet values.
3. **Running statistics computed on padded or zero frames,** or on a distribution shifted by mixup or mosaic.
- Fix: recompute "precise BN" statistics over many batches with the frozen model, use SyncBN, or switch to GN/LN. Verify by evaluating the train set in train mode versus eval mode.
**Follow-ups:**
- Why does BN at batch size 1 in train mode output ~0? → With a single sample and 1×1 spatial size, (x − μ) = 0. More generally the statistics are pure noise.
- Is BN's train/eval discrepancy a bug or a feature? → A feature: batch noise regularizes. Wu & Johnson analyse when population statistics mismatch the batch statistics.
**Trap:** Only checking `model.eval()`. The harder bugs are *correct* mode switches with bad running statistics.
**Source:** https://arxiv.org/abs/2105.07576

### D-07. Detection/segmentation training fits only 2 images per GPU. What do you do about BatchNorm, and what are the trade-offs?  `★★☆` `design`
**Why it's asked:** It is everyday reality in high-res perception, and it tests your knowledge of the options.
**Strong answer:**
- **FrozenBN:** use the pretrained backbone's statistics and affine parameters as a fixed affine transform (Detectron default). It is stable and cheap but can't adapt to a new domain (night, fisheye).
- **SyncBN:** compute statistics across all GPUs (e.g. 2 × 16 = 32 samples). It is accurate but adds an all-reduce per BN layer (latency), and its behaviour changes with world size.
- **GroupNorm** (32 groups): batch-independent. In Wu & He's ResNet-50 results it is roughly flat in accuracy across batch sizes, whereas BN error rises sharply below about 8 images per GPU. There are no running statistics, so train equals eval.
- **LayerNorm/RMSNorm** for transformer backbones.
- For deployment, BN folds into the conv (zero cost), while GN/LN don't fold. That matters on edge accelerators.
**Follow-ups:**
- What about gradient accumulation with BN? → It doesn't help BN: statistics are still per micro-batch (see D-26).
- Can you fold BN for INT8? → Yes; fold *before* quantization or use QAT with folding simulated.
**Trap:** "Use gradient accumulation to get a bigger batch for BN." The statistics don't accumulate.
**Source:** https://arxiv.org/abs/1803.08494, https://arxiv.org/abs/2105.07576

### D-08. BN makes a layer's output invariant to the scale of the preceding weights. What does weight decay then actually do to those weights?  `★★★` `why`
**Why it's asked:** It is the subtle interplay that explains why "WD on conv weights" helps even though it can't reduce capacity.
**Strong answer:**
- If BN(Wx) = BN(αWx), the loss is scale-invariant in W, so ∇_W L ⟂ W and ‖∇L‖ ∝ 1/‖W‖.
- Without WD, ‖W‖ grows monotonically (orthogonal updates increase the norm), so the **effective LR ∝ η/‖W‖²** keeps shrinking and training freezes early.
- WD shrinks ‖W‖, keeping the effective LR high. It acts as an implicit LR schedule rather than a capacity regularizer, and an equilibrium norm is reached.
- Practical rule: **don't decay BN/LN γ, β or biases** (they aren't scale-invariant, and decaying γ just fights the normalization). Decaying normalized conv/linear weights is fine.
**Follow-ups:**
- Same logic in transformers? → Weights feeding into LN are partly scale-invariant, and similar "effective LR" arguments appear for AdamW in LLMs.
- How do you exclude parameters in PyTorch? → Build two param groups: one where `ndim < 2` or the name contains norm/bias (weight_decay=0), and one for the rest.
**Trap:** Saying "weight decay reduces overfitting by keeping weights small", which is meaningless for scale-invariant weights.
**Source:** https://arxiv.org/abs/1711.05101, https://arxiv.org/abs/2105.07576

### D-09. LayerNorm vs RMSNorm: what exactly does RMSNorm remove, why doesn't it hurt, and why do LLMs prefer it?  `★★☆` `why`
**Why it's asked:** Llama-style architecture literacy, and whether you can reason about invariances.
**Strong answer:**
- LN: y = γ·(x − μ)/√(σ² + ε) + β. It gives re-centering and re-scaling invariance.
- RMSNorm: y = γ·x/√(mean(x²) + ε). There is no mean subtraction and usually no β.
- Zhang & Sennrich hypothesise that re-scaling invariance does most of the work. RMSNorm matches LN quality with one fewer reduction and reports **7–64% speed-ups** on their benchmarks. On GPUs the win comes from being memory-bound (fewer passes over the tensor), not from FLOPs.
- It is used pre-norm in Llama/Mistral/Qwen, plus a final norm before the LM head.
**Follow-ups:**
- Where else does norm placement matter? → QK-norm; also the norm after the embeddings in some models.
- Why is ε important in RMSNorm with bf16? → For near-zero vectors (padding) the denominator is about √ε. Too small an ε means huge outputs or inf, so compute the reduction in fp32.
**Trap:** "RMSNorm is LayerNorm without γ." It keeps γ and drops the *mean* (and β).
**Source:** https://arxiv.org/abs/1910.07467

## Optimization

### D-10. Why is "Adam + L2 regularization" not the same as weight decay? Write both updates.  `★★☆` `derive` `trap`
**Why it's asked:** It is the AdamW paper's core point; many candidates think they're identical.
**Strong answer:**
- L2 in Adam: g ← ∇L + λθ, then θ ← θ − η·m̂/(√v̂ + ε). The decay term λθ is also divided by √v̂, so **parameters with large historical gradients get less regularization**, and the decay strength becomes coupled to the gradient scale.
- AdamW (decoupled): θ ← θ − η·(m̂/(√v̂ + ε) + λθ). Every weight shrinks at the same relative rate η·λ.
- For SGD the two are equivalent (after rescaling λ by the LR); for adaptive methods they are not.
- Defaults: PyTorch AdamW `weight_decay=0.01`; LLMs typically use 0.1 with β₂ = 0.95. The decay is multiplied by the *current* LR, so it follows the schedule.
**Follow-ups:**
- What does the AdamW paper claim besides generalization? → That LR and WD become more separable (decoupled), which simplifies tuning.
- Does `torch.optim.Adam(weight_decay=…)` do L2 or decoupled decay? → L2 (coupled). Use `AdamW` for decoupled decay.
**Trap:** "AdamW is Adam with weight decay turned on", missing *where* the decay enters.
**Source:** https://arxiv.org/abs/1711.05101

### D-11. Why does LR warmup help? Give at least two mechanisms, not just "stability".  `★★☆` `why`
**Why it's asked:** It separates people who copy recipes from those who know the failure mode.
**Strong answer:**
- **Adam's adaptive denominator is unreliable early:** v̂ is estimated from very few samples, so its variance is high and some coordinates get huge steps. RAdam formalizes this and rectifies the variance analytically, behaving like automatic warmup.
- **Architecture gradient scale:** Post-LN transformers have large output-layer gradients at init (D-04).
- **Large-batch linear scaling:** with LR = k × base, the early landscape is too sharp for the scaled LR. Goyal et al. ramp it up over 5 epochs for an 8k batch.
- **Sharpness reduction:** early training at a lower LR moves to flatter regions that can tolerate the peak LR.
- Typical length is 1–5% of steps, or a few thousand steps for LLMs.
**Follow-ups:**
- Your loss explodes *exactly* when warmup ends — what does that mean? → The peak LR is too high; warmup was just postponing the divergence. Lower the peak LR or lengthen the warmup.
- Is warmup needed for SGD on ResNet at a small batch? → Usually not.
**Trap:** "Warmup avoids overshooting because the weights are random", which can't explain why it's needed *more* for Adam and Post-LN.
**Source:** https://arxiv.org/abs/1908.03265, https://arxiv.org/abs/1706.02677

### D-12. You go from batch 256 to 8192. What happens to LR, steps and generalization, and where does the linear scaling rule break?  `★★★` `design`
**Why it's asked:** It is a distributed-training planning question.
**Strong answer:**
- **Linear scaling rule** (SGD): k× batch → k× LR, plus warmup. It works up to about 8k for ResNet-50 (1-hour ImageNet). The reasoning: k small steps ≈ one big step when gradients change slowly.
- It breaks beyond the **critical batch size**: extra batch stops reducing the number of steps needed. For Adam, √k scaling is often closer.
- **LARS/LAMB** add layer-wise trust ratios (‖w‖/‖update‖) so that no layer's update is too large relative to its weights. LAMB trained BERT in 76 minutes at batch 32k–64k.
- The generalization gap at large batch (Keskar "sharp minima") largely disappears with proper LR, warmup and step budget retuning. Much of it was under-training.
- Also fix the total *samples* (epochs), not steps; recompute the schedule length.
**Follow-ups:**
- What else changes with batch? → BN statistics, number of optimizer steps (the schedule must be in samples), weight-decay strength per epoch, and data-loader throughput.
- How do you find the critical batch? → Gradient noise scale B_noise ≈ tr(Σ)/‖G‖² (McCandlish et al.); measure it on a small run.
**Trap:** Claiming large batches *inherently* generalize worse, or scaling the LR linearly without warmup.
**Source:** https://arxiv.org/abs/1706.02677, https://arxiv.org/abs/1904.00962, https://arxiv.org/abs/1609.04836

### D-13. Cosine vs step vs warmup-stable-decay (WSD) schedules. Why did WSD become popular in 2024 LLM training?  `★★☆` `design`
**Why it's asked:** It tests recent-practice awareness and an understanding of why loss drops at LR decay.
**Strong answer:**
- **Step:** piecewise constant, with sharp loss drops at each decay (the noise floor falls).
- **Cosine:** smooth decay to about 0 (or 10% of peak). It needs the *total step count fixed in advance*, and stopping early leaves you at a high LR, so intermediate checkpoints are sub-optimal.
- **WSD:** warmup, then a long constant phase, then a short decay (about 10–20% of steps). Benefits:
  - You can branch a decayed checkpoint off the stable phase at any time.
  - You can keep training (continual pretraining) from a stable-phase checkpoint.
  - It allows cheaper scaling-law sweeps.
  - MiniCPM showed it matches cosine.
- Why the loss drops at decay: at a constant LR, SGD bounces in a noise ball of size ∝ η·(gradient noise). Decaying η shrinks the ball.
**Follow-ups:**
- One-cycle? → Warmup to a high LR then anneal; good for fast CNN training.
- What do you decay to? → About 0–10% of peak. Decaying too fast loses the benefit.
**Trap:** Treating the schedule as cosmetic, or assuming cosine is "always best". It's best only for a known horizon.
**Source:** https://arxiv.org/abs/2404.06395

### D-14. Gradient clipping: by norm vs by value, what threshold, and what's the gotcha with AMP and gradient accumulation?  `★★☆` `trap`
**Why it's asked:** It is a common practical bug source.
**Strong answer:**
- **Clip by global norm:** if ‖g‖ > c, g ← g·c/‖g‖. This preserves direction. LLMs typically use c = 1.0.
- **Clip by value:** clamps each coordinate, which changes direction. It is rarely preferred.
- Gotchas:
  - With fp16 GradScaler, **call `scaler.unscale_(opt)` before clipping**; otherwise you clip scaled gradients (65536× too large), so effectively always clip.
  - With gradient accumulation, clip **once after the last micro-batch**, not per micro-batch.
  - Under FSDP, use `model.clip_grad_norm_` (it computes the global norm across shards).
- Monitor the fraction of steps clipped. If most steps clip, the LR is effectively being rescaled and you have a deeper issue.
**Follow-ups:**
- Does clipping fix loss spikes? → It bounds the step but not Adam's state. The m and v estimates can still be poisoned, so spikes often need a rewind and data skip.
- Clipping and Adam? → Adam is already scale-normalized per coordinate. Clipping helps mostly when a few huge gradients corrupt m and v.
**Trap:** Clipping before unscaling under AMP. It is silent and common.
**Source:** https://docs.pytorch.org/docs/stable/amp.html, http://karpathy.github.io/2019/04/25/recipe/

### D-15. Your optimizer states are kept in fp16 to save memory and training produces huge updates/inf after a while. What tiny constant betrayed you?  `★★★` `trap`
**Why it's asked:** It is a numerics-awareness gem; fp16 range facts matter.
**Strong answer:**
- Adam's **ε = 1e-8 is not representable in fp16**: the smallest subnormal is about 6e-8, so ε rounds to 0. v itself also underflows for small gradients (g² < 6e-8 when |g| < ~2.4e-4).
- Then m/(√v + ε) = m/0 gives inf or NaN, or enormous steps for rarely-updated parameters (embeddings).
- Fixes: keep optimizer states in fp32 (the standard), or use 8-bit block-wise quantized optimizers (bitsandbytes) that handle ranges explicitly. Use ε ≥ 1e-6 or 1e-5 if anything is low-precision. bf16 states avoid the range issue but lose precision.
**Follow-ups:**
- What does ε do when v is tiny anyway? → It caps the per-coordinate step at about η·m/ε and makes Adam more SGD-like for low-gradient coordinates.
- Why is β₂ = 0.95 used for LLMs instead of 0.999? → v adapts faster to gradient-scale changes, so there are fewer spikes after rare-token bursts.
**Trap:** Blaming only the LR. The constant underflowed.
**Source:** https://arxiv.org/abs/1710.03740, https://huggingface.co/docs/transformers/model_memory_anatomy

## Training debugging scenarios

### D-16. "Loss becomes NaN at ~step 2,000 with fp16 AMP." Walk through your triage.  `★★☆` `debug`
**Why it's asked:** It is the classic onsite debugging question; they grade the *order* of checks.
**Strong answer:**
1. **Correlate with the schedule:** is 2k the end of warmup? If so, the peak LR is too high.
2. **Plot the gradient norm and loss-scale history:** a grad-norm spike before the NaN means instability; a loss scale collapsing toward 1 means persistent fp16 overflow.
3. **Find the first non-finite tensor:** `torch.autograd.set_detect_anomaly(True)` on a replay, or forward hooks checking `isfinite`.
4. **Usual culprits:**
   - Attention logits or softmax in fp16 (> 65504); run softmax in fp32.
   - log(0) or log of a negative value in a custom loss.
   - Division by std ≈ 0 in a norm with a too-small ε.
   - sqrt of 0 (its gradient is inf).
5. **Data:** save the batch indices. Replay the offending batch on the last good checkpoint and look for corrupt labels or empty boxes.
6. **Mitigate:** lower the LR or lengthen warmup, use bf16, clip gradients, add QK-norm or z-loss, use fp32 for the loss.
**Follow-ups:**
- NaN only on one rank in DDP? → A data shard issue or a bad GPU. The all-reduce then poisons all ranks at the next step.
- Why is `sqrt` dangerous at 0? → d/dx √x = 1/(2√x) = inf; add ε inside the sqrt.
**Trap:** Jumping to "lower the LR" without isolating whether the cause is numerics, data or optimization.
**Source:** http://karpathy.github.io/2019/04/25/recipe/, https://arxiv.org/abs/1710.03740

### D-17. You can't overfit a single batch of 8 examples. Name concrete bugs, not generic advice.  `★★☆` `debug`
**Why it's asked:** It tests real debugging experience; the flashcard says to do this, the gem asks what you find.
**Strong answer:**
- **Loss/output mismatch:** applying softmax and then `CrossEntropyLoss` (which already applies log-softmax), which compresses the gradients; or sigmoid + `BCEWithLogits`.
- **Optimizer not seeing the parameters:** the optimizer was created *before* replacing the head or wrapping the model; or `requires_grad=False` was left from freezing.
- **LR is effectively 0:** the scheduler is stepped per batch with an epoch-sized config, or a warmup of 10k steps.
- **Shape bugs:** `view` instead of `permute` scrambling the batch and channel dimensions; broadcasting (N,1) against (N,) into (N,N) in the loss.
- **Labels misaligned:** inputs and labels shuffled independently; off-by-one in the class index; ignore_index masking everything.
- **Augmentation randomness** (with heavy aug, "same batch" isn't the same); turn it off for this test.
- **Missing `zero_grad`** gives accumulated gradients and erratic steps; detaching the graph (`.data`, `.numpy()`) mid-forward gives no gradient.
**Follow-ups:**
- Loss decreases but accuracy stays at chance on that batch? → An argmax-over-the-wrong-dimension bug in the metric, or labels compared against logits indices from a different class mapping.
- How would you check the gradient flows to every parameter? → Check after one backward that every `p.grad` is not None and has a nonzero norm.
**Trap:** Answering with "tune hyperparameters". A model that can't memorize 8 samples has a bug, not a tuning issue.
**Source:** http://karpathy.github.io/2019/04/25/recipe/, https://cs231n.github.io/neural-networks-3/

### D-18. Training loss sits at exactly 2.30 for thousands of steps on a 10-class problem. What does that number tell you?  `★☆☆` `debug`
**Why it's asked:** It tests whether you can read meaning into loss values.
**Strong answer:**
- ln(10) = 2.303 is the cross-entropy of a **uniform prediction**, so the network outputs are independent of the input. (For a K-class problem, the initial loss should also be about ln K. That makes a good init sanity check.)
- Causes:
  - Dead ReLUs or collapsed activations (e.g. huge LR → negative bias → all zeros).
  - Inputs not reaching the model (all zeros or constant from a broken normalization, or uint8 overflow).
  - Labels shuffled relative to inputs, so the best you can do is uniform (or the class prior).
  - LR far too low with heavy regularization.
- If the loss sits at the entropy of the *class prior* instead, the model learned only the marginal: same diagnosis.
**Follow-ups:**
- Initial loss much greater than ln K? → Overconfident init. Zero-init or scale down the last layer, and set the output bias to the log class priors (as RetinaNet does).
- How do you find dead ReLUs? → Measure the fraction of units with zero activation across a batch per layer; above about 50% is suspicious.
**Trap:** Treating it as a "plateau that will pass"; it signals no input dependence.
**Source:** http://karpathy.github.io/2019/04/25/recipe/, https://arxiv.org/abs/1708.02002

### D-19. Validation loss is consistently *lower* than training loss. Is something wrong?  `★☆☆` `scenario`
**Why it's asked:** It is a common trap question about how metrics are computed.
**Strong answer:** It is usually benign. Reasons:
- **Regularization is active only in train:** dropout, augmentation, stochastic depth, mixup and label smoothing make the train loss harder.
- **Averaging lag:** the train loss is averaged over the epoch while weights improve, whereas the val loss is computed at the end of the epoch (about a half-epoch shift).
- **Extra loss terms** (weight decay, auxiliary losses) are included in the logged train loss.
- **The val set is easier,** or **leaked** (near-duplicates, same scene or video clip split across sets). That is the dangerous one, and common in driving data, where frames from one drive land in both splits.
- Check: evaluate the train set in eval mode with no augmentation and compare like with like.
**Follow-ups:**
- How do you prevent leakage in video data? → Split by drive, session, geography or time, never by frame.
- Val loss lower but val accuracy also lower than train? → Probably a calibration difference; examine the per-sample losses.
**Trap:** Declaring "underfitting" or "bug" without checking the measurement protocol.
**Source:** https://cs231n.github.io/neural-networks-3/

### D-20. Validation accuracy keeps improving while validation loss increases. Which do you early-stop on?  `★★☆` `trap`
**Why it's asked:** It tests calibration awareness.
**Strong answer:**
- Cross-entropy punishes confident mistakes heavily. As training continues, the network becomes **over-confident**: a few wrong examples get very high loss (pushing the mean up), while the argmax on more examples becomes correct (pushing accuracy up).
- It is a sign of **miscalibration**, not necessarily of worse ranking. Guo et al. show modern deep nets are poorly calibrated, and a single temperature on the logits fixes much of it.
- Early stopping: stop on the **metric you ship** (accuracy, mAP), then fix calibration post-hoc with temperature scaling on a held-out set. If downstream consumers need probabilities (fusion, planning), track ECE or NLL too.
**Follow-ups:**
- How does temperature scaling work? → logits/T with T fit by minimizing NLL on validation; argmax is unchanged.
- Why does calibration matter in AV? → Sensor fusion and tracking treat scores as likelihoods; over-confident detections break Bayesian fusion.
**Trap:** "Val loss is going up, so it's overfitting; stop now", which ignores that the target metric is still improving.
**Source:** https://arxiv.org/abs/1706.04599

### D-21. A long training run has periodic loss spikes; some recover, one doesn't. What are the causes and what do large-scale teams do?  `★★★` `debug`
**Why it's asked:** It reflects real LLM/foundation-model training experience.
**Strong answer:**
- Causes:
  - Bad or degenerate data batches (repeated tokens, corrupted images).
  - **Attention-logit growth** leading to softmax saturation.
  - **Output-logit divergence** (log Z drifting).
  - Adam's v underestimating the variance after quiet periods (β₂ too high), so a sudden gradient gives a huge step.
  - An LR too high for the current sharpness.
- Mitigations (Wortsman et al., and PaLM / OLMo-style recipes):
  - QK-layernorm.
  - z-loss (1e-4·log²Z) to keep the softmax normalizer near 1.
  - Lower β₂ (0.95), lower the LR or lengthen warmup.
  - Weight decay so weights don't grow unboundedly.
  - Gradient clipping.
- Operationally: **rewind to a checkpoint before the spike and skip the offending data window,** keep frequent checkpoints, and monitor the per-layer grad norm, max attention logit and update/weight ratio (about 1e-3 is healthy).
**Follow-ups:**
- How do you reproduce cheaply? → Raise the LR on small models; Wortsman et al. show the same instabilities appear.
- What is the update/weight ratio? → ‖Δw‖/‖w‖ per layer. It should be around 1e-3; at 1e-1 the layer is thrashing.
**Trap:** "Just lower the LR globally." That costs throughput and misses the specific mechanisms (logit growth) that are cheap to fix.
**Source:** https://arxiv.org/abs/2309.14322, https://cs231n.github.io/neural-networks-3/

## Mixed precision

### D-22. Compare fp16 and bf16 bit-by-bit. When does bf16 hurt you?  `★★☆` `trap`
**Why it's asked:** It goes beyond the flashcard's "bf16 needs no loss scaling".
**Strong answer:**
- **fp16:** 1 sign, 5 exponent, 10 mantissa bits. Max 65504, min normal about 6.1e-5, machine ε = 2⁻¹⁰ ≈ 9.8e-4 (about 3.3 decimal digits).
- **bf16:** 1 sign, 8 exponent, 7 mantissa bits. Same range as fp32 (about 3.4e38), but ε = 2⁻⁷ ≈ 7.8e-3 (about 2.4 digits).
- Where bf16 hurts:
  - **Accumulation:** summing many small values (loss over long sequences, gradient accumulation buffers, EMAs, running BN statistics) stagnates once the increments drop below about 0.4% of the sum.
  - **Weight updates:** if master weights are bf16, an update η·g smaller than |w|·2⁻⁸ is rounded away entirely.
  - Precision-sensitive ops such as softmax normalizers, variance computation and cumulative sums.
- So keep fp32 master weights, fp32 optimizer states, and fp32 reductions (autocast does this for softmax, log, norms and loss).
**Follow-ups:**
- Which GPUs support bf16? → Ampere (A100) and newer; V100/T4 don't (natively).
- What is FP8 (H100)? → E4M3 for forward (more precision), E5M2 for gradients (more range), with per-tensor scaling factors.
**Trap:** "bf16 is strictly better than fp16." It trades precision for range.
**Source:** https://arxiv.org/abs/1710.03740, https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html

### D-23. Derive why loss scaling works and describe dynamic loss scaling precisely.  `★★☆` `derive`
**Why it's asked:** It is a derivation people hand-wave.
**Strong answer:**
- Many activation gradients in fp16 are below 6e-8 (the subnormal floor) and flush to 0. Micikevicius et al. show a large fraction of gradient values sit in that range.
- Multiply the loss by S. By linearity of the chain rule, **every gradient is scaled by S**, shifting the histogram into the representable range. Then **unscale** (divide by S in fp32) before the optimizer step, so the maths is unchanged.
- **Dynamic scaling** (PyTorch GradScaler defaults):
  - Start with S = 2¹⁶.
  - If any gradient is inf or NaN, **skip the step** and set S ← S/2.
  - After 2000 consecutive clean steps, set S ← 2S.
- Because the step is skipped, an overflow costs one iteration, not divergence.
**Follow-ups:**
- Why isn't loss scaling needed for bf16? → Its exponent range equals fp32's, so gradients don't underflow.
- What does it mean if the scale keeps falling to ~1? → Real overflow, i.e. a true instability, not scaling. Investigate the numerics (see D-16).
**Trap:** Thinking loss scaling changes the effective LR. It doesn't, because the gradients are unscaled before the step.
**Source:** https://arxiv.org/abs/1710.03740, https://docs.pytorch.org/docs/stable/amp.html

## Distributed training

### D-24. Explain what DDP actually communicates and why all replicas stay identical. What's the per-GPU communication cost?  `★★☆` `why`
**Why it's asked:** It is the foundation of distributed questions.
**Strong answer:**
- Each rank holds a full replica. Parameters are **broadcast from rank 0 at construction**. Every step, each rank computes local gradients and **all-reduces (averages) them**, so identical gradients + identical optimizer = identical weights. Nothing else is synced (BN running statistics are per rank unless you use SyncBN).
- Gradients are grouped into **buckets (~25 MB)** and all-reduced as soon as a bucket is ready, overlapping communication with the rest of the backward.
- **Ring all-reduce** sends about **2(N−1)/N × model size** per GPU (reduce-scatter + all-gather). That is nearly independent of N, which is why it scales.
**Follow-ups:**
- Error "parameters that were not used in producing loss"? → A conditional branch skipped some parameters, so their bucket never fires. Use `find_unused_parameters=True` (slower), or restructure the model.
- Why is `DistributedSampler.set_epoch(epoch)` needed? → Without it every epoch uses the same shuffle order on every rank, which silently hurts convergence.
**Trap:** "DDP averages the weights after each step." It averages gradients.
**Source:** https://arxiv.org/abs/1910.02054, https://github.com/stas00/ml-engineering

### D-25. DDP vs FSDP / ZeRO-1/2/3: what's sharded at each stage, memory per GPU for Ψ params on N GPUs, and the communication price?  `★★★` `design`
**Why it's asked:** It is the standard large-model training design question.
**Strong answer:** With mixed-precision Adam, K = 12 bytes/param of optimizer state (fp32 master weights, m, v), plus 2 for fp16 params and 2 for fp16 gradients:
- **DDP:** 16Ψ per GPU.
- **ZeRO-1** (shard optimizer states): 4Ψ + 12Ψ/N.
- **ZeRO-2** (+ gradients): 2Ψ + 14Ψ/N.
- **ZeRO-3 / FSDP full shard** (+ parameters): 16Ψ/N. Parameters are all-gathered layer by layer just in time for forward and backward, then freed.
- **Communication:** ZeRO-1/2 have the same volume as DDP (reduce-scatter + all-gather replaces all-reduce). ZeRO-3 is about **1.5×** DDP because parameters are gathered again in backward.
- Example: 7B on 8 GPUs, ZeRO-3 ≈ 112/8 = 14 GB per GPU before activations; DDP ≈ 112 GB per GPU, which won't fit.
**Follow-ups:**
- When is DDP still better? → When the model fits; DDP has less communication and simpler debugging.
- Hybrid sharding (HSDP)? → Shard within a node (fast NVLink), replicate across nodes, to cut inter-node traffic.
**Trap:** Saying FSDP is "model parallelism". Each GPU still runs the full layer computation on its own data; FSDP is sharded *data* parallelism.
**Source:** https://arxiv.org/abs/1910.02054

### D-26. "Gradient accumulation over 8 micro-batches is mathematically identical to one batch 8× bigger." True?  `★★★` `trap`
**Why it's asked:** It was a hot 2024 topic (the HF/Unsloth bug), and it combines BN, loss normalization and DDP.
**Strong answer:** It is **not exactly** identical:
1. **BatchNorm** statistics (and the running EMA updates) are computed per micro-batch: noisier and different.
2. **Loss normalization:** if each micro-batch loss is a *mean over its own tokens* and you average the micro-batch losses, sequences in short micro-batches are over-weighted. The correct approach is sum over tokens / total tokens across all micro-batches. HF fixed exactly this bug in Oct 2024: accumulated runs had higher loss than full-batch runs.
3. **Other per-batch effects:** in-batch negatives for contrastive losses (fewer negatives per micro-batch), and per-batch dropout masks (harmless).
4. **DDP:** wrap the non-final micro-steps in `model.no_sync()`, or you all-reduce 8× and waste bandwidth (the result is still correct).
- It *is* equivalent for a per-sample-mean loss with equal micro-batch sizes and no batch-coupled layers.
**Follow-ups:**
- How do you scale the loss? → Divide each micro-batch loss by the number of accumulation steps for equal-size samples, or by the global token count for variable-length sequences.
- Does the LR schedule count micro-steps or optimizer steps? → Optimizer steps; a common bug is stepping the scheduler every micro-batch.
**Trap:** Answering "yes, identical" or ignoring token-count normalization.
**Source:** https://huggingface.co/blog/gradient_accumulation, https://arxiv.org/abs/1803.08494

## Memory

### D-27. A 1.3B transformer (bf16 + AdamW) OOMs on an 80 GB GPU at seq 4096, batch 8. Do the memory budget on a whiteboard.  `★★★` `derive`
**Why it's asked:** It goes deeper than the flashcard's 16 bytes/param: it is about activations.
**Strong answer:**
- **States:** 16 B × 1.3B ≈ 21 GB (weights + gradients + fp32 master weights + Adam m, v).
- **Activations without recompute** (Korthikanti et al.): per layer ≈ s·b·h·(34 + 5·a·s/h) bytes (16-bit). With s = 4096, b = 8, h = 2048, a = 16:
  - s·b·h ≈ 6.7e7.
  - 5·a·s/h = 5·16·4096/2048 = 160, so the bracket is 194.
  - That gives ≈ 13 GB per layer; × 24 layers ≈ **313 GB**. That is the OOM.
- The a·s/h term is the materialized attention matrix. **FlashAttention** removes it (bracket ≈ 34, so ≈ 2.3 GB per layer ≈ 55 GB total, still too tight with the states).
- **Full checkpointing** brings activations down to about s·b·h·2 bytes per layer of stored inputs. **Selective** recompute only drops the 5·a·s/h attention term (≈ 34·s·b·h per layer).
- **Logits:** b·s·V·4 bytes (fp32) = 8·4096·50k·4 ≈ 6.5 GB, and 2–3× that with the softmax gradient; chunk the loss.
- Fixes: FlashAttention, activation checkpointing, micro-batch 2 with accumulation, FSDP.
**Follow-ups:**
- Inference memory? → 2 B/param weights + KV cache = 2·L·b·s·h·2 bytes (K and V, bf16). With GQA, divide by n_heads/n_kv_heads.
- Why does memory peak at the start of backward? → All forward activations are alive plus the first gradients.
**Trap:** Stopping at "16 bytes/param × 1.3B = 21 GB, so it fits". Activations dominate at long sequences.
**Source:** https://arxiv.org/abs/2205.05198, https://huggingface.co/docs/transformers/model_memory_anatomy

### D-28. Activation checkpointing: what's the compute cost, the memory you get back, and two subtle correctness gotchas?  `★★☆` `why`
**Why it's asked:** It checks whether you know the trade-off quantitatively and have used it.
**Strong answer:**
- **Compute:** forward ≈ 1 unit and backward ≈ 2 units. Full recompute adds one more forward, giving 4/3 ≈ **+33% compute** (often +20–30% wall time). **Selective** checkpointing (recompute only attention softmax and dropout) costs a few percent.
- **Memory:** store only segment boundaries. With √L segments you get **O(√L)** activation memory (Chen et al. 2016).
- Gotchas:
  - **RNG:** the dropout mask must be identical in the recompute. PyTorch checkpoint saves and restores RNG state (`preserve_rng_state=True`); custom implementations often forget.
  - **BatchNorm in train mode** updates running statistics twice (in the forward and in the recompute), skewing the EMA.
  - Non-deterministic or in-place ops in the recomputed region can produce gradient mismatches.
**Follow-ups:**
- What do you checkpoint first? → Layers with high activation size relative to compute: attention scores, MLP intermediates (4h wide), norms.
- Checkpointing vs CPU offload? → Recompute costs FLOPs; offload costs PCIe bandwidth (~25–50 GB/s). Choose based on which one is idle.
**Trap:** "It's free memory." It costs about a third more compute and has correctness traps.
**Source:** https://arxiv.org/abs/1604.06174, https://arxiv.org/abs/2205.05198

### D-29. Memory grows every iteration until OOM, even though the batch size is fixed. Usual suspects?  `★★☆` `debug`
**Why it's asked:** It is a practical PyTorch competence check.
**Strong answer:**
- **Holding graph references:** `total_loss += loss` (instead of `loss.item()`) keeps every step's autograd graph alive. The same happens when you store predictions without `.detach()` for metrics.
- **Growing Python lists** of tensors on the GPU (logging, hooks storing activations).
- **Allocator fragmentation** with variable shapes (dynamic resolution, variable sequence length): the reserved memory grows while the allocated memory doesn't. Mitigate with bucketing or padding to fixed sizes, or `expandable_segments`.
- **Validation without `torch.no_grad()`/`inference_mode()`** builds graphs.
- Diagnose with `torch.cuda.memory_allocated()` vs `memory_reserved()` per step, and the memory snapshot / `memory_summary()`.
**Follow-ups:**
- Baseline memory before the model loads? → The CUDA context takes about 0.3–1 GB per process, plus NCCL buffers.
- Why does `empty_cache()` rarely help? → It releases the cache to other processes, but your own tensors are still referenced.
**Trap:** "It's a memory leak in PyTorch." It's almost always a user reference.
**Source:** https://huggingface.co/docs/transformers/model_memory_anatomy

## Regularization

### D-30. Is dropout really "off" at inference? Give two situations where dropout behaviour at test time matters.  `★★☆` `trap`
**Why it's asked:** It probes inverted-dropout scaling, MC dropout and production bugs.
**Strong answer:**
- With **inverted dropout** (the standard), train scales survivors by 1/(1−p), so inference is a plain identity. With the original formulation you instead multiply by (1−p) at test time. Mixing the two conventions after porting weights gives activations off by 1/(1−p).
- **MC dropout:** deliberately keep dropout on at inference, run T passes, and use the predictive variance as an approximate Bayesian **epistemic uncertainty** (Gal & Ghahramani). It is useful for active learning and OOD flags, at T× cost.
- **Bug:** forgetting `model.eval()` gives stochastic, worse predictions; the same applies in exported ONNX if the graph was traced in train mode.
- **Variance shift:** dropout placed before BN makes the BN running variance (computed with dropout noise) mismatch inference, causing an accuracy drop. Put dropout after the last BN, or use the Gaussian/uniform variants (Li et al.).
**Follow-ups:**
- Why do modern LLMs pretrain with dropout 0? → Single-epoch training on huge data means little overfitting, and dropout costs throughput.
- Is MC dropout well calibrated? → Not especially; deep ensembles usually beat it.
**Trap:** "Dropout doesn't matter at inference", missing the BN variance shift and MC dropout.
**Source:** https://arxiv.org/abs/1801.05134

### D-31. Label smoothing improves accuracy, but your distilled student gets *worse* when the teacher was trained with it. Why?  `★★★` `why`
**Why it's asked:** It is a known counter-intuitive result (Müller, Kornblith, Hinton).
**Strong answer:**
- With smoothing ε over K classes, the target is (1−ε) on the true class and ε/(K−1) (or ε/K) elsewhere. The optimal logit gap becomes **finite** (≈ log((1−ε)(K−1)/ε)) instead of ∞, so the model can't become arbitrarily confident. That improves calibration and accuracy.
- Side effect: penultimate-layer representations of each class collapse into **tight, equidistant clusters**. The information about *which wrong classes are similar* is erased.
- Distillation relies on exactly that "dark knowledge" in the teacher's non-target probabilities, so a smoothed teacher is a worse teacher, even with higher accuracy.
**Follow-ups:**
- Label smoothing vs temperature scaling for calibration? → Smoothing calibrates during training; temperature is post-hoc. They can be combined, but smoothing plus temperature may over-soften.
- Label smoothing for detection classification heads? → It can reduce score sharpness and change the NMS ordering; tune it carefully.
**Trap:** "Better teacher accuracy → better student."
**Source:** https://arxiv.org/abs/1906.02629

### D-32. What do mixup/CutMix do to the decision boundary, and when do they hurt?  `★★☆` `why`
**Why it's asked:** It tests whether you can reason about augmentation as regularization.
**Strong answer:**
- **Mixup:** x̃ = λxᵢ + (1−λ)xⱼ, ỹ = λyᵢ + (1−λ)yⱼ with λ ~ Beta(α, α), α ≈ 0.2–0.4. It enforces **linear behaviour between training points**, which reduces over-confidence far from the data, improves calibration and adversarial and label-noise robustness, and acts as vicinal risk minimization.
- **CutMix:** pastes a patch and mixes labels by area ratio. It keeps local image statistics natural (better for localization) and is standard for ViT/DeiT training.
- When they hurt:
  - **Small models or short schedules** (underfitting gets worse).
  - **Fine-grained tasks** where blending destroys the discriminative cue.
  - **Dense prediction** (detection/segmentation) unless the boxes and masks are mixed consistently.
  - Calibration-sensitive pipelines when combined with label smoothing (double softening).
**Follow-ups:**
- What does mixup do to the loss value? → The train loss never reaches 0 (soft targets), so the train/val comparison is skewed (see D-19).
- Copy-paste vs CutMix for detection? → Copy-paste moves *instances with masks* and keeps labels exact, and is strong for rare classes.
**Trap:** "Mixup is just augmentation, so more is always better."
**Source:** https://arxiv.org/abs/1710.09412, https://arxiv.org/abs/2012.07177

## Generative models

### D-33. Derive the ELBO in two lines, then explain posterior collapse and how to fight it.  `★★☆` `derive`
**Why it's asked:** It is the VAE depth test beyond the flashcard definition.
**Strong answer:**
- log p(x) = E_q[log p(x,z) − log q(z|x)] + KL(q(z|x) ‖ p(z|x)). The KL is ≥ 0, so **log p(x) ≥ ELBO = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))**. The gap is exactly the KL to the true posterior.
- Gaussian KL in closed form: ½·Σ(μ² + σ² − log σ² − 1).
- **Posterior collapse:** a powerful decoder (autoregressive, or a VAE-LM) models x without z, and q(z|x) → p(z) makes the KL term 0. The latent is unused.
- Fixes: **KL annealing** (β from 0 → 1), **free bits** (no KL penalty below a threshold per dimension), a weaker decoder or word dropout, δ-VAE, or VQ-VAE (discrete latents, no KL term).
**Follow-ups:**
- Why are VAE samples blurry? → A Gaussian likelihood is equivalent to MSE, and the decoder predicts the *mean* over plausible outputs. A factorized likelihood can't represent sharp multimodal detail.
- What role does the VAE play in Stable Diffusion? → A perceptual compressor (8× downsampling to the latent), trained with KL + perceptual + adversarial losses. Diffusion runs in that latent space.
**Trap:** Writing the ELBO with the KL to the *true posterior* as the optimized term, or claiming the reparameterization trick is what makes it a lower bound.
**Source:** https://arxiv.org/abs/1312.6114, https://lilianweng.github.io/posts/2021-07-11-diffusion-models/

### D-34. Why does the original minimax GAN generator loss saturate, and what did the non-saturating and Wasserstein losses fix?  `★★★` `derive`
**Why it's asked:** It goes deeper than "mode collapse exists".
**Strong answer:**
- **Minimax:** G minimizes log(1 − D(G(z))). Early on, D easily rejects fakes (D → 0), where d/dD log(1−D) ≈ −1 but the gradient through the sigmoid logit vanishes. The result is a **saturated gradient for G** exactly when it's worst.
- **Non-saturating:** G maximizes log D(G(z)), giving a strong gradient when D(G(z)) ≈ 0. It has the same fixed point but different dynamics.
- **Theory:** with an optimal D, the minimax objective is 2·JS(p_data ‖ p_g) − log 4. When the supports are disjoint (common on low-dimensional manifolds), JS = log 2 is constant, so there is zero useful gradient.
- **WGAN:** uses the Earth-Mover distance, which is continuous even with disjoint supports. The critic must be 1-Lipschitz (weight clipping → gradient penalty → spectral norm).
- Diagnostics: D loss → 0 with G loss rising means D is winning; low sample diversity or FID plateaus mean mode collapse.
**Follow-ups:**
- Why use TTUR? → Different learning rates for D and G converge to a local Nash equilibrium (Heusel et al.).
- Why did diffusion win? → A stable single-model MSE objective, likelihood-based mode coverage, and easy conditioning; GANs remain useful for 1-step generation and adversarial distillation.
**Trap:** "GANs minimize JS divergence so they're stable." The JS gradient is exactly the problem.
**Source:** https://arxiv.org/abs/1701.00160, https://arxiv.org/abs/1701.07875

### D-35. In DDPM, why predict the noise ε rather than x₀ directly? Write the forward closed form and the training loss.  `★★☆` `derive`
**Why it's asked:** It tests diffusion basics at the derivation level.
**Strong answer:**
- **Forward:** q(x_t | x₀) = N(√ᾱ_t·x₀, (1−ᾱ_t)I), i.e. x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε with ᾱ_t = Π(1−β_s). You can sample any t in one shot, so training is cheap.
- **Loss:** L_simple = E_{t,x₀,ε} ‖ε − ε_θ(x_t, t)‖². It is a reweighted ELBO (dropping the per-t weights improves sample quality).
- **Why ε:** the target has unit variance at *every* t (well-conditioned regression), and it equals the (scaled) **score** ∇log p(x_t) = −ε/√(1−ᾱ_t). Predicting x₀ at high noise is a near-impossible, high-variance target.
- **v-prediction** (v = √ᾱ·ε − √(1−ᾱ)·x₀) is better behaved at both ends and is used with zero-terminal-SNR schedules and distillation.
- Sampling: trained with T = 1000; DDIM (deterministic) or DPM-Solver samples in 20–50 steps.
**Follow-ups:**
- What does flow matching change? → It learns a velocity field along straight paths x_t = (1−t)x₀ + tε. The target is v = ε − x₀, and the sampler needs fewer steps (SD3 and Flux use rectified flow).
- Why does the noise schedule matter at high resolution? → At the same noise level, larger images keep more signal, so schedules are shifted toward more noise.
**Trap:** "The network removes all the noise in one step." It predicts noise to take one small reverse step (or a score).
**Source:** https://arxiv.org/abs/2006.11239, https://lilianweng.github.io/posts/2021-07-11-diffusion-models/, https://arxiv.org/abs/2403.03206

### D-36. How does classifier-free guidance work, how is it trained, and what does the guidance scale trade off?  `★★☆` `why`
**Why it's asked:** It is ubiquitous in text-to-image work and often misunderstood.
**Strong answer:**
- **Training:** one network, conditional ε_θ(x_t, c). Drop the condition (replace it with a null token ∅) with probability ~10–20%, so the same model also learns the unconditional ε_θ(x_t, ∅).
- **Sampling:** ε̃ = ε_θ(x_t, ∅) + w·(ε_θ(x_t, c) − ε_θ(x_t, ∅)). Here w = 1 is plain conditional, and w > 1 extrapolates toward the condition (typical w ≈ 5–8 for SD 1.x).
- It approximates sampling from p(x)·p(c|x)^w, i.e. an implicit classifier gradient, **without training a classifier** (unlike classifier guidance).
- Trade-off: higher w gives better prompt adherence and "quality" but **less diversity**, oversaturated colours and artefacts. It costs **2 forward passes per step** (batched).
- **Negative prompts** replace ∅ with an undesired-concept embedding.
**Follow-ups:**
- How do distilled models remove the 2× cost? → Guidance distillation trains a student that takes w as input.
- Why are images oversaturated at high w? → The extrapolated ε pushes x₀ predictions outside the data range; dynamic thresholding or rescaling helps.
**Trap:** "CFG uses a separately trained classifier"; that is classifier guidance (Dhariwal & Nichol).
**Source:** https://arxiv.org/abs/2207.12598

## Self-supervised & contrastive

### D-37. Write InfoNCE, state what it bounds, and explain what the temperature controls. What happens with τ = 0.01 vs τ = 1?  `★★☆` `derive`
**Why it's asked:** It is the core of CLIP, SimCLR and dense retrievers.
**Strong answer:**
- L = −log[exp(s(q,k⁺)/τ) / Σ_{j=0..N} exp(s(q,k_j)/τ)], with s = cosine similarity. This is cross-entropy over N+1 candidates.
- **MI bound:** I(q; k) ≥ log(N+1) − L. More negatives give a tighter bound, which is why batch or queue size matters.
- **Temperature:**
  - **Small τ** sharpens the softmax, so the gradient concentrates on the **hardest negatives**. Embeddings become more uniform and separable, but optimization is unstable and false negatives are punished.
  - **Large τ** treats all negatives about equally and gives a weaker, smoother signal; representations are less discriminative.
- SimCLR uses τ ≈ 0.1–0.5. CLIP *learns* τ (initialized at 0.07, logit scale clipped at 100).
- Wang & Isola decompose the objective into **alignment** (positives close) and **uniformity** (spread over the hypersphere).
**Follow-ups:**
- Why L2-normalize embeddings? → It bounds the logits so τ alone sets the sharpness, and makes the geometry a hypersphere.
- How do false negatives hurt? → Duplicates or same-class pairs get pushed apart. Remedies: debiased contrastive loss, removing near-duplicates, supervised contrastive loss.
**Trap:** Calling τ "just a scaling hyperparameter" without linking it to hard-negative weighting.
**Source:** https://arxiv.org/abs/2005.10242, https://lilianweng.github.io/posts/2021-05-31-contrastive/, https://arxiv.org/abs/2103.00020

### D-38. BYOL/SimSiam have no negatives. Why don't they collapse to a constant, and how would you detect collapse in your own run?  `★★★` `why`
**Why it's asked:** It is a frontier understanding of SSL, and it has practical monitoring value.
**Strong answer:**
- **Complete collapse** (every input → the same vector) minimizes a positives-only loss trivially.
- BYOL/SimSiam avoid it with **asymmetry**: a **predictor** on the online branch, **stop-gradient** on the target branch, and (BYOL) an **EMA target**. These dynamics make the constant solution unstable rather than forbidden. Remove the stop-gradient or the predictor and the model collapses quickly.
- **VICReg** makes it explicit: a variance term (std per dimension ≥ 1), an invariance term and a covariance term (decorrelate dimensions).
- **Dimensional collapse:** embeddings span only a low-dimensional subspace, even in contrastive methods.
- Detection:
  - Per-dimension std of the L2-normalized embeddings. For a healthy d-dimensional unit vector it is about 1/√d; collapse goes to 0.
  - Effective rank or singular-value spectrum of the embedding matrix.
  - kNN or linear-probe accuracy on a small labelled set.
  - A loss that drops suspiciously fast to its floor.
**Follow-ups:**
- Why does MoCo need a momentum encoder? → Queue keys must be consistent over many steps; a slowly moving EMA encoder keeps old keys comparable.
- Why does SimCLR need batch 4096+ and MoCo doesn't? → SimCLR's negatives come from the batch; MoCo decouples the number of negatives (65k queue) from the batch.
**Trap:** "BYOL works because of BatchNorm leaking negatives." That was an early hypothesis, later refuted: BYOL also works without BN given proper init and normalization.
**Source:** https://arxiv.org/abs/2006.07733, https://arxiv.org/abs/2105.04906, https://arxiv.org/abs/1911.05722

### D-39. You train CLIP-style on 10M in-house image-text pairs. Zero-shot accuracy is poor even though the training loss is low. What do you check?  `★★★` `scenario`
**Why it's asked:** It is an applied SSL debugging scenario (AV teams build in-domain CLIP for data search).
**Strong answer:**
- **Shortcut learning:** captions contain filenames, timestamps or templated metadata that identify the image trivially. The loss falls without semantics, so strip the leaky tokens.
- **Batch composition:** if batches come from one drive or scene, negatives are near-duplicates (false negatives), or trivially easy if all batches differ by camera. Shuffle globally and dedupe.
- **Too-small global batch:** fewer negatives give a weak bound. Gather embeddings across GPUs (all-gather) before the loss.
- **Temperature:** a learned τ hitting the clamp (logit scale 100) can signal over-confidence on easy negatives.
- **Prompt mismatch:** training captions are long logs, but zero-shot prompts are "a photo of a {class}". Use prompt ensembles in the caption style.
- **Evaluation:** check retrieval recall@k on held-out pairs separately from zero-shot classification.
**Follow-ups:**
- When should you fine-tune a pretrained CLIP vs train from scratch? → With 10M pairs, fine-tuning (or LiT: locked image tower, train text) almost always wins.
- What's a cheap health metric during training? → In-batch retrieval accuracy and the alignment/uniformity metrics.
**Trap:** "Low contrastive loss means good representations." Shortcuts minimize InfoNCE too.
**Source:** https://arxiv.org/abs/2103.00020, https://arxiv.org/abs/2005.10242

### D-40. Weight decay, BN and EMA interact in your SSL/teacher-student run: the EMA teacher's accuracy is much worse than the student's. Why?  `★★★` `debug`
**Why it's asked:** EMA models are everywhere (Mean Teacher, BYOL, DINO, detection EMA), and this is a subtle bug.
**Strong answer:**
- **BN buffers are not EMA'd:** many implementations average only `parameters()`, not `buffers()`, so the teacher's running mean/var stay at init or are copied inconsistently. Average the buffers too (or copy them).
- **Decay too high** for the run length: with 0.9999 the EMA has a horizon of about 10k steps. On a short fine-tune the teacher lags far behind, so use a warmup on the decay (e.g. ramp 0.99 → 0.9999).
- **Mixed precision:** an EMA kept in bf16 stagnates (update (1−0.9999)·Δ is below bf16 resolution). Keep the EMA in fp32.
- **Evaluation mode:** the teacher must run in eval mode with *its own* BN statistics.
**Follow-ups:**
- Why does an EMA usually beat the raw weights? → Averaging iterates approximates the solution at the center of the SGD noise ball, similar to LR decay or SWA.
- How does DINO avoid collapse with an EMA teacher? → Centering plus sharpening of the teacher outputs.
**Trap:** Blaming the decay value only, missing BN buffers and the precision of the EMA weights.
**Source:** https://arxiv.org/abs/2006.07733, https://arxiv.org/abs/1710.03740

## Rapid-fire (one-liners)
- Expected initial cross-entropy for K balanced classes? → ln K (≈ 2.30 for 10, 6.91 for 1000).
- PyTorch default `nn.Linear` weight variance? → 1/(3·fan_in), from kaiming_uniform with a = √5.
- fp16 max value / machine ε? → 65504 / 2⁻¹⁰ ≈ 9.8e-4.
- bf16 machine ε? → 2⁻⁷ ≈ 7.8e-3.
- Default GradScaler init scale and growth interval? → 2¹⁶ and 2000 steps.
- Ring all-reduce bytes per GPU? → 2(N−1)/N × message size.
- ZeRO-3 communication vs DDP? → About 1.5×.
- AdamW typical LLM hyperparameters? → β₁ = 0.9, β₂ = 0.95, wd = 0.1, clip 1.0.
- Should you decay LayerNorm γ / biases? → No; exclude params with ndim < 2.
- Full activation checkpointing compute overhead? → About +33% (one extra forward).
- Activation memory per transformer layer (no FlashAttention)? → s·b·h·(34 + 5·a·s/h) bytes.
- KV-cache bytes? → 2 (K and V) × layers × batch × seq × n_kv_heads × head_dim × bytes per element.
- Gaussian KL in a VAE? → ½·Σ(μ² + σ² − log σ² − 1).
- CFG condition-dropout rate in training? → About 10–20%.
- DDPM forward closed form? → x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε.
- InfoNCE MI bound? → I ≥ log(N+1) − L.
- CLIP initial temperature? → 0.07 (logit scale capped at 100).
- Why does BN fold at inference? → Its eval-mode statistics are constants, so it's an affine transform merged into the conv weights and bias.
- GroupNorm default groups? → 32.
- Does `torch.optim.Adam(weight_decay=…)` decouple? → No, it's L2; use AdamW.
- Healthy update/weight ratio? → About 1e-3 per layer.
- Label smoothing's effect on the optimal logit gap? → Finite (≈ log((1−ε)(K−1)/ε)) instead of ∞.
- Linear scaling rule warmup used for the 8k batch ImageNet run? → 5 epochs gradual warmup.
- Mixup λ distribution? → Beta(α, α), α ≈ 0.2–0.4.
- Why might a val set beat train in video data? → Leakage of near-duplicate frames from the same drive.

## Best sources for this topic
- http://karpathy.github.io/2019/04/25/recipe/ — Karpathy's step-by-step debugging and training recipe; the backbone of most "debug this" rounds.
- https://github.com/google-research/tuning_playbook — Google's systematic tuning playbook covering batch size, LR schedules and how to run experiments.
- https://arxiv.org/abs/1711.05101 — the AdamW paper; the canonical L2-vs-decay trap.
- https://arxiv.org/abs/1706.02677 — linear scaling, warmup, zero-γ init and BN details for large-batch training.
- https://arxiv.org/abs/1910.02054 — ZeRO; memory per stage and communication-volume numbers to quote.
- https://arxiv.org/abs/2205.05198 — the activation-memory formula and selective recomputation; senior-level memory budgeting.
- https://arxiv.org/abs/1710.03740 — mixed-precision training: loss scaling and fp32 master weights.
- https://arxiv.org/abs/2309.14322 — loss-spike mechanisms (attention-logit growth, z-loss, QK-norm) from 2023 practice.
- https://huggingface.co/blog/gradient_accumulation — the 2024 gradient-accumulation normalization bug; a great modern trap.
- https://lilianweng.github.io/posts/2021-07-11-diffusion-models/ — the clearest derivation-level diffusion reference.
- https://lilianweng.github.io/posts/2021-05-31-contrastive/ — a comprehensive survey of contrastive objectives and tricks.
- https://arxiv.org/abs/2201.00650 — Deep Learning Interviews (Kashani): hundreds of solved derivation-style questions for drilling.
