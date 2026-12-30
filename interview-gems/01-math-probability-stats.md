# Interview Gems — Math, Probability & Statistics
> How interviewers probe this topic
> - **What they test:** whether you can *derive* things you normally call from a library (softmax Jacobian, Newton step, CUPED θ), and whether you know where the math breaks in practice (conditioning, fp16, peeking).
> - **Typical rounds:** phone screen (probability puzzles, Bayes), ML-depth onsite (backprop/optimization derivations at a whiteboard), product/DS rounds (A/B testing, p-values), quant-flavoured AI labs (brainteasers with follow-up chains).
> - **How they drill:** start with a textbook question, then change one assumption ("now the test is run twice", "now d ≫ n", "now you peek daily") to see if you reason or recite.
> - **Red flags:** "p = 0.03 means 97% chance the effect is real"; inverting XᵀX explicitly; saying Adam is "just better"; forgetting priors/base rates; no sanity-check numbers (e.g. initial loss = ln C).

## Linear algebra

### M-01. You want the best rank-k approximation of a matrix W. What is it, what is the error, and how does it connect to LoRA?  `★★☆` `derive`
**Why it's asked:** Tests whether SVD is a working tool for you, not a definition.
**Strong answer:**
- Eckart–Young: truncated SVD W_k = Σ_{i≤k} σ_i u_i v_iᵀ is optimal in both Frobenius and spectral norm.
- Errors: ‖W − W_k‖_F = sqrt(Σ_{i>k} σ_i²); ‖W − W_k‖_2 = σ_{k+1}.
- Storage drops from m·n to k(m+n+1).
- LoRA freezes W and learns ΔW = BA with B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}. For d = k = 4096, r = 8 that is 65,536 trainable params vs 16.8M (≈0.4%).
- LoRA assumes the *update* is low-rank, not W itself. Pretrained W is usually high-rank.
**Follow-ups:**
- How do you pick k? → Look at the singular-value spectrum, e.g. keep 90–99% of Σσ_i² energy, or validate downstream accuracy.
- Why is B initialised to zero in LoRA? → So that ΔW = 0 at step 0 and the model starts exactly at the pretrained function.
**Trap:** Saying PCA/SVD compression is "lossless if k is large enough". It is only exact when k ≥ rank. Another trap is running PCA on uncentered data, where the first component just points at the mean.
**Source:** https://arxiv.org/abs/2106.09685, https://huyenchip.com/ml-interviews-book/contents/5.1.2-matrices.html

### M-02. Why shouldn't you solve least squares with `inv(X.T @ X) @ X.T @ y`?  `★★☆` `why`
**Why it's asked:** Numerical maturity: conditioning and stability, not just algebra.
**Strong answer:**
- Forming XᵀX squares the condition number: κ(XᵀX) = κ(X)². If κ(X) = 1e5, then κ(XᵀX) = 1e10, which leaves ~6 correct digits in float64 and nothing usable in float32.
- Explicit inversion is also slower and less accurate than solving a linear system.
- Use QR (X = QR, solve Rw = Qᵀy) at κ(X) cost, or SVD/`lstsq` (pseudo-inverse, handles rank deficiency).
- Ridge fixes conditioning: the eigenvalues of XᵀX + λI are σ_i² + λ, so κ = (σ_max² + λ)/(σ_min² + λ).
**Follow-ups:**
- When is the normal-equations route acceptable? → When X is small, well-conditioned and standardized; then Cholesky on XᵀX is fastest.
- What does `lstsq` return when X is rank-deficient? → The minimum-norm solution among all minimizers.
**Trap:** "XᵀX is invertible, so it's fine." Invertible in exact arithmetic is not the same as well-conditioned in floating point.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.2-matrices.html

### M-03. You have n = 500 images with d = 1,000,000 pixels. How do you do PCA without a 10¹²-entry covariance?  `★★☆` `design`
**Why it's asked:** The AB vs BA trick (eigenfaces / kernel / dual form) shows up everywhere.
**Strong answer:**
- AB and BA share their nonzero eigenvalues. If (XXᵀ)u = λu with X n×d centered, then v = Xᵀu is an eigenvector of XᵀX with the same λ.
- So eigendecompose the 500×500 Gram matrix XXᵀ (cost O(n²d + n³)) and map back with v = Xᵀu/‖Xᵀu‖.
- Or use a thin/randomized SVD of X directly: cost O(n·d·k).
- Same idea as dual ridge: w = Xᵀ(XXᵀ + λI)⁻¹y needs an n×n solve instead of d×d.
**Follow-ups:**
- Rank of the covariance here? → At most n − 1 = 499 after centering.
- Randomized SVD idea? → Project onto ~k+10 random directions, orthonormalize, then do a small SVD. It is accurate when the spectrum decays.
**Trap:** Saying you would compute `np.cov` on 10⁶ features, which needs 8 TB in float64.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.2-matrices.html

### M-04. A matrix has determinant 1e-100. Is it ill-conditioned?  `★☆☆` `trap`
**Why it's asked:** Separates people who memorised "det ≈ 0 means nearly singular" from those who understand scale.
**Strong answer:**
- Not necessarily. 0.1·I in 100 dimensions has det = 0.1¹⁰⁰ = 1e-100, but κ = 1, which is perfectly conditioned.
- The determinant scales as c^n under A → cA, while conditioning is scale-invariant.
- Measure conditioning with κ = σ_max/σ_min, or the smallest singular value relative to the largest.
- The determinant is a volume scale factor (it matters for change of variables in normalizing flows), not a stability measure.
**Follow-ups:**
- What does det give in normalizing flows? → log|det J| is the log-density correction, so flows use triangular Jacobians to make it O(d).
- Product of eigenvalues equals? → det; their sum equals the trace.
**Trap:** Using |det| < ε as a singularity test.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.2-matrices.html

### M-05. Why do vanilla RNN gradients explode or vanish? Answer with eigenvalues.  `★★☆` `derive`
**Why it's asked:** Links linear algebra to a training pathology.
**Strong answer:**
- For a linearised recurrence h_t = W h_{t−1}, ∂h_T/∂h_0 = Wᵀ (times activation-derivative diagonals at each step).
- If W = QΛQ⁻¹, then W^T = QΛ^TQ⁻¹. Components grow like |λ_i|^T. With spectral radius ρ > 1 they explode; with ρ < 1 they vanish.
- At T = 100, ρ = 1.05 gives a factor of ≈131; ρ = 0.95 gives ≈0.006. tanh' ≤ 1 pushes further toward vanishing.
- Fixes: gating (LSTM/GRU have an additive cell path), orthogonal init (ρ = 1), gradient clipping (for explosion only), and residual connections.
**Follow-ups:**
- Can a matrix with ρ < 1 still cause transient blow-up? → Yes. Non-normal matrices can have ‖W^t‖ ≫ 1 for moderate t before decaying.
- Why does clipping not fix vanishing? → It only caps the norm; it cannot recover lost signal.
**Trap:** "Use ReLU to fix it." ReLU in a recurrence can still explode; the issue is the repeated matrix product.
**Source:** https://cs231n.github.io/optimization-2/, https://arxiv.org/abs/2201.00650

### M-06. Two random 768-dimensional embeddings: what cosine similarity do you expect, and why should a RAG/retrieval engineer care?  `★★☆` `why`
**Why it's asked:** High-dimensional geometry intuition (concentration of measure, Johnson–Lindenstrauss).
**Strong answer:**
- For isotropic random unit vectors, cos ≈ N(0, 1/d). At d = 768 the std is ≈ 0.036, so random pairs are almost orthogonal.
- So a cosine of 0.3 can be highly significant. But real embedding spaces are anisotropic (all vectors share a common direction), so the "random" baseline is often 0.2–0.6. Calibrate thresholds per model.
- JL lemma: n points can be projected to k = O(log n / ε²) dimensions while preserving pairwise distances within (1 ± ε). That is why random projection and Matryoshka truncation work reasonably well.
**Follow-ups:**
- How do you fix anisotropy? → Mean-centering, whitening, or contrastive fine-tuning.
- Does JL depend on the original d? → No, only on n and ε.
**Trap:** Using a fixed similarity threshold (e.g. 0.8) across embedding models without checking the score distribution.
**Source:** https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma, https://huyenchip.com/ml-interviews-book/contents/5.1.1-vectors.html

### M-07. You need tr(A) or tr(H) for a 10⁹-parameter Hessian you can only access via matrix-vector products. How?  `★★★` `design`
**Why it's asked:** Senior-level "matrix-free" thinking (Hessian traces for sharpness, influence functions, log-dets).
**Strong answer:**
- Hutchinson estimator: tr(A) = E[zᵀAz] for z with E[zzᵀ] = I, e.g. Rademacher ±1. Average over m probes; the variance shrinks as 1/m.
- Get Hv without forming H: a Hessian-vector product costs ≈ 2–4× a gradient (Pearlmutter's trick / double backprop: ∇(∇L·v)).
- For the top eigenvalue (sharpness), use power iteration or Lanczos on HVPs.
- log det(A) = tr(log A) can be estimated with stochastic Lanczos quadrature.
**Follow-ups:**
- Why Rademacher rather than Gaussian probes? → Lower variance: for Rademacher the variance is 2Σ_{i≠j}A_ij², with no diagonal term.
- What uses Hessian top eigenvalues in practice? → Sharpness / edge-of-stability analysis, LR selection, SAM.
**Trap:** "Compute the Hessian with autograd and take its trace." That needs O(d²) memory.
**Source:** https://arxiv.org/abs/2103.00065

## Calculus & backprop

### M-08. Derive the full softmax Jacobian, and use it to show cross-entropy is convex in the logits.  `★★☆` `derive`
**Why it's asked:** The flashcard result p − y is well known. The Jacobian and Hessian are the drill-down.
**Strong answer:**
- p_i = e^{z_i}/Σe^{z_j} gives ∂p_i/∂z_j = p_i(δ_ij − p_j). In matrix form, J = diag(p) − ppᵀ.
- J·1 = p − p(Σp) = 0, so J is singular. Softmax is invariant to adding a constant to every logit (which is why subtracting max(z) is free).
- With L = −Σ y_i log p_i and Σy = 1: ∇_z L = p − y. The Hessian ∇²_z L = diag(p) − ppᵀ, independent of y.
- PSD check: vᵀ(diag(p) − ppᵀ)v = Σp_i v_i² − (Σp_i v_i)² = Var_p(v) ≥ 0. So CE is convex in z, and in W for a linear model z = Wx.
**Follow-ups:**
- Largest eigenvalue bound? → ≤ 1/2. This is used for majorization/Newton bounds in multinomial logistic regression.
- Why does the Hessian not depend on y? → CE is the log-partition function minus a linear term in z, and the log-partition function's Hessian is the covariance.
**Trap:** Writing the Jacobian as diag(p(1 − p)), which only gives the diagonal and ignores the cross terms.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html, https://cs231n.github.io/optimization-2/

### M-09. For Y = XW (X: B×d, W: d×h), derive dL/dW and dL/dX. What must you keep in memory, and why does that matter?  `★☆☆` `derive`
**Why it's asked:** Matrix calculus via shape-matching, plus the activation-memory implication.
**Strong answer:**
- dW = Xᵀ·dY (d×h); dX = dY·Wᵀ (B×d). Check that the shapes match; it is the fastest sanity check.
- dW needs X, so every layer's input activation is stored from forward to backward. Memory ∝ batch × seq × hidden × layers.
- That is the reason for activation checkpointing (recompute instead of store, ~33% more compute) and why batch size is usually limited by activations, not weights.
- Bias: db = Σ_batch dY (sum over rows).
**Follow-ups:**
- Gradient of tr(AXB) w.r.t. X? → AᵀBᵀ.
- Gradient of xᵀAx? → (A + Aᵀ)x, which is 2Ax if A is symmetric.
**Trap:** Getting transposes wrong and "fixing" them by trial, or forgetting to sum the bias gradient across the batch.
**Source:** https://cs231n.github.io/optimization-2/, https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf

### M-10. Why train a sigmoid output with BCE instead of MSE? Show it with gradients.  `★★☆` `derive`
**Why it's asked:** Classic "why" with a one-line derivation.
**Strong answer:**
- With p = σ(z), the MSE gradient is ∂L/∂z = (p − y)·p(1 − p). When the model is confidently wrong (p ≈ 0, y = 1), p(1 − p) ≈ 0, so learning stalls.
- With BCE, ∂L/∂z = p − y. The σ' factor cancels, so the gradient is largest exactly when the model is most wrong.
- BCE is convex in z (and in w for logistic regression). Sigmoid + MSE is non-convex in w.
- BCE is the MLE under a Bernoulli likelihood. MSE is the MLE under a Gaussian, which is a mismatch for 0/1 targets.
**Follow-ups:**
- Gradient when p = 0.01 and y = 1? → BCE: −0.99. MSE: −0.99 × 0.0099 ≈ −0.0098, about 100× smaller.
- When is MSE on probabilities used anyway? → The Brier score, as an evaluation metric for calibration.
**Trap:** "MSE is fine because both are minimized at p = y." True at the optimum, but the dynamics and convexity differ.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html

### M-11. Debug: an fp16 model's loss is fine for 2k steps, then becomes NaN. Where do you look first?  `★★☆` `debug`
**Why it's asked:** A real-world numerical scenario with a chain of hypotheses.
**Strong answer:**
- fp16 max is ≈65,504 and its smallest normal is ≈6e-5. exp(12) ≈ 1.6e5 already overflows, so an unfused softmax, `log(softmax(x))` or exp in a custom loss is suspect #1. Use log-softmax / log-sum-exp (subtract the max).
- Gradient underflow/overflow: check that dynamic loss scaling is on and that the skip-step count is not stuck.
- Growing logits or attention scores (no QK-norm, LR too high): log the max |logit| and the grad norm per layer. Spikes before the NaN are telling.
- Division by a near-zero norm (cosine sim, LayerNorm with tiny ε in fp16), or `sqrt(0)` whose gradient is infinite.
- Data: a bad batch (inf/NaN features, empty sequences). Use `torch.autograd.detect_anomaly` and dump the batch.
- Mitigations: bf16 (same exponent range as fp32), grad clipping, lower LR or longer warmup, z-loss on logits.
**Follow-ups:**
- Why does bf16 rarely need loss scaling? → It has 8 exponent bits like fp32 (range ~1e38) and only loses mantissa precision.
- Why does log(softmax) fail where log_softmax works? → softmax underflows to 0 and log(0) = −inf. log_softmax computes z − LSE(z) directly.
**Trap:** Immediately lowering the LR without finding the operation that produced the first inf.
**Source:** https://cs231n.github.io/optimization-2/, https://arxiv.org/abs/2201.00650

### M-12. Derive the gradient of an L2-normalized embedding u = x/‖x‖. What does it imply for contrastive training?  `★★★` `derive`
**Why it's asked:** It tests matrix calculus with a practical consequence (embedding-norm growth).
**Strong answer:**
- ∂u/∂x = (I − uuᵀ)/‖x‖, a projection onto the tangent space, scaled by 1/‖x‖.
- The gradient w.r.t. x is orthogonal to x, so gradient steps never shrink ‖x‖ to first order. A finite step moves along the tangent, which increases the norm (Pythagoras: ‖x + δ‖² = ‖x‖² + ‖δ‖²).
- As ‖x‖ grows, the effective learning rate on the direction falls as 1/‖x‖². This acts as an implicit LR decay, and weight decay counteracts it.
- At ‖x‖ → 0 the gradient blows up. Add ε to the norm.
**Follow-ups:**
- Why a temperature τ in InfoNCE? → Cosines lie in [−1, 1]; dividing by τ ≈ 0.05–0.1 sharpens the softmax so that hard negatives get gradient.
- Same effect anywhere else? → Scale-invariant weights before BatchNorm/LayerNorm have the same orthogonal-gradient property.
**Trap:** Assuming normalization makes the norm irrelevant to optimization. It changes the effective step size.
**Source:** https://arxiv.org/abs/1807.03748, https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf

### M-13. Forward-mode vs reverse-mode autodiff: when would you use each, and what does a Hessian-vector product cost?  `★★☆` `why`
**Why it's asked:** It checks that you understand backprop as one point in the autodiff design space.
**Strong answer:**
- For f: ℝⁿ → ℝᵐ, forward mode computes Jacobian-vector products; the full J costs n passes. Reverse mode computes vector-Jacobian products; the full J costs m passes.
- With a scalar loss (m = 1) and n = 10⁹ parameters, reverse mode gives the whole gradient in about 1 pass (≈2–3× forward FLOPs). It pays in memory, because activations must be stored.
- Forward mode suits few inputs and many outputs: sensitivity analysis, Jacobian columns, and some PINN tricks.
- HVP: forward-over-reverse costs O(1) gradient evaluations (a small constant multiple), with no d² memory.
**Follow-ups:**
- Which mode avoids storing activations? → Forward mode, which needs O(1) extra memory per JVP.
- How do JAX `jvp`/`vjp` map to this? → jvp = forward, vjp = reverse; `jacfwd`/`jacrev` choose based on shape.
**Trap:** "Backprop is just the chain rule." True, but the interviewer wants the cost asymmetry that makes it the right choice.
**Source:** https://cs231n.github.io/optimization-2/, https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b

### M-14. You wrote a custom backward. How do you gradient-check it properly?  `★☆☆` `code`
**Why it's asked:** Practical rigour. Many candidates do the check wrong.
**Strong answer:**
- Centered difference: (f(x + h) − f(x − h))/(2h) has error O(h²). The forward difference has error O(h).
- Use float64, h ≈ 1e-5 to 1e-6, and compare the relative error |a − n|/max(|a|, |n|, tiny). Below 1e-7 is good; above 1e-4 is likely a bug.
- Check a few random coordinates on a small input. Turn off dropout and randomness, and fix BN mode.
- Kinks (ReLU, max, abs) near x make finite differences invalid. Watch for points within h of a kink.
- In PyTorch: `torch.autograd.gradcheck` with double tensors.
**Follow-ups:**
- Why not h = 1e-12? → Cancellation error dominates (round-off ~ ε_mach/h).
- What if the check passes but training diverges? → The gradient is right; look at scale, LR and numerics instead.
**Trap:** Running gradcheck in float32 and accepting 1e-2 relative error as "close enough".
**Source:** https://cs231n.github.io/optimization-2/

## Optimization

### M-15. Newton's method converges in one step on a quadratic. Why don't we use it for deep nets, and what goes wrong besides cost?  `★★★` `why`
**Why it's asked:** It separates "it's expensive" from a real understanding of curvature.
**Strong answer:**
- Step: Δ = −H⁻¹g. Exact on quadratics; quadratic convergence near a minimum.
- Cost: O(d²) memory and O(d³) solve. At d = 10⁹ that is impossible. With mini-batches H is also noisy, and inverting a noisy H amplifies the noise.
- Saddles: Newton heads to *any* stationary point. Along a negative-curvature direction, −H⁻¹g points toward the saddle, so it is attracted to saddles, which dominate high-dimensional landscapes. GD is repelled by saddles.
- Fixes: damping/trust region (H + λI), saddle-free Newton (|H|), Gauss–Newton/Fisher (PSD), K-FAC and Shampoo (Kronecker-factored preconditioners). Shampoo-style methods won the 2024 AlgoPerf benchmark.
**Follow-ups:**
- GD convergence rate on a quadratic with condition number κ? → An error factor of (κ−1)/(κ+1) per step, so O(κ log 1/ε) iterations. Heavy-ball momentum gives O(√κ log 1/ε).
- How does Adam relate? → It is a diagonal, gradient-magnitude-based preconditioner, a crude stand-in for diag(H)^{1/2}.
**Trap:** Answering only "the Hessian is too big", without the saddle behaviour or noise.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html, https://distill.pub/2017/momentum/

### M-16. What is the largest stable learning rate for GD on a quadratic, and what is the "edge of stability"?  `★★★` `derive`
**Why it's asked:** It connects LR tuning to curvature. The topic gets a lot of research attention since 2021.
**Strong answer:**
- On f = ½xᵀHx, GD gives x ← (I − ηH)x. It converges iff |1 − ηλ_i| < 1 for all i, i.e. η < 2/λ_max.
- The optimal fixed η = 2/(λ_max + λ_min) gives a contraction of (κ−1)/(κ+1).
- Edge of stability (Cohen et al. 2021): in full-batch GD on real nets, sharpness λ_max rises during training until it hits ≈2/η, then hovers there. The loss keeps decreasing non-monotonically instead of diverging.
- Implication: the LR implicitly controls the sharpness of the solution. Large LR means flatter regions, which links to warmup, LR schedules and generalization.
**Follow-ups:**
- Does momentum change the threshold? → Yes. For heavy-ball with β the stability limit becomes η < 2(1 + β)/λ_max.
- How do you measure λ_max cheaply? → Power iteration on Hessian-vector products (see M-07).
**Trap:** Thinking that a loss that rises briefly always means "LR too high, diverging". At the edge of stability, oscillation is normal.
**Source:** https://arxiv.org/abs/2103.00065, https://distill.pub/2017/momentum/

### M-17. "f and g are convex, so f∘g and f·g are convex." True or false?  `★★☆` `trap`
**Why it's asked:** A convexity trap, and the setup for "why are neural nets non-convex".
**Strong answer:**
- Both are false in general. f(u) = u² and g(x) = x² − 1 are each convex, but (x² − 1)² is a double well, not convex.
- Composition rule: h(g(x)) is convex if h is convex *and non-decreasing* and g is convex (or h is convex and g is affine).
- Product: x and x² are both convex on ℝ, but x³ is not.
- What *is* preserved: non-negative sums, max of convex functions, composition with an affine map, and partial minimization over a convex set.
- Neural nets are non-convex by symmetry: permuting hidden units gives another minimizer, and the average of two distinct minimizers is generally not a minimizer.
**Follow-ups:**
- Is logistic regression's loss strictly convex? → Only if X has full column rank, or with L2. On separable data there is no finite minimizer.
- Is min of two convex functions convex? → No (e.g. min(x², (x − 2)²)).
**Trap:** Claiming that ReLU nets are convex "because ReLU is convex". The composition with learned, sign-indefinite weights breaks it.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html

### M-18. Use Lagrange multipliers to find the max-entropy distribution over K outcomes with a fixed expected "energy" Σp_i E_i = μ. What do you get?  `★★★` `derive`
**Why it's asked:** It derives softmax from first principles, using Lagrange multipliers beyond the SVM.
**Strong answer:**
- Maximize −Σp_i log p_i subject to Σp_i = 1 and Σp_i E_i = μ.
- L = −Σp log p + α(Σp − 1) − β(Σp E − μ). Setting ∂/∂p_i = 0 gives −log p_i − 1 + α − βE_i = 0, so p_i ∝ exp(−βE_i).
- That is the Gibbs/Boltzmann distribution, i.e. softmax over logits −βE_i, with β as an inverse temperature.
- With no energy constraint, the max-entropy distribution is uniform (entropy log K).
- General lesson: max entropy under moment constraints gives an exponential family.
**Follow-ups:**
- Max-entropy continuous distribution with fixed mean and variance? → The Gaussian.
- How does temperature appear in LLM sampling? → p ∝ exp(z/T). T → 0 gives argmax; T → ∞ gives uniform.
**Trap:** Forgetting the normalization constraint, or the sign on β, which yields an unnormalized or inverted answer.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html

### M-19. Why can Adam generalize worse than SGD, and why is "Adam + L2" not the same as AdamW?  `★★★` `why`
**Why it's asked:** A common senior question about optimizer folklore versus evidence.
**Strong answer:**
- Wilson et al. 2017: on over-parameterized problems, adaptive methods can converge to different (sometimes sharper, worse-generalizing) solutions than SGD. With SGD at a tuned LR, image classifiers often matched or beat Adam at test time.
- Mechanism: per-coordinate scaling changes the implicit bias. GD on least squares finds the min-ℓ2-norm solution; Adam does not.
- L2 in Adam: the term λw is added to g and then divided by √v. Weights with large historical gradients get *less* regularization. AdamW applies w ← w − ηλw separately, so decay is uniform (Loshchilov & Hutter).
- In practice, AdamW is the default for transformers, where SGD trains poorly (heterogeneous curvature across layers and embeddings). SGD+momentum is still competitive for CNNs.
**Follow-ups:**
- Does multiplying the loss by 10 change Adam's updates? → Essentially no: m/√v is scale-invariant (up to ε). For SGD it is effectively 10× the LR.
- Why do large-batch runs need LR warmup with Adam? → Early v estimates are tiny or noisy, giving huge effective steps.
**Trap:** "Adam is always better because it is adaptive", or "weight decay and L2 are identical", which holds only for plain SGD.
**Source:** https://arxiv.org/abs/1705.08292, https://arxiv.org/abs/1711.05101

### M-20. You train Lasso with plain SGD and none of the weights are exactly zero. Why?  `★★☆` `trap`
**Why it's asked:** It tests whether you know how sparsity actually arises algorithmically.
**Strong answer:**
- |w| is non-differentiable at 0. Subgradient SGD steps by ±ηλ, so weights oscillate around 0 (e.g. ±1e-4) and never land exactly on it.
- The proximal gradient method (ISTA) instead does a gradient step on the smooth part, then soft-thresholds: w ← sign(w)·max(|w| − ηλ, 0). This produces exact zeros.
- Coordinate descent (sklearn's Lasso) uses the same soft-threshold per coordinate.
- Truncated gradient / FTRL-proximal give exact zeros in online settings, e.g. ad CTR models.
**Follow-ups:**
- At what λ is every weight zero? → λ_max = ‖Xᵀy‖_∞/n (for the 1/(2n) loss scaling).
- Why does Elastic Net help with correlated features? → Lasso picks one of a correlated group arbitrarily; the L2 term makes the objective strictly convex and groups them.
**Trap:** Concluding that "L1 doesn't give sparsity in practice". It is the optimizer, not the penalty.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html, https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/

### M-21. You increase the batch size 8× to use more GPUs. What do you change, and what can go wrong?  `★★☆` `scenario`
**Why it's asked:** Optimization theory meets distributed-training practice.
**Strong answer:**
- Linear scaling rule (SGD): scale the LR by 8× and add warmup. Gradient noise variance ∝ 1/B, so the larger step keeps the noise scale η/B constant. This holds up to a "critical batch size".
- For Adam a square-root scaling (√8 ≈ 2.8×) is often closer. Tune it.
- Past the critical batch size you get diminishing returns: the same number of epochs gives worse loss, or you need more epochs.
- Generalization: Keskar et al. found large-batch SGD tends to reach sharper minima with a generalization gap. LR scaling and warmup mostly close it.
- Keep BatchNorm statistics in mind (per-GPU batch size) and the number of steps in LR schedules (fewer steps per epoch).
**Follow-ups:**
- What is the gradient noise scale? → Roughly tr(Σ)/‖g‖². It estimates the critical batch size.
- What changes for an LR schedule defined in epochs vs steps? → Fewer steps per epoch, so warmup measured in steps must be rescaled.
**Trap:** Keeping the LR fixed and concluding "large batch hurts accuracy".
**Source:** https://arxiv.org/abs/1609.04836, https://arxiv.org/abs/2201.00650

## Probability

### M-22. A rare disease affects 1 in 10,000. A test has 1% FPR and 1% FNR. You test positive. P(disease)? Now you test positive again on an independent test?  `★☆☆` `derive`
**Why it's asked:** Base-rate reasoning plus a follow-up chain. It appears in Chip Huyen's list and in many screens.
**Strong answer:**
- One test: 0.99·1e-4 / (0.99·1e-4 + 0.01·0.9999) ≈ 0.0098, under 1%.
- Odds form is fastest: posterior odds = prior odds × likelihood ratio. The prior odds are 1/9999; LR = 0.99/0.01 = 99.
- Two positives: odds = 99²/9999 = 9801/9999, so P ≈ 0.495.
- Three positives: P ≈ 0.99.
- ML mapping: a fraud model with 99% "accuracy" at 0.01% prevalence produces mostly false alarms. Precision is driven by prevalence.
**Follow-ups:**
- Are repeated tests on the same person really independent? → Rarely. Correlated errors (same biology, same lab) make the LR much smaller than 99².
- What FPR do you need for 50% precision after one test? → FPR ≈ 1e-4 × 0.99, i.e. about 1e-4.
**Trap:** Answering 99% (the prosecutor's fallacy, P(+|D) ≠ P(D|+)).
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html

### M-23. Two chip makers ship equal volume; A is defective 30% of the time, B 70%. You get two chips from the same unknown maker. The first works. P(second works)?  `★★☆` `trap`
**Why it's asked:** Conditional dependence through a latent variable, the core of Bayesian updating and of mixture models.
**Strong answer:**
- P(good) = 0.5·0.7 + 0.5·0.3 = 0.5 a priori.
- Posterior on the maker: P(A | good) = 0.35/0.5 = 0.7.
- P(second good | first good) = 0.7·0.7 + 0.3·0.3 = 0.58.
- The chips are conditionally independent given the maker, but marginally dependent. Observing one tells you about the latent maker.
- The same structure explains why examples from the same user, patient or vehicle are not i.i.d., which is why you need GroupKFold.
**Follow-ups:**
- After n working chips? → P(A | n good) = 0.7ⁿ/(0.7ⁿ + 0.3ⁿ), which goes to 1.
- What graphical model is this? → A naive Bayes / mixture: latent class → observations.
**Trap:** Answering 0.5 by treating the chips as independent.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html

### M-24. Someone has two children and at least one is a boy born on a Tuesday. P(two boys)?  `★★☆` `trap`
**Why it's asked:** A well-known conditioning trap that tests whether you can enumerate a sample space carefully.
**Strong answer:**
- "At least one boy": P(BB) = 1/3, not 1/2 (sample space {BB, BG, GB}).
- Add "born on Tuesday": 14 × 14 = 196 equally likely (sex, day) pairs. Pairs with at least one Tuesday-boy: 2·14 − 1 = 27. Of those, both-boy pairs: 2·7 − 1 = 13. So P = 13/27 ≈ 0.48.
- The more specific the identifying detail, the closer the answer gets to 1/2, because it nearly identifies *which* child.
- Lesson: the answer depends on how the information was generated (the sampling protocol), not just on what is true.
**Follow-ups:**
- If you meet one of the children at random and it's a boy? → 1/2, because a different observation process gives a different conditioning.
- ML analogue? → Selection bias: how a label was observed changes P(y | x).
**Trap:** Answering 1/2 to both, or 1/3 to both.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html

### M-25. Expected number of fair coin flips to see HH? To see HT? Why do they differ?  `★★☆` `derive`
**Why it's asked:** Markov-chain/conditional-expectation setup. A quant and AI-lab favourite.
**Strong answer:**
- HT: wait for H (expected 2 flips), then wait for T (expected 2), giving 4. A failure after H (another H) keeps you in the "have H" state.
- HH: let E₀ be the expected flips from scratch and E₁ the expected flips after one H. E₀ = 1 + ½E₁ + ½E₀ and E₁ = 1 + ½·0 + ½E₀. Solving gives E₀ = 6.
- They differ because of self-overlap: a failed HH (HT) sends you back to the start, a failed HT does not.
- General rule (fair coin): the expected time equals Σ 2^k over every k such that the length-k prefix equals the length-k suffix. HH gives 2 + 4 = 6; HT gives 4.
**Follow-ups:**
- HHH? → 2 + 4 + 8 = 14.
- With P(H) = p, HH? → (1 + p)/p².
**Trap:** "Both are 4, since each specific pair has probability 1/4."
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html, https://arxiv.org/abs/2201.00650

### M-26. Stream of unknown length; keep a uniform random sample of k items using O(k) memory. Prove it is uniform.  `★★☆` `code`
**Why it's asked:** Probability combined with coding. Asked at big tech for data pipelines and log sampling.
**Strong answer:**
- Reservoir sampling: keep the first k items. For item i > k, draw j uniformly from {1..i}; if j ≤ k, replace slot j.
- Proof: item i enters with probability k/i. At each later step t it survives with probability 1 − (k/t)(1/k) = (t − 1)/t.
- P(in final sample) = (k/i) · Π_{t=i+1}^{n} (t−1)/t = (k/i)(i/n) = k/n.
- Time O(n) and memory O(k). Algorithm L skips ahead geometrically, giving O(k log(n/k)) random draws.
**Follow-ups:**
- Weighted version? → Efraimidis–Spirakis: key = u^{1/w}, keep the top k keys.
- Distributed across shards? → Each shard keeps a reservoir plus its count, then merge by weighted sampling, or use random keys and a global top-k.
**Trap:** Replacing with a fixed probability k/n, which needs n to be known in advance.
**Source:** https://arxiv.org/abs/2201.00650

### M-27. You only have a biased coin with unknown p. Generate a fair bit. Expected flips?  `★★☆` `derive`
**Why it's asked:** A clean symmetry argument with an expected-cost follow-up.
**Strong answer:**
- Von Neumann: flip twice. HT gives 1, TH gives 0, HH/TT means repeat. P(HT) = P(TH) = p(1 − p), so the output is fair without knowing p.
- Success probability per round is 2p(1 − p). Expected rounds = 1/(2p(1 − p)), so expected flips = 1/(p(1 − p)). For p = 0.5 that is 4; for p = 0.9 it is ≈11.1.
- More efficient extractors (Elias/Peres) recycle the discarded pairs and approach the entropy bound of 1/H(p) flips per bit.
**Follow-ups:**
- Uniform over {1..7} from a fair 6-sided die? → Roll twice (36 outcomes), use 35 = 5·7, reject 1. Expected rolls = 2·36/35 ≈ 2.06.
- Why do the flips need to be independent? → The symmetry P(HT) = P(TH) needs i.i.d. flips.
**Trap:** Attempting to estimate p first. You can never estimate p exactly, so the output stays slightly biased.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html

### M-28. You draw a random number N of i.i.d. samples X_i (mean μ, variance σ²), with N independent of the X_i. Var(Σ_{i≤N} X_i)?  `★★★` `derive`
**Why it's asked:** Law of total variance, used e.g. for total claims or for the variance of total tokens per request.
**Strong answer:**
- Total expectation: E[S] = E[E[S|N]] = E[N]μ.
- Total variance: Var(S) = E[Var(S|N)] + Var(E[S|N]) = E[N]σ² + μ²Var(N).
- Example: Poisson N (mean λ) gives Var = λ(σ² + μ²) = λE[X²].
- Practical case: capacity planning for an LLM service. Requests/sec is random and tokens/request is random, so tail latency needs both terms. Ignoring Var(N) badly underestimates p99.
**Follow-ups:**
- E[X | X + Y = s] for i.i.d. X, Y? → s/2 by symmetry.
- Eve's law in words? → Total variance = within-group variance + between-group variance. This is the basis of ANOVA and of CUPED-style variance reduction.
**Trap:** Answering E[N]σ², which ignores the randomness in N.
**Source:** https://arxiv.org/abs/2201.00650

### M-29. Break a stick at two uniform random points. P(the pieces form a triangle)? Follow-up: E[max] of n uniforms?  `★★☆` `derive`
**Why it's asked:** Geometric probability, and how you handle an order-statistics follow-up.
**Strong answer:**
- A triangle needs every piece < ½. In the unit square of break points (x, y), the region where all pieces are under ½ is 1/4 of the area. P = 1/4.
- Order statistics: for U_1..U_n ~ U(0,1), P(max ≤ t) = tⁿ, so E[max] = n/(n + 1) and E[min] = 1/(n + 1).
- n = 2: E[max] = 2/3 and E[min] = 1/3. The expected pieces of a stick broken at n points all have length 1/(n + 1).
- Useful for: the maximum of noisy validation scores across many hyperparameter trials. The best score is biased upward, which is why you report on a held-out test set.
**Follow-ups:**
- Expected number of uniforms needed for their sum to exceed 1? → e ≈ 2.718.
- If you break one piece at random first, then break the larger piece? → The answer changes (to 2 ln 2 − 1 ≈ 0.386). The protocol matters.
**Trap:** Guessing 1/2 by intuition without setting up the area.
**Source:** https://arxiv.org/abs/2201.00650

### M-30. How many random draws until you have seen all n classes at least once? Why might an ML engineer care?  `★☆☆` `derive`
**Why it's asked:** Coupon collector, a quick expected-value derivation with an applied twist.
**Strong answer:**
- With i of n already seen, the wait for a new one is geometric with p = (n − i)/n.
- E[T] = Σ n/(n − i) = n·H_n ≈ n(ln n + 0.577). For n = 100 that is ≈519 draws; for n = 1000, ≈7,485.
- Applications: how many random samples until every class appears in a batch or a few-shot prompt, cache warm-up, and LSH buckets coverage.
- With imbalanced classes it is far worse: the rare class dominates the wait (~1/p_min).
**Follow-ups:**
- Variance? → ≈ π²n²/6, so the tail is heavy. Use stratified sampling instead of hoping.
- Birthday problem link? → The first collision comes after ≈√(πn/2) draws, e.g. ≈1.25√n. This bounds hash ID collisions.
**Trap:** Answering n draws.
**Source:** https://arxiv.org/abs/2201.00650

## Statistics & experimentation

### M-31. A test gives p = 0.03. A PM says "there's a 97% chance the feature works." Correct them with numbers.  `★★☆` `trap`
**Why it's asked:** The most frequent stats red flag in DS and Applied-ML loops.
**Strong answer:**
- The p-value is P(data this extreme | H₀), not P(H₀ | data). Under H₀ the p-value is Uniform(0, 1).
- What you want is the false discovery risk, which needs a prior. Suppose 10% of ideas truly work, power is 80% and α = 0.05. True positives = 0.08, false positives = 0.045, so ≈36% of "significant" wins are false.
- Small p does not mean a big effect: with n = 10⁷ users, a 0.01% lift can be significant and worthless. Report the effect size and a CI.
- A non-significant result is not evidence of no effect when the test is underpowered.
- ASA 2016 statement: a p-value alone is not a measure of evidence for a hypothesis.
**Follow-ups:**
- What is Type M (magnitude) error? → In underpowered tests, the significant estimates overstate the true effect, often by 2× or more (the winner's curse).
- Bayesian alternative? → Report a posterior P(lift > 0) and the expected loss, with an explicit prior.
**Trap:** Calling p the probability that the result is due to chance, or the probability that H₀ is true.
**Source:** https://huyenchip.com/ml-interviews-book/contents/5.2.2-stats.html, https://www.evanmiller.org/how-not-to-run-an-ab-test.html

### M-32. A team checks their A/B dashboard daily and stops as soon as p < 0.05. What is the real false-positive rate, and how do you fix it?  `★★☆` `scenario`
**Why it's asked:** Peeking is the #1 practical experimentation mistake.
**Strong answer:**
- Each look is another chance to cross the threshold, so the error compounds. With 5 equally spaced looks α ≈ 14%; with 10 looks ≈ 19%. With continuous monitoring and no limit, it goes toward 100% eventually.
- Fixes:
  - Fixed horizon: pre-register n (power analysis) and look once.
  - Group-sequential designs with alpha spending (O'Brien–Fleming spends very little α early).
  - Always-valid inference (mSPRT, confidence sequences), as used by Optimizely and Eppo-style platforms.
  - Bayesian decision rules, which still need a calibrated stopping policy.
- Also run full weekly cycles to avoid day-of-week and novelty bias.
**Follow-ups:**
- Is it OK to peek for *harm* (guardrails)? → Yes, if you use a pre-declared sequential boundary for stopping on regressions.
- Why does stopping early also inflate the effect size? → You stop at a random high point (regression to the mean).
**Trap:** "We only stop if it's significant on two consecutive days." That still inflates α.
**Source:** https://www.evanmiller.org/how-not-to-run-an-ab-test.html

### M-33. Your experiment tracks 20 metrics and one is significant at p = 0.04. Ship?  `★★☆` `trap`
**Why it's asked:** Multiple testing, and the choice between FWER and FDR.
**Strong answer:**
- P(at least 1 false positive across 20 independent null tests) = 1 − 0.95²⁰ ≈ 64%.
- Bonferroni: test each at α/m = 0.0025. It controls the family-wise error rate, but is conservative with correlated metrics.
- Benjamini–Hochberg: sort the p-values and find the largest i with p_(i) ≤ (i/m)·q. This controls the false discovery rate and is better for exploration-heavy dashboards.
- Best practice: one pre-registered primary metric (or an OEC), with secondary metrics and guardrails treated as diagnostics. Segments ("works on iOS in Brazil") count as more tests.
**Follow-ups:**
- Which control for 1000 feature-importance tests? → FDR (BH). FWER would find nothing.
- Holm vs Bonferroni? → Holm is a uniformly more powerful step-down procedure that still controls FWER.
**Trap:** Shipping based on one secondary metric, or post-hoc segment fishing.
**Source:** https://en.wikipedia.org/wiki/False_discovery_rate, https://huyenchip.com/ml-interviews-book/contents/5.2.2-stats.html

### M-34. Explain CUPED. Derive θ and the variance reduction. When does it break?  `★★★` `derive`
**Why it's asked:** A standard variance-reduction technique at Microsoft, Netflix, Booking and Meta. It tests both derivation and practical sense.
**Strong answer:**
- Use a pre-experiment covariate X (e.g. the same metric in the 2 weeks before). Y_cv = Y − θ(X − E[X]). The mean is unchanged because E[X − E[X]] = 0, and randomization makes X balanced across arms.
- Var(Y_cv) = Var(Y) − 2θCov(X, Y) + θ²Var(X). Minimizing gives θ = Cov(X, Y)/Var(X), the OLS slope.
- The variance becomes Var(Y)(1 − ρ²). With ρ = 0.7 that is a 51% reduction, i.e. ~half the users for the same power.
- Pitfalls: X must not be affected by the treatment (use pre-period only). New users have no history (impute and add an indicator). Estimate θ on pooled data across both arms.
- It is a special case of regression adjustment (ANCOVA). CUPAC uses an ML prediction as X.
**Follow-ups:**
- Why not use an in-experiment covariate? → If the treatment affects it, you bias the effect estimate (post-treatment control).
- Multiple covariates? → Regress on all of them. The reduction is 1 − R².
**Trap:** Calling CUPED "a different test statistic that changes the estimate". It reduces variance and leaves the estimand unchanged.
**Source:** https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf

### M-35. Treatment A has a lower success rate than B overall, yet A wins in every subgroup. How?  `★★☆` `trap`
**Why it's asked:** Simpson's paradox and confounding. It is the gateway to causal questions.
**Strong answer:**
- Kidney-stone data: A succeeds 81/87 (93%) on small stones and 192/263 (73%) on large ones; B succeeds 234/270 (87%) and 55/80 (69%). Overall A is 78% and B is 83%.
- A was given mostly to the harder cases (large stones). The mix differs, so the aggregate compares unlike groups.
- Which to trust depends on the causal graph. If stone size is a confounder (it affects both treatment and outcome), use the stratified answer. If the variable is a mediator, aggregate.
- In A/B tests: if traffic allocation changes mid-test (ramp 10% → 50%) while the baseline drifts by day, pooled results can flip. Analyse per period or use a fixed allocation.
**Follow-ups:**
- How can randomization prevent it? → It makes treatment independent of confounders, so subgroup mixes match in expectation.
- ML analogue? → A model metric improves overall but drops on every slice because the slice mix changed between eval sets.
**Trap:** "Always trust the aggregate (bigger n)" or "always trust the subgroups". The causal structure decides.
**Source:** https://en.wikipedia.org/wiki/Simpson%27s_paradox

### M-36. A 50/50 test has 50,000 users in control and 49,000 in treatment. Treatment wins big. What now?  `★★☆` `debug`
**Why it's asked:** Sample ratio mismatch (SRM) awareness is a strong experimentation-maturity signal.
**Strong answer:**
- Chi-square with an expected 49,500 per arm: 2·(500²/49,500) ≈ 10.1, df = 1, p ≈ 0.0015. That is an SRM, so the results are untrustworthy until it is explained.
- Typical causes: treatment crashes or loads slower so fewer users are logged, bot filtering that interacts with treatment, redirects, a broken assignment hash, or triggering conditions that differ between arms.
- Missing users are rarely random. If treatment loses its least-engaged users, the metrics are biased upward.
- Action: debug the logging and assignment pipeline, and do not ship. Microsoft reports SRMs in a non-trivial fraction of experiments.
**Follow-ups:**
- Can you just reweight? → No. You don't know *which* users went missing, so the bias remains.
- What other automatic checks? → An A/A test, a pre-period balance check, and guardrails (latency, crashes).
**Trap:** Saying "1,000 out of 100k is just noise". Do the test.
**Source:** https://www.exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf

### M-37. You randomize by user but measure CTR = clicks/pageviews, treating each pageview as a sample. What's wrong?  `★★★` `why`
**Why it's asked:** A unit-of-analysis mismatch. Many applied ML engineers get it wrong when evaluating ranking changes.
**Strong answer:**
- Pageviews from the same user are correlated, so a naive binomial variance on pageviews underestimates the true variance. False-positive rates can be several times α.
- The metric is a ratio of two user-level sums: R = ΣY_u/ΣX_u. Use the delta method:
  Var(R) ≈ (1/μ_X²)[Var(Ȳ) − 2(μ_Y/μ_X)Cov(Ȳ, X̄) + (μ_Y/μ_X)²Var(X̄)], computed on per-user aggregates.
- Alternative: a cluster bootstrap that resamples users, not pageviews.
- Rule: the analysis unit must match the randomization unit, or you must account for clustering.
**Follow-ups:**
- Same issue offline? → Yes. Computing a CI for AUC over per-frame predictions from 50 drives has the same problem; bootstrap by drive.
- Mean of per-user CTRs vs ratio of sums? → They are different estimands; mean-of-ratios weights light users equally. Pick deliberately.
**Trap:** Treating pageviews as i.i.d. Bernoulli trials.
**Source:** https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf, https://www.exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf

### M-38. Your experiment needs 4 weeks for an MDE of 2%. The PM wants 1% detectable in the same time. Feasible?  `★☆☆` `derive`
**Why it's asked:** Power scaling intuition, without reaching for a calculator.
**Strong answer:**
- n ∝ σ²/δ². Halving the MDE needs 4× the sample, so ~16 weeks at the same traffic.
- Levers other than time:
  - Variance reduction: CUPED (×(1 − ρ²)), winsorizing or capping heavy-tailed metrics, stratification.
  - More sensitive proxy metrics, if validated against the north-star metric.
  - Triggered analysis: only include users who actually hit the changed code path.
  - A larger allocation (a 50/50 split is the most efficient for two arms).
- Raising α also helps, but it is a policy decision, not a free lunch.
**Follow-ups:**
- Why does a heavy-tailed revenue metric hurt power? → It has a huge σ. Cap at p99 or use log-revenue (but then you test a different estimand).
- Why not run 3 arms? → Each pairwise comparison has less n, and you need a multiple-testing correction.
**Trap:** Saying "2× the data", i.e. linear scaling.
**Source:** https://www.evanmiller.org/how-not-to-run-an-ab-test.html, https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf

## Information theory

### M-39. Show numerically that KL is asymmetric, and explain which direction distillation or RLHF uses and why it matters.  `★★☆` `derive`
**Why it's asked:** The flashcard covers "mode-seeking vs mass-covering". This drills into numbers and modern use cases.
**Strong answer:**
- p = Bern(0.5), q = Bern(0.01):
  - KL(p‖q) = 0.5 ln(0.5/0.01) + 0.5 ln(0.5/0.99) ≈ 1.61 nats.
  - KL(q‖p) = 0.01 ln(0.02) + 0.99 ln(1.98) ≈ 0.64 nats.
- KL(p‖q) = ∞ if q(x) = 0 where p(x) > 0. Forward KL heavily punishes q for missing p's support.
- Classic distillation minimizes forward KL(teacher‖student) (equivalent to CE on soft labels), so the student covers all teacher modes. Some LLM distillation work uses reverse KL so a small student doesn't spread mass onto junk.
- The RLHF penalty is β·KL(π‖π_ref), a reverse KL estimated on policy samples. It keeps the policy inside the reference model's support.
**Follow-ups:**
- Symmetric, bounded alternative? → Jensen–Shannon divergence, bounded by ln 2.
- Estimating KL from samples of π only? → Use the average of log π − log π_ref. Per sample it can be negative; prefer the low-variance estimator (r − 1) − log r with r = π_ref/π, which is always ≥ 0.
**Trap:** Calling KL a "distance". It is not symmetric and fails the triangle inequality.
**Source:** https://arxiv.org/abs/2201.00650, https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html

### M-40. Your new 1000-class classifier starts training at loss 14.2. Anything wrong? What should it be?  `★☆☆` `debug`
**Why it's asked:** A fast sanity check. Karpathy-style debugging habits.
**Strong answer:**
- With near-uniform predictions at init, CE ≈ ln C = ln 1000 ≈ 6.91. Similarly ln 10 = 2.30, and for an LLM with a 50k vocab ≈ 10.8, or ≈ 11.8 for a 128k vocab.
- 14.2 means the initial logits are too large (confidently wrong). Usual causes: bad init scale, a missing 1/√d, final-layer weights not near zero, or labels out of range.
- Fix: zero or small-init the final layer and set its bias to log class priors for imbalanced data. Re-check that the loss starts at ≈ ln C.
- Next checks: overfit a single batch to ~0 loss, and verify that the loss decreases with the LR.
**Follow-ups:**
- Initial loss for binary classification with 1% positives and bias = log(0.01/0.99)? → The entropy of Bern(0.01) ≈ 0.056 nats, instead of 0.693.
- What does a perplexity of 20 mean? → The model is as uncertain as a uniform choice among 20 tokens (exp(CE)).
**Trap:** Ignoring the initial loss because "it goes down eventually". Bad init costs steps and stability.
**Source:** https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b, https://cs231n.github.io/optimization-2/

### M-41. Model A has perplexity 8.1 and model B 9.4 on the same text. B uses a different tokenizer. Is A better?  `★★☆` `trap`
**Why it's asked:** A common LLM-eval trap that comes up often in 2024–2026 interviews.
**Strong answer:**
- Not comparable. Perplexity is exp(average CE *per token*). If B's tokenizer makes fewer, longer tokens, each token carries more information, so per-token perplexity is naturally higher.
- Normalize to a tokenizer-independent unit: bits per byte (or per character) = total NLL in bits / number of UTF-8 bytes. For the same text, total NLL in nats/ln 2/bytes gives a fair comparison.
- Also check that both models were evaluated on the same documents, context length and stride, and without contamination.
- Lower perplexity doesn't guarantee better downstream task quality anyway (e.g. after RLHF, perplexity often gets worse).
**Follow-ups:**
- How do you convert? → BPB = (tokens × CE_nats)/(bytes × ln 2).
- Sliding-window vs chunked perplexity? → Sliding-window gives more context, hence lower PPL. Always report the protocol.
**Trap:** Comparing raw perplexity across vocabularies, or between base and chat models.
**Source:** https://arxiv.org/abs/2201.00650

### M-42. X is uniform on {−1, 0, 1} and Y = X². Compute the correlation and mutual information. Then: why is the InfoNCE MI estimate capped at log N?  `★★★` `derive`
**Why it's asked:** MI vs correlation, then a modern contrastive-learning drill-down.
**Strong answer:**
- Cov(X, Y) = E[X³] − E[X]E[X²] = 0, so the correlation is 0.
- I(X; Y) = H(Y) − H(Y|X) = H(Y) − 0. Y = 1 with probability 2/3 and 0 with probability 1/3, so H(Y) ≈ 0.918 bits > 0. The variables are dependent.
- MI = KL(p(x, y)‖p(x)p(y)). It detects any dependence and is invariant to invertible transforms of X or Y.
- InfoNCE with N candidates (1 positive and N − 1 negatives) gives I(X; Y) ≥ log N − L_InfoNCE. The loss is ≥ 0, so the bound can never exceed log N. With a batch of 256 it is at most ≈ 5.5 nats.
- That is one reason contrastive methods (CLIP, SimCLR) like huge batches or memory banks.
**Follow-ups:**
- Why is MI hard to estimate in high dimensions? → Density ratios are hard to learn, and high-MI estimates need exponentially many samples.
- Feature-selection use? → `mutual_info_classif` uses a kNN estimator and is noisy for continuous features.
**Trap:** "Correlation 0 means unrelated, so MI = 0."
**Source:** https://arxiv.org/abs/1807.03748, https://huyenchip.com/ml-interviews-book/contents/5.2.2-stats.html

## Rapid-fire (one-liners)
- Eigenvalues of a projection matrix? → Only 0 and 1. tr(P) = rank(P).
- Eigenvalues of an orthogonal matrix? → On the unit circle (|λ| = 1). Orthogonal maps preserve norms.
- Cost of A(Bx) vs (AB)x for n×n matrices? → O(n²) vs O(n³). Associativity matters.
- Why is ‖x‖₀ never used directly as a penalty? → It is non-convex and combinatorial (NP-hard). L1 is its convex surrogate.
- Gradient of log det(X)? → X⁻ᵀ.
- Gradient of ‖Ax − b‖₂ (not squared)? → Aᵀ(Ax − b)/‖Ax − b‖, undefined at 0.
- Jensen's inequality in one ML use? → log E[·] ≥ E[log ·] gives the ELBO in VAEs and EM.
- Is a PDF value allowed to exceed 1? → Yes. Only its integral must equal 1 (e.g. U(0, 0.1) has density 10).
- Expected rolls of a die until a 6? → 6 (geometric, 1/p).
- P(at least two share a birthday among 23 people)? → ≈50.7%.
- E[X | X + Y = s] for i.i.d. X, Y? → s/2.
- MLE of the variance: biased? → Yes. Divide by n−1 (Bessel) for unbiasedness. Bias is O(1/n).
- 95% CI for a proportion when p̂ = 0 out of n? → Rule of three: upper bound ≈ 3/n.
- Standard error of an AUC estimate with few positives? → Dominated by the positive count. 50 positives gives wide CIs; bootstrap.
- Novelty effect vs primacy effect? → Novelty: an early spike that fades. Primacy: early dip from change aversion. Both argue for longer tests or cohort analysis.
- Network effects in A/B (marketplaces, social)? → Interference violates SUTVA. Use cluster or switchback randomization.
- Why does label smoothing hurt distillation? → It erases the inter-class similarity information in the teacher's logits (Müller et al. 2019).
- Cross-entropy of a perfect model on hard labels? → 0, but the logits must go to ±∞. With L2 or label smoothing the optimum is finite.
- KL(p‖q) when supports differ? → Infinite if q misses p's support. Add smoothing or use JS.
- Entropy of a fair 8-sided die? → 3 bits.
- What does Fisher information equal for a log-likelihood? → E[∇log p ∇log pᵀ] = −E[∇² log p], under regularity conditions.
- Natural gradient in one line? → F⁻¹∇L: steepest descent measured in KL rather than Euclidean distance.

## Best sources for this topic
- https://huyenchip.com/ml-interviews-book/contents/5.2.1.2-questions.html — Chip Huyen's probability set, a realistic mix of Bayes and conditioning traps with difficulty tags.
- https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html — the derivations interviewers actually ask (logistic loss convexity, second-order methods).
- https://huyenchip.com/ml-interviews-book/contents/5.2.2-stats.html — CI and p-value misconception questions with hints.
- https://arxiv.org/abs/2201.00650 — Deep Learning Interviews (Kashani & Ivry): hundreds of fully solved math and probability problems.
- https://cs231n.github.io/optimization-2/ — the cleanest backprop / staged-computation notes for whiteboard derivations.
- https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf — Matrix Cookbook, for checking any matrix-calculus identity quickly.
- https://distill.pub/2017/momentum/ — interactive intuition for conditioning, step-size limits and momentum.
- https://www.evanmiller.org/how-not-to-run-an-ab-test.html — the classic explanation of peeking inflation.
- https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf — the original CUPED paper (Microsoft), the source for variance-reduction questions.
- https://www.exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf — the Microsoft SRM paper, with a taxonomy of SRM root causes.
- https://arxiv.org/abs/1705.08292 and https://arxiv.org/abs/1711.05101 — the two papers behind every "Adam vs SGD / AdamW" question.
- https://arxiv.org/abs/2103.00065 — Edge of Stability, for senior-level LR and curvature discussions.
