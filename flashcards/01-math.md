# Flashcards — 01 Math for AI
Answer out loud first, then check. Mark the ones you hesitate on in your gap log ([template](../templates/gap-log.md)).

**Q:** What is the SVD and how does it relate to the eigen-decomposition?
**A:** Any matrix A (m×n) = UΣVᵀ, with U and V orthogonal and Σ diagonal holding the non-negative singular values. The columns of V are eigenvectors of AᵀA, the columns of U are eigenvectors of AAᵀ, and σᵢ² are the eigenvalues of AᵀA. Unlike eigen-decomposition, the SVD exists for every matrix, including rectangular ones.

**Q:** How is PCA computed and what does it maximize?
**A:** Center X, then take the SVD X = UΣVᵀ (or the eigenvectors of the covariance XᵀX/(n−1)). The principal directions are the columns of V. Projecting onto the top-k columns maximizes retained variance, which is equivalent to minimizing squared reconstruction error. Explained variance ratio = σᵢ² / Σσⱼ².

**Q:** What does the rank of a matrix tell you?
**A:** The number of linearly independent rows or columns, which is the dimension of the column space. Rank-deficient means some features are linear combinations of others (multicollinearity), XᵀX is singular, and OLS has no unique solution, so you regularize.

**Q:** What is the condition number and why does it matter for training?
**A:** κ = σ_max/σ_min. A large κ means the problem is ill-conditioned: small input changes cause large output changes, and gradient descent zig-zags along the elongated loss valley and converges slowly. Fixes are feature scaling/normalization, preconditioning (Adam does this per parameter), and regularization.

**Q:** What is a positive (semi-)definite matrix? Give ML examples.
**A:** xᵀAx > 0 (or ≥ 0) for all x ≠ 0, so all eigenvalues are > 0 (or ≥ 0). Covariance matrices and kernel (Gram) matrices are PSD. A PSD Hessian everywhere means the function is convex.

**Q:** What are the gradient, Jacobian and Hessian?
**A:** The gradient ∇f is the vector of partial derivatives of a scalar f. The Jacobian J is the m×n matrix of partials of a vector-valued f: ℝⁿ→ℝᵐ. The Hessian H holds the second derivatives of a scalar f; its eigenvalues give the local curvature (convexity, saddle points).

**Q:** Gradient of ‖Xw − y‖² with respect to w, and the closed-form OLS solution?
**A:** ∇ = 2Xᵀ(Xw − y). Setting it to 0 gives w = (XᵀX)⁻¹Xᵀy (the normal equations). Ridge adds λI: w = (XᵀX + λI)⁻¹Xᵀy, which is always invertible for λ > 0.

**Q:** Derivative of the sigmoid, and the gradient of logistic (binary cross-entropy) loss?
**A:** σ'(z) = σ(z)(1 − σ(z)). For BCE with p = σ(Xw), ∇w = Xᵀ(p − y)/n. It has the same "prediction minus target" form as linear regression.

**Q:** Gradient of softmax + cross-entropy with respect to the logits?
**A:** ∂L/∂z = softmax(z) − y_onehot. That is why the two are fused in frameworks: it is simple and numerically stable (log-sum-exp trick, subtract max(z)).

**Q:** What makes an optimization problem convex, and why do we care?
**A:** The objective is convex (f(θx+(1−θ)y) ≤ θf(x)+(1−θ)f(y)) and the feasible set is convex. Then any local minimum is global. Linear/logistic regression, SVMs and Lasso are convex; neural networks are not.

**Q:** Compare SGD, Momentum, RMSProp and Adam.
**A:** SGD: θ −= η·g. Momentum keeps an exponential moving average of gradients, which damps oscillations. RMSProp scales the step by 1/√(EMA of g²), giving per-parameter learning rates. Adam combines momentum (m) and RMSProp (v) with bias correction. AdamW decouples weight decay from the adaptive update, and is the default for transformers.

**Q:** Why use learning-rate warmup and cosine decay?
**A:** Early on, Adam's second-moment estimates are noisy and the weights are random, so large steps destabilize training (especially transformers and large batches). Warmup ramps the LR up linearly. Cosine decay then anneals smoothly toward a small LR for fine convergence.

**Q:** What are Lagrange multipliers and the KKT conditions? Where do they appear in ML?
**A:** For min f(x) s.t. g(x) ≤ 0, h(x) = 0, form L = f + λg + νh. KKT conditions: stationarity, primal feasibility, dual feasibility (λ ≥ 0), and complementary slackness (λg = 0). In SVMs, the dual gives support vectors (λ > 0) and enables the kernel trick.

**Q:** State Bayes' theorem and name its parts.
**A:** P(θ|D) = P(D|θ)P(θ)/P(D): posterior = likelihood × prior / evidence. P(D) = ∫P(D|θ)P(θ)dθ is usually intractable, which motivates MCMC and variational inference.

**Q:** MLE vs MAP, and how do they relate to regularization?
**A:** MLE: argmax P(D|θ). MAP: argmax P(D|θ)P(θ). A Gaussian prior on the weights turns MAP into L2 (ridge); a Laplace prior gives L1 (lasso). With infinite data MAP converges to MLE.

**Q:** Entropy, cross-entropy and KL divergence — how are they related?
**A:** H(p) = −Σp log p. H(p,q) = −Σp log q. KL(p‖q) = H(p,q) − H(p) ≥ 0 and is asymmetric. Minimizing cross-entropy against fixed labels is therefore the same as minimizing KL, which is the same as MLE.

**Q:** Forward vs reverse KL — which one is mode-seeking?
**A:** Reverse KL(q‖p), used in variational inference, is mode-seeking: q avoids placing mass where p ≈ 0. Forward KL(p‖q), used by MLE, is mass-covering: q spreads to cover all modes of p.

**Q:** Expectation and variance of Bernoulli, Binomial, Poisson, Uniform(a,b) and Exponential(λ)?
**A:** Bernoulli(p): p, p(1−p). Binomial(n,p): np, np(1−p). Poisson(λ): λ, λ. Uniform(a,b): (a+b)/2, (b−a)²/12. Exponential(λ): 1/λ, 1/λ².

**Q:** What does the Central Limit Theorem say and why does it matter?
**A:** The mean of n i.i.d. samples with finite variance σ² is approximately N(μ, σ²/n) for large n, whatever the underlying distribution. It justifies z/t confidence intervals and A/B testing on means and proportions. Standard error = σ/√n.

**Q:** Interpret a 95% confidence interval correctly.
**A:** If you repeated the sampling procedure many times, 95% of the intervals constructed this way would contain the true parameter. It is not a 95% probability that this particular interval contains it; that is the Bayesian credible interval.

**Q:** What is a p-value, and what are Type I/II errors and power?
**A:** The p-value is P(a result at least this extreme | H₀ true). Type I error = false positive (rate α); Type II = false negative (rate β); power = 1 − β. Power increases with sample size, effect size and α.

**Q:** How do you size and analyze an A/B test?
**A:** Pick a primary metric, the minimum detectable effect, α (0.05) and power (0.8), then compute n per arm, roughly n ≈ 16σ²/δ² for those values. Randomize by user, run full weekly cycles, and check sample-ratio mismatch. Use a two-sample t-test or z-test for proportions (or bootstrap). Correct for multiple comparisons and avoid peeking (or use sequential testing).

**Q:** What is the bootstrap?
**A:** Resample the data with replacement B times and recompute the statistic each time. The empirical distribution of those estimates gives a standard error or a percentile CI without distributional assumptions. It is also the basis of bagging.

**Q:** Covariance vs correlation, and what does zero correlation imply?
**A:** Cov(X,Y) = E[(X−μx)(Y−μy)]. Correlation = Cov/(σxσy) ∈ [−1, 1] and measures linear dependence only. Zero correlation does not imply independence (e.g. Y = X² with X symmetric), except for jointly Gaussian variables.

**Q:** Multivariate Gaussian: what do the covariance's eigenvectors and eigenvalues mean?
**A:** The eigenvectors are the axes of the density ellipsoid and the eigenvalues are the variances along those axes. Mahalanobis distance (x−μ)ᵀΣ⁻¹(x−μ) measures distance in these whitened coordinates. PCA aligns with these axes.
