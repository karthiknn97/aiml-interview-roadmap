# Interview Gems — Classical ML & Tabular
> How interviewers probe this topic
> - **What they test:** whether you understand *why* models and metrics behave as they do (boosting internals, double descent, calibration) and whether you can spot leakage and evaluation bugs before they reach production.
> - **Typical rounds:** ML-breadth screen, ML-depth onsite ("derive XGBoost's split gain"), applied/product case ("offline AUC up, online CTR down"), take-home on tabular data (graded mostly on validation hygiene).
> - **How they drill:** a scenario with a suspiciously good number. They watch whether you hunt for leakage, check the split, and question the metric before tuning.
> - **Red flags:** SMOTE before the split; random K-fold on temporal or grouped data; "SHAP says X causes Y"; picking 0.5 as the threshold; target encoding computed in-sample; quoting ROC-AUC alone at 1:10,000 imbalance.

## Bias–variance & double descent

### C-01. Test error rises, then falls again as you keep adding parameters past the point where training error hits zero. Explain double descent.  `★★★` `why`
**Why it's asked:** The textbook U-curve is incomplete. Senior candidates should reconcile it with over-parameterized models.
**Strong answer:**
- The peak sits at the *interpolation threshold* (number of parameters p ≈ number of samples n). There, exactly one solution fits the data, and it is forced through the noise.
- In linear regression, near p = n the smallest singular value of X → 0, so ‖w‖ and the variance blow up (the min-norm solution has ‖w‖ ∝ 1/σ_min).
- For p ≫ n, many interpolating solutions exist. GD or the pseudo-inverse picks the *minimum-norm* one, which is smooth, and test error falls again (Belkin et al. 2019).
- Nakkiran et al. 2019 show model-wise, epoch-wise and sample-wise versions. Near the threshold, *more data can hurt*.
- Tuned regularization (ridge, early stopping) largely removes the peak.
**Follow-ups:**
- Does this kill the bias–variance trade-off? → No. The decomposition still holds; "model size" is just a poor proxy for effective complexity, which here is the norm.
- Do GBDTs show it? → Rarely in practice, because shrinkage and early stopping keep you far from interpolation.
**Trap:** "Bigger models always overfit more", or "double descent means regularization is unnecessary".
**Source:** https://arxiv.org/abs/1812.11118, https://arxiv.org/abs/1912.02292

### C-02. Can adding more trees to a random forest overfit? Can adding more trees to gradient boosting? Quantify.  `★★☆` `trap`
**Why it's asked:** Contrasts variance reduction (bagging) with sequential bias reduction (boosting).
**Strong answer:**
- For a random forest with B trees, each with variance σ² and pairwise correlation ρ: Var = ρσ² + (1 − ρ)σ²/B. More trees only shrink the second term, so test error plateaus and does not rise.
- RF can still overfit through *deep, correlated trees* (high ρ). Reduce ρ with `max_features` and limit the leaf size.
- In boosting, each tree fits residuals. With enough rounds it eventually fits the noise, so validation loss turns up. Use early stopping. Smaller η needs more trees but generalizes better.
- The rule of thumb is roughly η × n_trees ≈ constant for similar fit; lower η plus early stopping almost always wins.
**Follow-ups:**
- Why does bagging barely help linear regression? → OLS is low-variance and stable. Bagging helps *unstable* learners such as deep trees.
- What fraction of rows is out-of-bag? → (1 − 1/n)ⁿ → 1/e ≈ 36.8%, which gives a free validation estimate.
**Trap:** "Both overfit with more trees", or "neither does".
**Source:** https://hastie.su.domains/ElemStatLearn/, https://xgboost.readthedocs.io/en/stable/tutorials/model.html

### C-03. Validation loss is consistently *lower* than training loss. List causes, ranked.  `★★☆` `debug`
**Why it's asked:** A quick debugging reflex check.
**Strong answer:**
- Regularization that is active only in training (dropout, augmentation, label smoothing) inflates train loss.
- Timing: train loss is averaged over the epoch while the weights were changing; val is measured at the end, about half an epoch later.
- Leakage or duplicates: val rows near-duplicate train rows, or val is "easier" (a different distribution or cleaner labels).
- A tiny validation set gives a noisy estimate. Check the CI.
- Weighted loss in training (class weights) but unweighted in val.
**Follow-ups:**
- How do you confirm the timing cause? → Re-evaluate train loss in eval mode at the end of the epoch.
- When is it alarming? → When the gap is large and val also beats a clean held-out test. Suspect leakage.
**Trap:** Celebrating "great generalization".
**Source:** https://raw.githubusercontent.com/alexeygrigorev/data-science-interviews/master/theory.md

## Regularization subtleties

### C-04. You duplicate a feature column (x, x). What happens to ridge and lasso coefficients?  `★★☆` `trap`
**Why it's asked:** Probes the penalty geometry beyond "diamond vs circle".
**Strong answer:**
- Ridge: by symmetry the two copies get equal weights a = b = s/2. The penalty λ(a² + b²) = λs²/2 is *half* of what a single copy would pay. Duplicated features are effectively less regularized, so ridge "votes" for redundant groups.
- Lasso: the penalty λ(|a| + |b|) = λ|s| for any same-sign split, so the solution is not unique. Solvers pick an arbitrary split, often all on one copy.
- Elastic Net: the L2 part makes the objective strictly convex, giving equal split again (the grouping effect).
- Lesson: coefficients are not importances once features are correlated.
**Follow-ups:**
- Lasso selects feature A on one bootstrap and B on another. What should you do? → Stability selection (fraction of bootstraps selected), Elastic Net, or group lasso on known groups.
- Does duplication matter for trees? → It splits the importance between the copies, but prediction is mostly unaffected.
**Trap:** "Ridge puts all the weight on one copy", or "Lasso keeps both".
**Source:** https://hastie.su.domains/ElemStatLearn/, https://raw.githubusercontent.com/alexeygrigorev/data-science-interviews/master/theory.md

### C-05. Do you need to standardize features before Lasso/Ridge? Before a GBDT? Why exactly?  `★☆☆` `why`
**Why it's asked:** Many candidates say "always scale" without the mechanism.
**Strong answer:**
- Penalized linear models: yes. The penalty λΣ|w_j| is not scale-invariant. If you express distance in mm instead of km, its coefficient becomes 10⁶× smaller and nearly unpenalized. Which features survive depends on the units.
- Don't penalize the intercept. Fit the scaler inside the CV pipeline.
- For one-hot dummies, either leave them unscaled (a common choice) or scale them; it changes the effective penalty per category. Be consistent.
- GBDT and RF: no. Splits are invariant to monotone transforms, though histogram binning can be affected by extreme outliers.
- k-NN, SVM-RBF, PCA, k-means and NN optimizers: yes, because distances and conditioning depend on scale.
**Follow-ups:**
- Does unscaled data change the OLS (no-penalty) prediction? → No, only coefficient magnitudes. It can still slow down iterative solvers (conditioning).
- Log-transforming skewed features for trees? → Doesn't change splits. It can help linear models and NNs.
**Trap:** "Scaling improves tree accuracy."
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html

### C-06. You fit sklearn `LogisticRegression()` and report its coefficients and p-values to a stakeholder. What's wrong?  `★★☆` `trap`
**Why it's asked:** A practical trap with library defaults.
**Strong answer:**
- sklearn's LogisticRegression applies an *L2 penalty with C = 1.0 by default*. The coefficients are shrunk MAP estimates, not the MLE, and sklearn gives no standard errors.
- Shrinkage strength depends on n and on feature scale, so the coefficients are not comparable across features or datasets.
- For inference, use an unpenalized fit (statsmodels / `penalty=None`), check collinearity (VIF), and report CIs. Watch for separation: with perfectly separable data, unpenalized coefficients diverge.
- Even then, coefficients are associations conditional on the other features, not causal effects.
**Follow-ups:**
- What does C mean? → The inverse regularization strength (C = 1/λ). Larger C means a weaker penalty.
- How do you interpret a coefficient? → +1 unit in x_j multiplies the odds by e^{w_j}, holding the other features fixed.
**Trap:** Treating sklearn coefficients as unbiased MLE effect sizes.
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html

## Trees & boosting internals

### C-07. Derive XGBoost's optimal leaf weight and split gain.  `★★★` `derive`
**Why it's asked:** The canonical boosting-depth question. It reveals whether "second-order" is understood or memorized.
**Strong answer:**
- Second-order Taylor expansion of the loss around the current prediction: obj ≈ Σ[g_i f(x_i) + ½h_i f(x_i)²] + γT + ½λΣw_j², with g = ∂l/∂ŷ and h = ∂²l/∂ŷ².
- Group by leaf (G_j = Σg, H_j = Σh): obj = Σ_j[G_j w_j + ½(H_j + λ)w_j²] + γT. So w_j* = −G_j/(H_j + λ), and obj* = −½Σ G_j²/(H_j + λ) + γT.
- Gain = ½[G_L²/(H_L + λ) + G_R²/(H_R + λ) − (G_L + G_R)²/(H_L + H_R + λ)] − γ. Split only if the gain is > 0. γ acts as pre-pruning.
- For log-loss: g = p − y, h = p(1 − p). For MSE: g = ŷ − y, h = 1, which reduces to ordinary residual fitting.
**Follow-ups:**
- Why does the second-order step help? → It is a Newton step per leaf, giving better step sizes and natural support for any twice-differentiable custom loss.
- What if h ≤ 0 (a non-convex custom loss)? → The weights are ill-defined. Clip h to a small positive value.
**Trap:** Saying XGBoost "fits residuals" without the hessian weighting. That is only true for MSE.
**Source:** https://xgboost.readthedocs.io/en/stable/tutorials/model.html

### C-08. With `objective=binary:logistic` and 0.5% positives, XGBoost suddenly stops splitting deep nodes. You suspect `min_child_weight`. Why?  `★★★` `debug`
**Why it's asked:** It connects hessians to a real hyperparameter. Strong candidates know min_child_weight is not a row count.
**Strong answer:**
- `min_child_weight` is the minimum *sum of hessians* in a child, not the number of samples.
- For log-loss, h = p(1 − p). In confident regions (p ≈ 0.005) each row contributes ≈0.005, so the default of 1 needs ~200 rows per leaf. Rare-class pockets get blocked.
- For MSE, h = 1, so it does equal the sample count.
- Fixes: lower min_child_weight (e.g. 0.1), use `scale_pos_weight` (which multiplies the positives' g and h), or set `max_delta_step` (1–10), which XGBoost recommends for extreme imbalance in logistic regression.
**Follow-ups:**
- What does scale_pos_weight do to probabilities? → It shifts the model's prior, so outputs become miscalibrated. Recalibrate if you need probabilities.
- LightGBM equivalent? → `min_sum_hessian_in_leaf` (also `min_data_in_leaf` for the row count).
**Trap:** Treating min_child_weight like min_samples_leaf for every objective.
**Source:** https://xgboost.readthedocs.io/en/stable/parameter.html, https://xgboost.readthedocs.io/en/stable/tutorials/model.html

### C-09. Explain LightGBM's GOSS and leaf-wise growth. When does each hurt you?  `★★☆` `why`
**Why it's asked:** It goes beyond the flashcard's name-dropping: the mechanism and failure modes.
**Strong answer:**
- GOSS: keep the top a% of rows by |gradient| (badly fit), randomly sample b% of the rest, and up-weight the sampled small-gradient rows by (1 − a)/b so the information-gain estimate stays approximately unbiased. Defaults are around a = 0.2, b = 0.1.
- It hurts when small-gradient rows still matter (e.g. calibration-sensitive tasks) or when gradient magnitude is a poor proxy (outliers dominate the "large" set).
- Leaf-wise (best-first) growth splits the leaf with the largest loss reduction. For a fixed number of leaves it reaches lower loss than level-wise, but it builds deep, unbalanced trees that overfit small data.
- Control it with `num_leaves` (keep it < 2^max_depth), `min_data_in_leaf`, and `max_depth`.
- Other speed tricks: histogram binning (max_bin 255) and Exclusive Feature Bundling for sparse, mutually exclusive features.
**Follow-ups:**
- How does LightGBM split categoricals natively? → Sort the categories by Σg/Σh, then find the best split on that order in O(k log k), instead of 2^{k−1} − 1 partitions.
- Why can native categorical splits overfit? → With high cardinality and few rows per category, the sort is noisy. Use `min_data_per_group` and `cat_smooth`.
**Trap:** "Leaf-wise is strictly better." It is better per leaf, but riskier on small datasets.
**Source:** https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html, https://lightgbm.readthedocs.io/en/latest/Features.html

### C-10. What is "prediction shift" in gradient boosting and how do CatBoost's ordered target statistics and ordered boosting fix it?  `★★★` `why`
**Why it's asked:** A deep boosting question about target leakage inside the algorithm itself.
**Strong answer:**
- Standard GBDT computes the gradients for row i using a model that was trained on row i. The residuals are biased (too small) compared with unseen rows. This is a subtle target leakage that shifts the predictions.
- The same problem with naive target encoding: the category mean includes row i's own label.
- Ordered target statistics: draw a random permutation. Encode row i using only the rows *before* it: (Σ_{j<i, same cat} y_j + a·prior)/(count_{j<i} + a). Use several permutations to reduce variance.
- Ordered boosting: keep models trained on prefixes so that each row's residual comes from a model that never saw it.
- CatBoost also uses oblivious (symmetric) trees: the same split at every node of a level. This regularizes and gives very fast, branch-free inference.
**Follow-ups:**
- Downside of ordered TS? → The earliest rows in a permutation get noisy encodings, and training costs more.
- Why does CatBoost often win out of the box on categorical-heavy data? → It has leakage-safe encodings plus automatic feature combinations (CTR features on category pairs).
**Trap:** "CatBoost just one-hot encodes" or "it's just target encoding".
**Source:** https://arxiv.org/abs/1706.09516, https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic

### C-11. Your GBDT price model under-predicts badly on 2026 data, even though prices rose smoothly through 2020–2025. Why?  `★★☆` `trap`
**Why it's asked:** Tree models cannot extrapolate. This bites in forecasting, pricing and sensor drift.
**Strong answer:**
- Trees are piecewise constant. Predictions are averages of training targets in a leaf, so they are bounded by the training target range, and a time feature beyond the max just falls into the last leaf.
- Fixes:
  - Model a stationary target (returns, differences, the ratio to a baseline or last value), then add back the trend.
  - Fit a linear trend or GLM first, then boost on the residuals.
  - LightGBM `linear_tree=True` (linear models in the leaves).
  - Use an NN or linear model for the extrapolating component.
- Also check covariate shift: adversarial validation between train and the new period.
**Follow-ups:**
- Do random forests extrapolate? → No, for the same reason, with even smoother plateaus.
- Can monotone constraints help? → They enforce direction within range, not extrapolation beyond it.
**Trap:** "Add more trees or deeper trees."
**Source:** https://xgboost.readthedocs.io/en/stable/tutorials/model.html, https://arxiv.org/abs/2207.08815

### C-12. A column of random noise (or a row ID) appears in your RF's top-5 feature importances. Explain, and give a better method.  `★★☆` `debug`
**Why it's asked:** It tests whether you know that MDI is biased and how to validate importance properly.
**Strong answer:**
- Impurity-based importance (MDI) is computed on *training* data, and it favors high-cardinality or continuous features, which offer many split points that can fit noise.
- Use permutation importance on *held-out* data: the drop in score when a column is shuffled. A noise column should then score ≈ 0. Repeat the shuffles for a CI.
- Add a random "probe" column. Any feature scoring below it is unimportant.
- Correlated features: permuting one leaves its twin, so both look unimportant. Group-permute clusters of correlated features, or use drop-column importance (costs a refit).
- Permutation also creates unrealistic rows (e.g. age 5, has mortgage).
**Follow-ups:**
- Why is a row ID dangerous beyond importance? → If it correlates with time or the label (sorted data), it is leakage.
- SHAP vs permutation importance? → SHAP shows contribution to predictions. Permutation shows contribution to *performance*. A feature can drive predictions yet not help the score.
**Trap:** Dropping or keeping features based on `feature_importances_` alone.
**Source:** https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html

## Evaluation traps

### C-13. A fraud model has ROC-AUC 0.98 at 1:10,000 prevalence, yet the ops team says alerts are useless. Reconcile.  `★★☆` `scenario`
**Why it's asked:** It turns the flashcard's "PR-AUC is better under imbalance" into numbers.
**Strong answer:**
- With 10M transactions there are 1,000 frauds and ≈10M legit ones. At TPR 80% and FPR 1% you get 800 TP and ≈100,000 FP, so precision ≈ 0.8%.
- ROC normalizes FPR by the huge negative count, so a 1% FPR looks small. Analysts experience *precision* and *alert volume*.
- Report PR-AUC (baseline = prevalence = 0.0001), precision@k for k = daily review capacity, or recall at a fixed precision.
- The operating point matters more than area: choose the threshold from analyst capacity and the cost per case.
**Follow-ups:**
- What does ROC-AUC = 0.98 mean exactly? → P(score of a random fraud > score of a random legit) = 0.98.
- How do you compare models across datasets with different prevalence? → ROC is prevalence-invariant (useful there). PR is not, so normalize or report the prevalence.
**Trap:** "AUC 0.98 means 98% accuracy", or that the model is ready.
**Source:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432

### C-14. Offline AUC improved by +1%, but online CTR dropped after launch. Give a structured diagnosis.  `★★★` `debug`
**Why it's asked:** One of the most frequently reported applied-ML interview scenarios (ads, recsys, search).
**Strong answer:**
- **Metric mismatch:** global AUC pools all users and queries. Serving ranks items *within* a request. Use group AUC (GAUC) or NDCG per query. A model can improve global AUC by learning user-level propensity without better within-user ranking.
- **Calibration:** if downstream systems use the probability (auction bid = pCTR × bid, or thresholds), a better-ranked but miscalibrated model changes the allocation. Check normalized entropy and the calibration ratio.
- **Train/serve skew:** features computed differently online (staleness, defaults for missing values, timezone). Log online features and replay them offline.
- **Leakage:** the offline gain came from a feature unavailable at serving time.
- **Feedback loop / position bias:** training on logged data from the old model; the new model's items were never exposed.
- **Experiment validity:** SRM, novelty effect, an underpowered test.
**Follow-ups:**
- How do you catch this before launch? → Shadow traffic with online feature logs, offline replay, interleaving tests, and per-slice metrics.
- Which offline metric correlates better? → Per-query NDCG on the same candidate set, plus calibration and normalized entropy (Facebook's ads paper).
**Trap:** "Retrain with more data", or "the A/B test must be wrong", without checking skew and metric alignment.
**Source:** https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/, https://eugeneyan.com/writing/system-design-for-discovery

### C-15. A missed defect costs €500 and a false alarm costs €5. Your model is calibrated. Which threshold, and why not 0.5?  `★★☆` `derive`
**Why it's asked:** Decision theory versus defaults.
**Strong answer:**
- Flag when the expected cost of not flagging exceeds the cost of flagging: p·C_FN > (1 − p)·C_FP, i.e. p > C_FP/(C_FP + C_FN) = 5/505 ≈ 0.0099.
- This assumes calibrated probabilities, with correct predictions costing 0 (Elkan 2001).
- 0.5 is optimal only for symmetric costs *and* calibrated scores.
- If there is a capacity limit (only 200 reviews/day), the threshold is the 200th highest score instead.
- If the scores aren't calibrated, either calibrate first or choose the threshold on validation by directly minimizing expected cost.
**Follow-ups:**
- What if the training prevalence differs from deployment? → Correct the prior: rescale the odds by (π_deploy/(1 − π_deploy))/(π_train/(1 − π_train)).
- How should the threshold be chosen to avoid overfitting? → On a validation fold separate from the test set. Report the CI of cost at that threshold.
**Trap:** Tuning the threshold to maximize F1 when the business has explicit asymmetric costs.
**Source:** https://cseweb.ucsd.edu/~elkan/rescale.pdf

### C-16. You downsampled negatives to 10% to train a CTR model. The predicted CTR is 8× too high in production. Fix it exactly.  `★★☆` `derive`
**Why it's asked:** A standard production fix from large ad systems.
**Strong answer:**
- Downsampling negatives with rate w inflates the odds by 1/w. The model learns p_s with odds_s = odds_true / w.
- Recalibrate: q = p_s/(p_s + (1 − p_s)/w). With w = 0.1 and p_s = 0.5, q = 0.5/(0.5 + 5) ≈ 0.091.
- Equivalently, add log(w) to the logit (a bias correction).
- Ranking (AUC) is unchanged, because the transform is monotone. Only calibration was broken.
- Alternative: keep sample weights 1/w on the negatives during training (slower, more variance).
**Follow-ups:**
- Same fix for SMOTE / random oversampling? → Similar prior correction for oversampling. SMOTE adds synthetic-point distortion, so recalibrate with isotonic or Platt regression on untouched validation data.
- How do you monitor calibration online? → Track the ratio of mean predicted CTR to observed CTR (should be ≈1), per slice.
**Trap:** Saying "AUC is fine so the model is fine". Bidding and auction systems consume the raw probability.
**Source:** https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/

### C-17. Model A has ECE = 0.00 and model B has ECE = 0.03. Is A better?  `★★☆` `trap`
**Why it's asked:** Calibration metrics are easy to misread.
**Strong answer:**
- Not necessarily. A model that always predicts the base rate has perfect calibration (ECE ≈ 0) and zero discrimination.
- Use a proper scoring rule. The Brier score decomposes into reliability − resolution + uncertainty. Log-loss captures both calibration and sharpness.
- ECE depends on the binning (equal-width vs equal-mass bins, number of bins) and is biased for small n. Report reliability diagrams with CIs, or adaptive/debiased ECE.
- Calibration is per-slice: a model can be calibrated overall but over-confident for rare segments.
- Modern NNs are often over-confident; temperature scaling (one parameter) usually fixes them (Guo et al. 2017).
**Follow-ups:**
- Platt vs isotonic? → Platt is parametric (sigmoid) and good for little data. Isotonic is non-parametric, needs roughly 1k+ calibration samples, and can overfit.
- Does calibration change AUC? → Platt and temperature are strictly monotone, so no. Isotonic is non-decreasing and creates ties, so AUC can change slightly.
**Trap:** Optimizing ECE alone.
**Source:** https://arxiv.org/abs/1706.04599, https://scikit-learn.org/stable/modules/calibration.html

### C-18. You selected the top 100 of 10,000 features by correlation with the label, then ran 5-fold CV and got 97% accuracy. The labels turn out to be random. What happened?  `★★☆` `trap`
**Why it's asked:** The "wrong way to do cross-validation" from ESL §7.10.2. It is still extremely common.
**Strong answer:**
- Feature selection used *all* labels, including the future validation folds. With 10k noise features, some correlate with the labels by chance, and CV then "confirms" them.
- ESL's simulation (N = 50, p = 5000 noise features) gives about 3% CV error when the true error is 50%.
- Fix: every supervised step (selection, target encoding, imputation fitted on labels, SMOTE, hyperparameter search) must happen *inside* each training fold, e.g. an sklearn `Pipeline`.
- Unsupervised steps fitted on all X (e.g. PCA, scaling) leak less, but are still best kept inside the fold.
**Follow-ups:**
- Your CV score after tuning 500 configs: is it unbiased? → No; choosing the max is optimistic. Use nested CV or a final untouched test set.
- How big is the optimism? → It grows with the number of configs and with noise; the max of k noisy estimates rises by roughly σ·√(2 ln k).
**Trap:** "CV protects against overfitting automatically."
**Source:** https://hastie.su.domains/ElemStatLearn/

### C-19. Automotive: you split camera frames randomly 80/20 and get 0.92 mAP; the field team sees 0.71. Why, and how should you split?  `★★☆` `scenario`
**Why it's asked:** Group leakage in sequential and sensor data. Highly relevant for AV/perception roles.
**Strong answer:**
- Consecutive frames at 10–30 Hz are near-duplicates. A random split puts frame t in train and t+1 in test, so you are measuring memorization of scenes, routes, weather and cars.
- Split by *drive/sequence*, ideally by route, city or date, with `GroupKFold`. Hold out entire geographies, weather or sensor rigs to measure generalization.
- Also deduplicate near-identical frames (perceptual hashing or embedding similarity) across splits, and check that the same physical object or vehicle doesn't recur.
- Report per-slice metrics (night, rain, rare classes); the overall mAP hides tail failures.
- The same principle applies to users, patients and devices: the split unit is the entity whose generalization you care about.
**Follow-ups:**
- Which group should you hold out if you deploy to a new country? → Geography/country, a leave-one-region-out CV.
- How do you estimate the CI on mAP? → Bootstrap over drives, not frames.
**Trap:** "Stratified random split is enough."
**Source:** https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html, https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

### C-20. How do you cross-validate a model that predicts 7-day-ahead demand using lag and rolling features?  `★★☆` `design`
**Why it's asked:** Temporal leakage has several layers. It tests depth beyond "use TimeSeriesSplit".
**Strong answer:**
- Use rolling-origin evaluation: train on [t₀, t], test on (t + gap, t + gap + h]. Use `TimeSeriesSplit(gap=…)` with gap ≥ the forecast horizon (7 days) plus the longest label window.
- *Purge* training rows whose label window overlaps the test period, and add an *embargo* after the test fold if features look forward (López de Prado style).
- Compute features point-in-time: rolling means must use only data available at prediction time (no centered windows, no full-history normalization). Respect data-arrival latency: yesterday's sales may land only at 10:00.
- Fit scalers and encoders per fold. Evaluate on several folds and seasons, not just one holdout.
- Match the retraining cadence you will use in production (expanding vs sliding window).
**Follow-ups:**
- Why might random K-fold *underestimate* error even without leaking features? → Autocorrelation: test points have near-identical neighbors in train.
- Global model across 10k SKUs: how to split? → By time for all SKUs. Also hold out new SKUs to test the cold start.
**Trap:** Shuffled K-fold, or a single time split with no gap.
**Source:** https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

### C-21. Train and test come from "the same" source, yet test performance is much worse. How do you check for distribution shift quickly?  `★★☆` `debug`
**Why it's asked:** Adversarial validation is a cheap, practical Kaggle/industry trick.
**Strong answer:**
- Adversarial validation: label train rows 0 and test rows 1, then train a classifier (GBDT) to tell them apart.
- AUC ≈ 0.5 means no detectable covariate shift. AUC ≫ 0.5 means shift; the top features of the classifier name the culprits (timestamps, IDs, changed pipelines).
- Then drop or transform the shifting features, or build a validation set from the train rows that look most test-like (highest predicted probability).
- Importance weighting w(x) = p_test(x)/p_train(x) = P(test|x)/P(train|x), times a constant, corrects covariate shift. Watch for high-variance weights.
- It catches covariate shift only, not label or concept shift (P(y|x) changing).
**Follow-ups:**
- How do you detect label shift without labels? → Black-box shift estimation: compare the predicted-class distribution against the confusion matrix.
- Monitoring in production? → PSI or KS on features and scores, plus delayed-label performance.
**Trap:** Blaming overfitting and adding regularization.
**Source:** https://raw.githubusercontent.com/alexeygrigorev/data-science-interviews/master/theory.md

## Imbalanced data

### C-22. Does SMOTE actually help a tuned XGBoost on a 1% positive problem?  `★★☆` `trap`
**Why it's asked:** Evidence over folklore. SMOTE is overused in take-homes.
**Strong answer:**
- Evidence (Elor & Averbuch-Elor 2022): for *strong* classifiers (XGBoost, CatBoost, LightGBM) with a tuned decision threshold, balancing (SMOTE or random oversampling) gave no consistent gain. It helped weak learners (e.g. a decision tree, AdaBoost).
- Much of SMOTE's apparent benefit comes from shifting the effective threshold, which you can do directly.
- Downsides:
  - It interpolates in feature space: invalid for categoricals and one-hot, and noisy in high dimensions.
  - It breaks calibration.
  - It leaks if applied before splitting, because synthetic neighbors of test points end up in train.
- Prefer a proper metric, class weights or `scale_pos_weight` only if needed, threshold tuning, and more positive data.
**Follow-ups:**
- If you must resample, where in the pipeline? → Inside each training fold only (imblearn `Pipeline`). Never on validation or test.
- Undersampling the majority class at a large scale? → Fine for speed (see C-16). Prior-correct afterwards.
**Trap:** "Always balance to 50/50."
**Source:** https://arxiv.org/abs/2201.08528

### C-23. Your test set has 30 positives. Model A recall 0.70, model B recall 0.77. Which is better?  `★★☆` `trap`
**Why it's asked:** Statistical literacy on small-count metrics.
**Strong answer:**
- 21/30 vs 23/30 is a 2-sample difference. The binomial SE ≈ sqrt(0.7·0.3/30) ≈ 0.084, so the 95% CI is about ±0.16. No evidence of a difference.
- Use a *paired* test on the same examples (McNemar on the discordant pairs) or a paired bootstrap of the metric difference.
- Get more positives: repeated stratified CV, a longer time window, or targeted labeling.
- Report CIs on all rare-class metrics, and the counts behind each percentage.
**Follow-ups:**
- What is McNemar's statistic? → (b − c)²/(b + c) over the discordant counts b and c, with df = 1.
- Comparing PR-AUC with few positives? → A bootstrap CI; PR-AUC is high-variance at low counts.
**Trap:** Picking B because 0.77 > 0.70.
**Source:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432

## Feature engineering for tabular

### C-24. You target-encode `merchant_id` (500k levels) with per-category means on the training set. Train AUC 0.99, test AUC 0.74. Explain and fix.  `★★☆` `debug`
**Why it's asked:** Target-encoding leakage is the #1 tabular feature bug.
**Strong answer:**
- For a category with one row, the encoding equals that row's label, so the model reads the answer. Rare categories leak most.
- Fixes:
  - Out-of-fold (cross-fitted) encoding: each row is encoded with means from the *other* folds.
  - Smoothing toward the prior: enc = (n·mean_c + m·prior)/(n + m), with m around 10–100 or set empirically (sklearn `smooth='auto'`).
  - Optionally add noise, a frequency feature, and min-count thresholds.
- sklearn's `TargetEncoder.fit_transform` cross-fits internally, but `fit(X).transform(X)` on the same data does *not*. That is a subtle API trap.
- Temporal data: encode using only *past* rows (expanding mean), or CatBoost's ordered TS.
**Follow-ups:**
- Unseen category at inference? → Fall back to the global prior (smoothing does this when n = 0).
- Multiclass target? → One encoding per class (K − 1 columns).
**Trap:** Encoding on the full dataset, or on train without cross-fitting, and trusting the CV.
**Source:** https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html, https://arxiv.org/abs/1706.09516

### C-25. Feature hashing vs learned embeddings vs frequency encoding for a categorical feature with 10M users. Trade-offs?  `★★☆` `design`
**Why it's asked:** A design question for high-cardinality features in production.
**Strong answer:**
- **Hashing** into 2^20–2^24 buckets: fixed memory, no vocabulary, handles new IDs. Collisions are expected: by the birthday bound, about n²/(2B) colliding pairs. It is not invertible, which makes debugging harder.
- **Embeddings** (NN or two-tower): learn similarity and generalize across users. They need training data per ID and have cold-start problems. Use a hash plus an embedding, or an "unknown" bucket for rare IDs. Memory is ~10M × 64 × 4 B ≈ 2.5 GB.
- **Frequency/count encoding**: cheap, leak-free (no label), and captures popularity. It loses identity.
- For GBDT: frequency encoding plus out-of-fold target encoding, or native categoricals with min counts. Raw IDs mostly memorize.
- Ask: do you need per-ID memorization (ads, the "wide" part) or generalization (the "deep" part)? Wide & Deep combines both.
**Follow-ups:**
- What is the hashing trick's signed variant for? → A ± sign hash makes collisions cancel in expectation, so inner products stay unbiased.
- How do you handle ID drift (new users daily)? → Hashing or embeddings with periodic retraining, and frequency thresholds.
**Trap:** One-hot encoding 10M levels into a GBDT.
**Source:** https://arxiv.org/abs/1606.07792, https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/

### C-26. Why might a GBDT struggle with "debt / income" when given only debt and income, and what does that tell you about feature engineering?  `★★☆` `why`
**Why it's asked:** It tests inductive bias: what trees can and can't represent cheaply.
**Strong answer:**
- Trees make axis-aligned splits. A ratio or difference defines an oblique boundary (debt = 0.4·income), which trees approximate with a staircase of many splits. That costs data and depth, and generalizes poorly at the edges.
- So explicit ratios, differences, rates per time, and aggregates (user mean or count over windows) still help GBDTs.
- Trees handle monotone transforms (log, rank) for free, so don't bother with those for trees.
- NNs learn linear combinations easily but struggle with irregular, axis-aligned, step-like functions. That is part of why GBDTs win on tabular data (Grinsztajn et al. 2022).
**Follow-ups:**
- Do linear models need interactions? → Yes, explicitly (crosses). That is the "wide" component.
- How do you find useful aggregates without leakage? → Point-in-time joins (feature stores), with windows computed strictly before the prediction timestamp.
**Trap:** "Trees learn any interaction, so feature engineering is unnecessary."
**Source:** https://arxiv.org/abs/2207.08815

## Clustering & unsupervised pitfalls

### C-27. Stakeholders want "customer segments". k-means with k = 5 gives clean-looking clusters. How do you know they are real?  `★★☆` `scenario`
**Why it's asked:** Unsupervised results always look like an answer. Strong candidates validate them.
**Strong answer:**
- k-means always returns k clusters, even on uniform noise. First test clustering tendency (Hopkins statistic, or the distance distribution against a uniform reference / gap statistic).
- Stability: re-cluster on bootstrap samples and with different seeds, then measure the adjusted Rand index between runs. Unstable clusters are artefacts.
- Preprocessing dominates: scaling, outliers and one-hot features drive the result. Try a different metric or algorithm (GMM, HDBSCAN) and check whether the structure persists.
- Internal scores (silhouette, Davies–Bouldin) prefer convex, balanced clusters. Don't treat them as ground truth.
- External validity: do the segments differ in held-out behavior and lead to different actions? That is the real test.
**Follow-ups:**
- Why is k-means bad on one-hot categoricals? → Means of binary vectors aren't category values and Euclidean distance is ill-suited. Use k-modes/k-prototypes or embeddings.
- t-SNE plot shows 5 clean blobs: proof? → No. Sizes, gaps and even the number of clusters depend on perplexity (Distill).
**Trap:** Presenting a t-SNE picture plus silhouette = 0.4 as validation.
**Source:** https://scikit-learn.org/stable/modules/clustering.html, https://distill.pub/2016/misread-tsne/

### C-28. Your GMM log-likelihood shoots to +∞ during EM. What happened?  `★★★` `derive`
**Why it's asked:** It tests whether you understand MLE degeneracy, not just the EM steps.
**Strong answer:**
- If a component's mean sits exactly on a data point and its variance → 0, that point's density ~ 1/(√(2π)σ) → ∞, while the other components cover the rest. The likelihood is unbounded.
- This happens with duplicate points, low-dimensional degenerate data, or more components than the data supports.
- Fixes: add a covariance floor (sklearn `reg_covar`, default 1e-6), use priors (MAP-EM / Bayesian GMM), use diagonal or tied covariances, choose fewer components (BIC), and reinitialize collapsing components.
- k-means has no such singularity (fixed shared spherical variance), which is one reason it is the more robust default.
**Follow-ups:**
- Does EM guarantee a global optimum? → No. It increases the likelihood monotonically to a local optimum or saddle. Use multiple inits, e.g. k-means++ seeds.
- BIC vs AIC for choosing k? → BIC penalizes more strongly (log n per parameter) and picks fewer components.
**Trap:** "EM got stuck, so it's a bug." It is the MLE's own degeneracy.
**Source:** https://scikit-learn.org/stable/modules/clustering.html, https://arxiv.org/abs/2201.00650

## Causal vs predictive

### C-29. A churn model's top feature is "number of support tickets". Product asks: "So should we make it harder to file tickets?" Respond.  `★★☆` `scenario`
**Why it's asked:** Separating prediction from intervention is a core applied skill.
**Strong answer:**
- The model learned P(churn | tickets, …): tickets are a *symptom* of a bad experience (a common cause), not necessarily a driver.
- Intervening on the symptom changes the system. Hiding the ticket button would likely raise churn and blind the model.
- Feature importance and SHAP describe the *model's* dependence, not causal effects in the world.
- To answer causally: run an experiment (A/B on support changes), or use observational methods with explicit assumptions (DAG, backdoor adjustment, double ML / causal forests, instrumental variables).
- What the model *is* good for: targeting whom to contact. Even there, target by *uplift*, not by churn risk (see C-30).
**Follow-ups:**
- When can SHAP be read causally? → Only if the features are causally independent and unconfounded, which is rarely true (see the SHAP docs).
- What's a "bad control"? → Conditioning on a mediator or a collider, which biases the causal estimate.
**Trap:** "Yes, SHAP says tickets increase churn."
**Source:** https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html

### C-30. You have budget to give 10k retention coupons. Do you send them to the 10k highest churn-risk users?  `★★★` `design`
**Why it's asked:** Uplift modeling is the classic "causal vs predictive" design question.
**Strong answer:**
- No. Target the highest *treatment effect* τ(x) = P(stay | coupon, x) − P(stay | no coupon, x).
- High-risk users may be "lost causes" (τ ≈ 0). Some low-risk users are "sleeping dogs" (τ < 0: the contact reminds them to cancel). Others are "sure things" (stay anyway).
- Data: needs randomized treatment, or logged treatment with known propensities.
- Estimators: T-learner (two models), S-learner (treatment as a feature; may ignore it), X-learner, DR-learner, causal forests.
- Evaluate with Qini or uplift curves on a randomized holdout. Standard AUC doesn't apply because individual effects are never observed.
- Include coupon cost: target if τ·value > cost.
**Follow-ups:**
- Why can an S-learner underestimate effects? → With regularized trees, the treatment flag may never be split on, which shrinks τ toward 0.
- No experiment available? → Use propensity-based IPW or DR with overlap checks. Validate with a small randomized pilot.
**Trap:** Ranking users by churn probability.
**Source:** https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html

### C-31. A loan-default model is trained only on approved applicants. What breaks, and how do you mitigate it?  `★★☆` `why`
**Why it's asked:** Selection bias and feedback loops, which apply to credit, fraud, recsys and AV triggers alike.
**Strong answer:**
- Labels exist only where the old policy said yes. The model has never seen outcomes for rejected-type profiles (missing not at random), so its estimates there are extrapolations.
- The feedback loop: the model approves similar people, which reinforces its own blind spots.
- Mitigations:
  - Small randomized exploration (approve a slice below the threshold).
  - Reject inference (with caution).
  - IPW by approval propensity, if the old policy's scores are logged.
  - Bandit-style exploration in recommenders.
- Same pattern elsewhere: click logs only cover shown items, and AV data mining only collects the triggers you already detect.
**Follow-ups:**
- Why log propensities at serving time? → They are needed later for unbiased off-policy evaluation (IPS/DR).
- Fairness angle? → Historical rejections encode bias. The model replicates it and you can't measure it on the unlabeled part.
**Trap:** "Just train on more approved loans."
**Source:** https://arxiv.org/abs/1608.04468

## Interpretability

### C-32. Name three ways SHAP values mislead even when computed correctly.  `★★★` `trap`
**Why it's asked:** SHAP is everywhere. Senior candidates know its failure modes.
**Strong answer:**
- **Correlated features:** exact observational (conditional) SHAP can give credit to a feature the model never uses, via its correlation with used features. Path-dependent TreeSHAP only approximates this with the tree's cover statistics (features not split on get 0). Interventional SHAP (with a background dataset) breaks the correlations instead and evaluates unrealistic rows. These choices can disagree sharply.
- **Baseline and units:** values are relative to E[f(x)] over the background data, and for classifiers usually in log-odds, not probability. Changing the background changes every value.
- **Model, not world:** SHAP explains f, not y. With confounding, attributions aren't causal (C-29).
- Also: KernelSHAP is a sampling approximation (variance, and slow at O(2^M) exact). Summary plots can hide interactions; use SHAP interaction values.
**Follow-ups:**
- What does TreeSHAP cost? → O(T·L·D²) per explanation (trees × leaves × depth²), exact for trees.
- Alternative to PDP under correlation? → ALE plots, which use conditional, local differences and avoid impossible feature combinations.
**Trap:** "SHAP is axiomatically fair, so it's always correct."
**Source:** https://arxiv.org/abs/1802.03888, https://arxiv.org/abs/1705.07874, https://christophm.github.io/interpretable-ml-book/

## Recsys & ranking (applied roles)

### C-33. Why do industrial recommenders split retrieval (two-tower + ANN) from ranking (cross-feature model)? What can't the two-tower model do?  `★★☆` `design`
**Why it's asked:** The standard applied-ML system shape. They test whether you know the reason for each stage.
**Strong answer:**
- Latency and cost: scoring 10⁸ items with a heavy model per request is impossible. Retrieval narrows to ~10²–10³ candidates in a few ms, ranking scores those with rich features, then re-ranking applies business rules, diversity and freshness.
- A two-tower model scores s(u, i) = ⟨f(u), g(i)⟩. Item embeddings are precomputed, so ANN (HNSW, ScaNN) handles maximum inner product search.
- It *cannot* use user×item cross features (e.g. "user clicked this brand yesterday") or early interactions. Everything must pass through a dot product, which caps expressiveness. The ranker (GBDT, DCN, or a transformer over candidates) adds those.
- Each stage needs its own metric: retrieval recall@K, then ranking NDCG/AUC, then online engagement.
**Follow-ups:**
- Why use multiple retrieval sources? → Coverage: collaborative, content, popular/fresh, social. Each has different blind spots.
- Cold-start items? → Content features in the item tower and exploration slots.
**Trap:** Proposing one giant model scoring every item.
**Source:** https://eugeneyan.com/writing/system-design-for-discovery, https://arxiv.org/abs/1606.07792

### C-34. You train a two-tower model with in-batch negatives. Popular items are now under-scored relative to their true engagement. Why, and what's the fix?  `★★★` `derive`
**Why it's asked:** A modern retrieval detail (Google RecSys 2019) that separates practitioners from tutorial-followers.
**Strong answer:**
- With in-batch negatives, item j appears as a negative with probability ∝ its frequency p_j. The sampled softmax is then biased: popular items are over-penalized as negatives, so the learned score converges to ≈ log p(j|u) − log p_j (a PMI-like score) and popular items are demoted.
- LogQ correction: use s_c(u, j) = s(u, j) − log p_j inside the softmax during training. Estimate p_j with streaming frequency estimation. At serving time use the raw s.
- Also consider mixed negatives (in-batch plus uniformly sampled), temperature tuning, and hard negatives mined from the ANN (watch for false negatives).
**Follow-ups:**
- Why is uniform random negative sampling alone weak? → The negatives are too easy, so the model never learns fine distinctions.
- How do you evaluate popularity bias? → Coverage, the Gini of the exposure distribution, and long-tail recall@K.
**Trap:** "Just add more negatives." Without correction the bias stays.
**Source:** https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/

### C-35. Click logs say users click position 1 far more. How do you learn relevance from these logs without baking in position bias?  `★★★` `design`
**Why it's asked:** Unbiased learning-to-rank, asked in search, ads and recsys loops.
**Strong answer:**
- Examination hypothesis: P(click) = P(examined | position) × P(relevant | item, query). The logs confound the two.
- IPS: weight each click by 1/θ_pos, the examination propensity at the position where it was shown (Joachims et al. 2017). This is unbiased if θ is right.
- Estimate θ via randomization (swap or shuffle top results on a small traffic slice), or with EM / intervention harvesting across rankers.
- Alternative: add position as a training feature and set it to a fixed value at inference.
- Clip the propensity weights to control variance, and use doubly robust estimators.
**Follow-ups:**
- Other biases? → Trust bias, presentation (thumbnails), selection bias (items never shown).
- Offline evaluation of a new ranker? → Counterfactual IPS/DR on logs with propensities, then interleaving, then an A/B test.
**Trap:** Training directly on clicks as relevance labels.
**Source:** https://arxiv.org/abs/1608.04468

### C-36. NDCG isn't differentiable. How does LambdaMART optimize it?  `★★☆` `derive`
**Why it's asked:** A ranking-loss depth question, a common follow-up to "which metric?".
**Strong answer:**
- RankNet: pairwise logistic loss on (i ≻ j) with P = σ(s_i − s_j). The gradient per pair is λ_ij = −σ/(1 + e^{σ(s_i − s_j)}).
- LambdaRank multiplies each pair's gradient by |ΔNDCG_ij|, the NDCG change if i and j were swapped. Pairs that matter at the top of the list get big gradients.
- These λ's act as gradients of an implicit objective. Empirically they optimize NDCG well.
- LambdaMART = LambdaRank gradients + GBDT (MART) as the function class. It is still a strong baseline (LightGBM `lambdarank`, XGBoost `rank:ndcg`).
- Practical points: group by query, truncate at NDCG@k, and use label gains of 2^rel − 1.
**Follow-ups:**
- Pointwise vs pairwise vs listwise? → Pointwise regresses labels and ignores order. Pairwise looks at relative order. Listwise (ListNet, softmax CE over the list) looks at the whole permutation.
- Why can a global AUC be misleading for ranking? → It compares items across queries; ranking only matters within a query.
**Trap:** "Use MSE on relevance labels; it's the same thing."
**Source:** https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/

### C-37. A paper reports HR@10 computed by ranking the true item among 100 randomly sampled negatives. Why be suspicious?  `★★☆` `trap`
**Why it's asked:** A recsys evaluation trap (Krichene & Rendle, KDD 2020) that interviewers love.
**Strong answer:**
- Sampled metrics are not consistent with the full-catalog metric. Model rankings can *flip*: model A beats B on sampled HR@10 yet loses on full-corpus recall.
- With only 100 negatives, almost any reasonable model ranks the positive near the top. The metric saturates and turns into something closer to AUC.
- Fix: evaluate against the full catalog (feasible with ANN or brute-force GPU), or apply the paper's corrections.
- Also use temporal leave-last-out splits (not random), and beware of popularity-heavy test sets.
**Follow-ups:**
- Why a temporal split for recsys? → A random split lets the model see future interactions (leakage of trends and popularity).
- Beyond-accuracy metrics? → Coverage, novelty, diversity, calibration of genre mix.
**Trap:** Comparing models on sampled metrics from different papers.
**Source:** https://research.google/pubs/on-sampled-metrics-for-item-recommendation/

### C-38. Recent (2024–2026): would you use a tabular foundation model like TabPFN instead of XGBoost? When?  `★★☆` `design`
**Why it's asked:** It checks awareness of recent tabular ML and the ability to judge trade-offs.
**Strong answer:**
- TabPFN-style models are transformers pretrained on millions of synthetic tabular tasks. They do *in-context learning*: no gradient training on your data, one forward pass. On small datasets (≈ ≤10k rows, ≤500 features for v2) they often match or beat tuned GBDTs, in seconds.
- Use them when data is small, for fast baselines, or when tuning budget is limited.
- Stick with GBDT for millions of rows, strict latency or CPU serving, heavy categorical or text features, or when monotone constraints and interpretability are required.
- Always benchmark on *your* data with proper validation (group/temporal). Published wins are on curated benchmarks.
**Follow-ups:**
- Why do NNs historically lose on tabular data? → Uninformative features, irregular targets, rotation-invariance bias, and less tuning (Grinsztajn et al. 2022).
- Inference cost of in-context models? → It scales with the training-set size (attention over the context), which is the opposite of GBDT.
**Trap:** "Deep learning is always better now", or dismissing foundation models without testing.
**Source:** https://arxiv.org/abs/2207.01848, https://arxiv.org/abs/2207.08815

## Rapid-fire (one-liners)
- Why does bagging help trees but not OLS? → It reduces variance of *unstable* learners; OLS is stable.
- OOB fraction per tree? → ≈36.8% (1/e).
- Gini vs entropy in practice? → They give nearly identical splits. Gini is cheaper (no log).
- Max features default for an RF classifier? → √p. Lower values decorrelate trees more.
- Why can't k-NN handle 1000-d features well? → Distances concentrate; the nearest and farthest points become similar.
- XGBoost missing values? → Learns a default direction per split from the gain.
- Monotone constraints: when? → Pricing and credit, where regulation or common sense demands a fixed direction.
- MAE vs MSE optimum? → The median vs the mean of the conditional distribution.
- Pinball (quantile) loss gives? → The conditional τ-quantile, used for prediction intervals.
- Log-transform the target then predict exp(ŷ)? → Biased low for the mean (it predicts the geometric mean). Apply a smearing correction.
- Accuracy paradox? → 99.9% accuracy by predicting all-negative at 0.1% prevalence.
- Stratify a regression target? → Bin the target into quantiles, then stratify.
- Nested CV purpose? → An unbiased estimate of the *tuning procedure's* performance.
- Data drift vs concept drift? → P(x) changes vs P(y|x) changes. Only the latter strictly needs new labels to detect.
- PSI threshold folklore? → < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 major shift.
- Leakage smell test? → A single feature with AUC > 0.9 on its own, or a suspiciously good score in week 1.
- Isolation Forest intuition? → Anomalies isolate in fewer random splits (shorter average path length).
- PCA before a GBDT? → Usually hurts: it destroys axis-aligned interpretability and mixes noise in.
- Why is `class_weight='balanced'` not free? → It distorts probabilities (prior shift), so recalibrate.
- GAUC? → AUC computed per user or query, then averaged weighted by impressions. It aligns with within-request ranking.
- NDCG@k ideal-DCG normalization? → Divide by the DCG of the perfect ordering, so scores lie in [0, 1] per query.
- Matrix factorization implicit-feedback trick? → Weighted ALS over all cells, including zeros: binary preference with confidence 1 + α·count (zeros get confidence 1) (Hu et al.).
- Cold-start options? → Content features, popularity priors, bandit exploration, and onboarding questions.
- Platt scaling on the training set? → Leaks and gives over-confident results. Fit it on held-out data.

## Best sources for this topic
- https://xgboost.readthedocs.io/en/stable/tutorials/model.html — the official derivation of the second-order objective, leaf weights and split gain, for whiteboard rounds.
- https://arxiv.org/abs/1706.09516 — CatBoost paper: prediction shift and ordered target statistics, the deepest boosting question in circulation.
- https://lightgbm.readthedocs.io/en/latest/Features.html — concise explanation of leaf-wise growth, categorical splits and EFB.
- https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/ — production CTR lessons: calibration after negative downsampling, normalized entropy, GBDT + LR.
- https://hastie.su.domains/ElemStatLearn/ — ESL, home of the "wrong way to do cross-validation" and the RF variance formula.
- https://arxiv.org/abs/1912.02292 and https://arxiv.org/abs/1812.11118 — the double-descent papers behind modern bias-variance questions.
- https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432 — the evidence base for PR over ROC under imbalance.
- https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html — SHAP's own warning on causal misreadings; great interview material.
- https://arxiv.org/abs/2201.08528 — "To SMOTE, or not to SMOTE?", evidence for a high-signal contrarian answer.
- https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/ — the logQ correction for two-tower retrieval.
- https://research.google/pubs/on-sampled-metrics-for-item-recommendation/ — why sampled recsys metrics mislead.
- https://eugeneyan.com/writing/system-design-for-discovery — the retrieval → ranking design pattern across industry, with links.
