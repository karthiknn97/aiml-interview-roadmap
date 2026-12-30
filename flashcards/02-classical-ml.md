# Flashcards — 02 Classical ML
Answer out loud first, then check. Mark the ones you hesitate on in your gap log ([template](../templates/gap-log.md)).

**Q:** Explain the bias–variance trade-off and how to diagnose each side.
**A:** Expected error = bias² + variance + irreducible noise. High bias (underfit): training and validation error both high. Fix with a bigger model, more features, less regularization. High variance (overfit): low training error but a large train/validation gap. Fix with more data, regularization, simpler models or bagging. Learning curves show which case you are in.

**Q:** L1 vs L2 regularization — effect and geometry?
**A:** L2 (ridge) shrinks weights smoothly, handles collinearity, and almost never zeroes a weight (circular constraint). L1 (lasso) has a diamond constraint whose corners lie on the axes, so the solution is sparse and does feature selection. Elastic Net combines both, which helps with correlated groups of features.

**Q:** Why logistic regression instead of linear regression for classification?
**A:** Linear regression outputs unbounded values and squared error is a poor fit for 0/1 targets (it is sensitive to outliers and not calibrated). Logistic regression models the log-odds linearly, outputs probabilities via the sigmoid, and its BCE loss is convex, so any finite local minimum is a global minimum. Convexity alone does not make the optimum unique; that needs extra conditions (e.g. L2 regularization, which makes the loss strictly convex). On linearly separable data, unregularized logistic regression has no finite optimum: the weights grow without bound.

**Q:** How does an SVM work, and what is the kernel trick?
**A:** It maximizes the margin between classes. The soft margin uses hinge loss + C·slack, and only the support vectors define the boundary. The dual depends only on dot products, so you can substitute a kernel K(x,x') (RBF, polynomial) to work implicitly in a high-dimensional space. Large C means less regularization; RBF γ controls how local each point's influence is.

**Q:** How does a decision tree choose splits? Name the impurity measures.
**A:** Greedily, choosing the feature and threshold that maximize impurity decrease. Classification uses Gini (1 − Σp²) or entropy (information gain); regression uses MSE/variance reduction. Trees overfit easily, so control depth, min_samples_leaf, and pruning.

**Q:** Bagging vs boosting.
**A:** Bagging trains high-variance learners in parallel on bootstrap samples and averages them, which reduces variance (random forest also subsamples features per split to decorrelate trees). Boosting trains weak learners sequentially, each fitting the errors of the ensemble so far, which reduces bias. It is more prone to overfitting noise, so tune the learning rate and number of trees with early stopping.

**Q:** How does gradient boosting work, and what are XGBoost/LightGBM's tricks?
**A:** Each new tree fits the negative gradient (pseudo-residuals) of the loss with respect to the current predictions, then is added with shrinkage η. XGBoost adds second-order (Newton) steps, L1/L2 regularization on leaves and sparsity-aware splits. LightGBM uses histogram binning, leaf-wise growth, GOSS sampling and exclusive feature bundling. CatBoost uses ordered target statistics for categorical features.

**Q:** Why do GBDTs still beat deep learning on tabular data?
**A:** They handle heterogeneous, unscaled features and missing values, they are robust to uninformative features, they handle irregular decision boundaries well, they need little tuning, and they train fast. Neural networks have a smoothness bias and need careful preprocessing. The benchmark paper "Why do tree-based models still outperform deep learning on tabular data?" (Grinsztajn et al., 2022) studies this.

**Q:** k-NN: complexity and pitfalls?
**A:** Training is O(1); prediction is O(nd) per query unless you use KD-trees or ANN indexes. You must scale features. It suffers from the curse of dimensionality: distances concentrate, so nearest neighbours become meaningless. Choose k by cross-validation; small k means high variance.

**Q:** What is Naive Bayes' assumption and when does it work well?
**A:** Features are conditionally independent given the class, so P(y|x) ∝ P(y)Πᵢ P(xᵢ|y). It works surprisingly well for text and high-dimensional sparse data, and is fast and data-efficient. Its probabilities are poorly calibrated. Use Laplace smoothing for unseen features.

**Q:** k-means: objective, algorithm, and weaknesses.
**A:** It minimizes within-cluster sum of squares by alternating assignment to the nearest centroid with recomputing centroids (Lloyd's algorithm). It is guaranteed to converge, but only to a local optimum, so use k-means++ initialization and several restarts. It assumes spherical, similarly sized clusters and is scale- and outlier-sensitive. Choose k with the elbow method, silhouette score or a business constraint.

**Q:** GMM/EM vs k-means.
**A:** A GMM gives soft assignments (responsibilities) and full covariances, so clusters can be elliptical. It is fitted with EM: the E-step computes responsibilities, the M-step updates means, covariances and mixing weights. k-means is the limit of a GMM with shared spherical covariance σ² → 0. Use BIC/AIC to choose the number of components.

**Q:** DBSCAN — when should you use it?
**A:** It finds density-based clusters of arbitrary shape and labels outliers as noise, without needing k. Parameters are eps and min_samples. It struggles when clusters have varying densities (use HDBSCAN) and in high dimensions.

**Q:** PCA vs t-SNE vs UMAP.
**A:** PCA is linear, deterministic and fast, preserves global variance, and can be used for preprocessing. t-SNE is non-linear and preserves local neighbourhoods only, so it is for visualization; cluster sizes and distances are not meaningful. UMAP is faster, preserves more global structure, and can transform new points.

**Q:** Precision, recall, F1 — when do you prioritize which?
**A:** Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 is their harmonic mean. Prioritize precision when false positives are costly (spam filtering, auto-braking false alarms). Prioritize recall when misses are costly (pedestrian detection, fraud, disease screening). F-β weights recall β times as much as precision.

**Q:** ROC-AUC vs PR-AUC.
**A:** ROC plots TPR against FPR. Its AUC is the probability that a random positive is ranked above a random negative, and it is insensitive to class balance, so it can look optimistic under heavy imbalance. PR-AUC focuses on the positive class and is more informative for rare positives. Its baseline is the prevalence.

**Q:** How do you handle class imbalance?
**A:** First pick the right metric (PR-AUC, recall at a fixed precision) and a stratified split. Then use class weights or a focal loss, resampling (under-sampling, SMOTE — only on the training fold), threshold tuning on validation, collecting more minority data, or anomaly-detection framing. Recalibrate probabilities after resampling.

**Q:** What is probability calibration and how do you fix it?
**A:** Predicted probabilities should match observed frequencies; check with a reliability diagram, ECE or Brier score. Fix with Platt scaling (logistic fit on held-out scores), isotonic regression (needs more data), or temperature scaling for neural networks. Boosted trees and SVMs are typically miscalibrated.

**Q:** Name types of data leakage and how to prevent them.
**A:** Target leakage (features only available after the label), train/test contamination (fitting scalers or encoders on all data, duplicates across splits), and temporal leakage (random split of time-series data). Prevent it with pipelines fitted inside each CV fold, time-based or group splits, and feature availability audits ("is this known at prediction time?").

**Q:** Which cross-validation scheme fits which data?
**A:** k-fold for i.i.d. data; stratified k-fold for imbalanced classification; GroupKFold when there are multiple rows per entity (user, vehicle, patient); TimeSeriesSplit or a rolling-origin forward chain for temporal data; nested CV for an unbiased estimate when tuning hyperparameters.

**Q:** How do you encode high-cardinality categorical features?
**A:** Target/mean encoding with out-of-fold computation and smoothing, hashing, frequency encoding, learned embeddings (neural networks), or native categorical handling (CatBoost, LightGBM). One-hot encoding blows up dimensionality and hurts trees.

**Q:** How do you handle missing data?
**A:** First understand the mechanism: MCAR, MAR or MNAR. Options are simple imputation (median, mode) plus a missing-indicator feature, KNN or iterative (MICE) imputation, or models that handle NaN natively (XGBoost/LightGBM learn a default direction). Missingness itself is often predictive.

**Q:** Hyperparameter tuning strategies.
**A:** Grid search is exhaustive and scales poorly. Random search is better in high dimensions because only a few hyperparameters matter. Bayesian optimization (TPE/Optuna, Gaussian processes) is sample-efficient. Hyperband/ASHA stop bad trials early. Always tune on validation folds, never on test data.

**Q:** How do you explain model predictions?
**A:** Globally: permutation importance, partial dependence and ICE plots, SHAP summary plots. Locally: SHAP (Shapley values; TreeSHAP is exact and fast for trees) or LIME. Beware that impurity-based importance is biased toward high-cardinality features, and that correlated features split attributions between them.

**Q:** How do you detect and handle multicollinearity?
**A:** Use the correlation matrix and VIF (> 5–10 is a concern). It inflates coefficient variance and makes interpretation unstable, but it barely hurts prediction. Handle it with L2 regularization, by dropping or combining features, or with PCA.

**Q:** What are generative vs discriminative models? Give examples.
**A:** Generative models learn P(x,y) or P(x|y)P(y), e.g. Naive Bayes, GMMs, LDA, VAEs and diffusion models; they can generate samples and handle missing x. Discriminative models learn P(y|x) or a decision boundary directly, e.g. logistic regression, SVMs and most neural networks, and usually reach better accuracy with enough data.
