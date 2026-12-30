# Flashcards — 06 MLOps & ML System Design
Answer out loud first, then check. Mark the ones you hesitate on in your gap log ([template](../templates/gap-log.md)).

**Q:** Give an ML system design interview framework (time-boxed for 45 minutes).
**A:** 1) Clarify the problem, users, scale and constraints (5 min). 2) Frame it as ML: inputs, outputs, labels, and whether ML is needed at all. 3) Metrics: offline (AUC, mAP, recall@k) plus online/business (CTR, latency, cost) and guardrail metrics. 4) Data: sources, labelling, splits, leakage. 5) Features and model: start from a baseline and iterate. 6) Serving architecture: batch vs online, latency budget. 7) Evaluation and A/B testing. 8) Monitoring, retraining, failure modes. Draw boxes and state the trade-offs.

**Q:** Batch vs online (real-time) prediction — trade-offs?
**A:** Batch precomputes predictions periodically and stores them: cheap and high-throughput, but stale and wasteful for inputs nobody requests. Online predicts on request: fresh and personalized, but needs low latency, streaming features and more infrastructure. A hybrid is common: batch features or candidates plus online re-ranking.

**Q:** Cloud vs edge inference (automotive context)?
**A:** Edge: low latency, works offline, privacy, no bandwidth cost — needed for safety-critical perception — but has constrained compute and memory, so quantize or distil, and updates go through OTA. Cloud: large models and easy updates, but network latency and cost apply and it must not be on the critical safety path. Hybrid: edge inference plus cloud for fleet learning and heavy analysis.

**Q:** What are data drift, concept drift and label shift?
**A:** Covariate or data drift: P(X) changes (a new camera sensor, seasons). Concept drift: P(Y|X) changes (fraud patterns evolve). Label or prior shift: P(Y) changes. Detect drift with PSI, KL/JS divergence, KS tests, embedding-distance monitors and performance on delayed labels.

**Q:** What should you monitor for a production ML model?
**A:** Operational: latency at p50/p95/p99, throughput, errors, resource use and cost. Data: schema checks, missing values, range violations, feature and prediction distribution drift. Model: performance on ground truth when labels arrive, per-slice metrics and calibration. Business KPIs. For LLMs, also hallucination and groundedness rates, toxicity, refusal rates, token cost and user feedback. Alert thresholds should come with runbooks.

**Q:** What are training–serving skew and its fixes?
**A:** Features computed differently in training (offline Python or SQL) and serving (online code), or data drifting between them. Fixes: a shared feature definition via a feature store (Feast, Tecton), logging the served features and training on those logs, identical preprocessing code packaged with the model, and parity tests.

**Q:** What is a feature store and when do you need one?
**A:** A system with an offline store (historical, point-in-time-correct training data) and an online store (low-latency serving) for the same feature definitions, plus a registry and lineage. You need one when many models share features, when real-time features are involved, or when skew and leakage are problems.

**Q:** Shadow vs canary vs A/B vs blue-green deployment.
**A:** Shadow: the new model receives a copy of traffic but its predictions aren't used, giving a safe comparison. Canary: a small percentage of traffic goes to the new model, then you ramp up. A/B: randomized split with statistical testing on business metrics. Blue-green: two full environments and an instant switch or rollback. Multi-armed bandits allocate traffic adaptively.

**Q:** Why is continual learning or retraining hard?
**A:** It needs fresh labels (often delayed), evaluation before deployment (backtests on recent data), protection against catastrophic forgetting, and pipeline automation (trigger by schedule, drift or performance). Choose between stateless retraining from scratch and stateful fine-tuning. Test in production with safe rollout.

**Q:** What does CI/CD for ML (MLOps maturity) include?
**A:** Version control for code, data (DVC, lakeFS) and models (registry); automated tests (unit, data validation with Great Expectations, model quality gates); reproducible pipelines (Kubeflow, Airflow, SageMaker, Azure ML pipelines); experiment tracking (MLflow, W&B); automated deployment and monitoring; and continuous training triggers.

**Q:** How do you get labels efficiently?
**A:** Weak supervision (labelling functions, Snorkel), programmatic or heuristic rules, active learning (label the most uncertain or diverse samples), semi-supervised learning or pseudo-labelling, auto-labelling with large models plus human review, natural labels from user behaviour (clicks), and synthetic data. Measure inter-annotator agreement and write labelling guidelines.

**Q:** Design question: a recommendation or ranking system — what architecture?
**A:** Multi-stage. Candidate generation (two-tower embeddings plus ANN, collaborative filtering, heuristics; millions → ~1000), then ranking (GBDT or a deep cross network on rich features; → ~100), then re-ranking (diversity, freshness, business rules), then serving and feedback logging. Handle cold start (content features, popularity), position bias and feedback loops. Metrics: nDCG and recall@k offline, CTR and dwell time online.

**Q:** Design question: an enterprise document Q&A (RAG) assistant — key points?
**A:** Ingestion connectors with access control lists (security trimming at retrieval), parsing tables and PDFs, chunking plus metadata, hybrid retrieval plus a re-ranker, an LLM with a citation prompt, guardrails (PII, injection), caching, and an evaluation set (retrieval recall, faithfulness, correctness) with an LLM-judge calibrated to humans. Monitor latency, cost and feedback. Address freshness by incremental indexing, and plan for multilingual content and on-prem or data-residency constraints.

**Q:** Design question: a camera-based perception model for a vehicle fleet — key points?
**A:** Requirements: latency (e.g. < 30 ms at a given frame rate), ECU compute, safety goals and ODD. Data engine: fleet triggers, upload, auto-label plus human QA, scenario slices. Model: multi-task BEV or detection with an efficient backbone. Training: distributed, versioned datasets. Evaluation: per-slice metrics, regression suites, SIL/HIL simulation. Deployment: INT8 TensorRT and OTA with staged rollout. Monitoring: shadow mode and disagreement mining.

**Q:** How do you estimate serving capacity (back-of-envelope)?
**A:** QPS × latency per request / concurrency per replica gives the number of replicas; add headroom of about 30–50%. For LLMs, tokens/s per GPU ≈ batch_size / per-token latency. Memory = weights + KV cache (sequence length × batch). Cost per 1k requests = GPU $/h ÷ requests/h × 1000. State your assumptions explicitly.

**Q:** Name responsible-AI concerns you should raise in a design.
**A:** Fairness (per-group metrics, sampling bias), privacy (PII handling, GDPR, data minimization, retention), explainability for stakeholders, safety and robustness (adversarial inputs, out-of-distribution detection, fallback), security (model theft, prompt injection), human oversight, and regulatory obligations (EU AI Act risk classes, ISO 26262 / SOTIF in automotive).

**Q:** How do you detect out-of-distribution inputs at inference time?
**A:** Use confidence-based scores (max softmax probability, energy score), distance in embedding space (Mahalanobis or kNN distance to the training features), ensemble or MC-dropout disagreement, reconstruction error from an autoencoder, and input sanity checks. Route out-of-distribution inputs to a fallback or human, and log them for the data engine.
