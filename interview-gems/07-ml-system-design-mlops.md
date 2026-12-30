# Interview Gems — ML System Design & MLOps
> How interviewers probe this topic:
> - **Round:** a 45–60 min open-ended design ("design X"), plus MLOps drill-downs inside project deep-dives. At staff level they expect you to choose the 2–3 riskiest parts and go deep, not cover every box.
> - **What they test:** turning a vague product goal into an ML objective with a label, metrics at three levels, a multi-stage serving plan with a latency and cost budget, and a closed loop (logging → labels → retraining → monitoring).
> - **Favourite drill-downs:** training–serving skew, leakage and point-in-time joins, delayed labels, feedback loops and position bias, calibration after negative sampling, and A/B pitfalls.
> - **Red flags that sink candidates:** jumping straight to "a transformer"; no baseline; only offline metrics; random splits on temporal data; no capacity numbers; "retrain when drift is detected" without saying what drift or what action.

---

## One-screen answer framework (45 min)

| # | Step | Min | What to say (checklist) |
|---|------|-----|--------------------------|
| 1 | **Clarify** | 5 | Users and the decision being improved. Scale (DAU, items, QPS). Latency SLA. Online or batch. Cold-start share. Constraints (privacy, on-device, regulation). Is ML needed at all? State assumptions out loud. |
| 2 | **Metrics** | 4 | **Business** (revenue, retention, GMV, safety incidents) → **online** proxy (CTR, dwell, report rate, p99 latency, cost/req) + **guardrails** → **offline** (AUC/NE/logloss, nDCG@k, recall@k, PR-AUC at fixed precision, calibration). Say how offline is expected to correlate with online. |
| 3 | **Data & labels** | 5 | Label source (natural, human, delayed?), label definition (e.g. click with dwell > 10 s), sampling, class balance, leakage, **temporal split**, privacy. |
| 4 | **Features** | 5 | User, item, context, cross and sequence features; embeddings; real-time vs batch features; feature store with **point-in-time** backfill. |
| 5 | **Model** | 8 | Heuristic baseline → LR/GBDT → deep model (two-tower for retrieval, DLRM/DCN/multi-task for ranking). Loss, negatives, calibration. Multi-stage funnel with a candidate count at each stage. |
| 6 | **Serving** | 6 | Funnel latency budget, ANN index, caching, batch vs online, compression, GPU/CPU count (back-of-envelope), fallbacks. |
| 7 | **Eval / A/B** | 5 | Offline replay → shadow → canary → A/B with power or MDE, guardrails, SRM check; interleaving for rankers. |
| 8 | **Monitoring** | 4 | Data quality, feature and prediction drift (PSI), delayed-label performance, per-slice metrics, business KPIs, alerts with runbooks. |
| 9 | **Iterate** | 3 | Retraining cadence, exploration, feedback-loop mitigation, next v2 ideas, risks and responsible AI. |

**Tip:** draw the **offline** half (logs → labels → training → registry) and the **online** half (request → retrieval → ranking → re-rank → log) as two lanes. Most follow-ups land on the arrows between them.

---

## Classic design prompts (answer skeletons)

### S-01. Design the ranking for a social-media news feed (e.g. Facebook/LinkedIn).  `★★☆` `design`
**Why it's asked:** It is the canonical multi-stage, multi-objective ranking problem; it tests the funnel, objectives and feedback loops.
**Strong answer:**
- **Objective:** maximise long-term meaningful engagement, not raw clicks. Score = Σ wᵢ·P(actionᵢ) (like, comment, share, dwell, hide/report with **negative** weights). The weights are a product decision, tuned by A/B tests.
- **Funnel:** inventory of ~10⁴ eligible posts per user (friends, groups, followed pages) → light ranker (~500) → heavy multi-task ranker (shared bottom + per-task heads, or MMoE) → re-rank (diversity, author caps, freshness, integrity demotion).
- **Features:** viewer–author affinity (interaction counts over 1/7/28 days), post age and type, early engagement velocity, embeddings, context (device, time).
- **Data:** impressions log joined with actions within a window; dwell thresholds remove misclicks.
- **Metrics:** offline per-head NE/AUC; online sessions/DAU, time spent, and guardrails on reports, hides and creator distribution.
**Follow-ups:**
- Why multi-task instead of separate models? → Shared representation for sparse tasks (comments ≪ likes), one serving pass, and consistent features. Watch for negative transfer and use MMoE gates.
- How would you handle virality and freshness? → Real-time counters in a streaming feature store and an age-decay feature. Online learning or hourly fine-tuning of the top layers.
**Trap:** optimising CTR alone causes clickbait and engagement-bait loops. Always add negative-feedback heads and long-term metrics.
**Source:** https://bytebytego.com/courses/machine-learning-system-design-interview, https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/

### S-02. Design ads click-through-rate (pCTR) prediction for a social platform.  `★★★` `design`
**Why it's asked:** Ads need **calibrated** probabilities, because the auction uses bid × pCTR. That separates ads from generic ranking.
**Strong answer:**
- **Label:** click within N minutes of an impression. Conversions arrive later (delayed-feedback modelling).
- **Model ladder:** LR on hashed crosses → GBDT leaf encoding + LR (Facebook 2014) → DLRM/DCN-v2 with embedding tables for sparse IDs.
- **Training:** huge volume, so downsample negatives (e.g. w = 0.1), then **recalibrate**. Train incrementally and often, because freshness matters (the Facebook paper showed weekly-to-daily retraining gains).
- **Metrics:** normalised cross-entropy (NE = logloss / entropy of the background CTR), a calibration ratio (Σpred/Σclicks ≈ 1), and AUC. Online: revenue, advertiser ROI, user guardrails.
- **Serving:** <~10 ms per ad batch. Embedding tables dominate memory (sharded parameter servers).
**Follow-ups:**
- Why NE over AUC? → AUC ignores calibration; a model whose scores are all ×2 has the same AUC but breaks the auction. NE penalises miscalibration.
- Explore/exploit for new ads? → Give new ads a prior from their advertiser or category, a UCB/Thompson-sampling boost, and a reserved exploration budget.
**Trap:** "use AUC and downsample freely". Without the correction q = p / (p + (1−p)/w), pCTR is inflated and advertisers are overcharged.
**Source:** https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/, https://arxiv.org/abs/1906.00091

### S-03. Design search ranking for a marketplace (e.g. Airbnb stays or e-commerce).  `★★☆` `design`
**Why it's asked:** It tests query understanding, learning-to-rank losses, two-sided marketplace effects, and the classic plateau of GBDT → NN.
**Strong answer:**
- **Stages:** query parsing (location, dates, filters) → retrieval (geo + availability filter, BM25 + embeddings) → LTR ranker → business re-rank.
- **Label:** booking ≫ click/save ≫ impression (graded relevance). Optimise pairwise or listwise loss (LambdaRank) for nDCG.
- **Airbnb lessons:** GBDT gains plateaued; a simple NN only matched it after a lot of feature normalisation work; listing-ID features overfit; deep models need smooth, normalised inputs.
- **Metrics:** offline nDCG on booked sessions; online bookings per searcher, revenue, host fairness guardrails.
**Follow-ups:**
- Why not pointwise? → The ranker only needs order within a query, and pairwise/listwise losses focus capacity on the top positions.
- What about price? → Price elasticity is personalised, and price can't simply be a "higher is better" feature; consider monotonic constraints.
**Trap:** treating it as generic CTR. Search has query-dependent relevance, and position bias is severe.
**Source:** https://arxiv.org/abs/1810.09591, https://eugeneyan.com/writing/system-design-for-discovery/

### S-04. Recommendation with cold start: new users and new items.  `★★☆` `design`
**Why it's asked:** Every recsys has it; it tests creativity beyond "use popularity".
**Strong answer:**
- **New user:** onboarding preferences, context (geo, device, referrer), popularity by segment, then fast session-based models (GRU/transformer over the first few clicks). A bandit over a few diverse candidate slates.
- **New item:** content features (text/image embeddings via CLIP or a text encoder) in the item tower, so the two-tower model can embed items with zero interactions. Give them an exploration slot (e.g. 5% of impressions) with a boost that decays as evidence accumulates.
- **Modeling:** dropout on ID embeddings during training (DropoutNet-style) so the model learns to rely on content features when IDs are missing.
- **Metrics:** new-item coverage, time-to-first-N-impressions, and new-user D1/D7 retention.
**Follow-ups:**
- How do you evaluate cold-start offline? → Make a split by **item first-seen date**, so test items are absent from training.
**Trap:** "collaborative filtering after a few weeks". New items starve without exploration, which is a feedback loop.
**Source:** https://eugeneyan.com/writing/system-design-for-discovery/, https://bytebytego.com/courses/machine-learning-system-design-interview

### S-05. Design real-time payment fraud detection.  `★★★` `design`
**Why it's asked:** Extreme imbalance, adversaries, delayed labels and asymmetric costs all appear together.
**Strong answer:**
- **Latency:** score inside the auth path (<~100 ms) → GBDT on 100s–1000s of features. Velocity features come from a streaming store (cards per device in 1 h, amount vs the user's 30-day median).
- **Labels:** chargebacks arrive weeks to months later, and blocked transactions **have no label** (censoring). Keep a small random holdout of "would-block" transactions that you let through, to get unbiased labels and evaluation.
- **Decision:** block if p·amount·loss_rate > cost(false decline) (lost margin + friction). There are three bands: allow, step-up (3-D Secure), block. Thresholds are per merchant or segment.
- **Metrics:** recall at a fixed false-positive rate, dollar-weighted PR-AUC, and the approval rate as a guardrail.
**Follow-ups:**
- Why is the training set biased? → Past models and rules filtered the data, so you only observe outcomes for allowed transactions. The holdout and IPS weights fix it.
- Concept drift? → Fraudsters adapt within days. Retrain frequently, use rules for a fast response, and monitor per-attack-pattern recall.
**Trap:** reporting accuracy or ROC-AUC on a 0.1% positive rate; both look great while catching little fraud in dollars.
**Source:** https://stripe.com/blog/how-we-built-it-stripe-radar, https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html

### S-06. Design ETA prediction for a ride-hailing or delivery app.  `★★☆` `design`
**Why it's asked:** It is a regression problem with physics priors and asymmetric business costs, at huge QPS.
**Strong answer:**
- **Hybrid:** a routing engine (graph shortest path over segment speeds) gives a base ETA; an ML model predicts the **residual** (Uber DeepETA uses a transformer-style model on top of the routing ETA).
- **Features:** route ETA, distance, time-of-day and day-of-week, geo cells (hashed or embedded), live traffic, weather, request type; for delivery, restaurant prep time and courier state.
- **Loss:** asymmetric (late is worse than early) → quantile or asymmetric Huber loss; also predict P90 for promises.
- **Metrics:** MAE/MAPE by segment, % late > X min, calibration of the quantiles; online: cancellations, CSAT.
- **Serving:** very high QPS and a few-ms budget → small model, quantised embeddings, feature caching.
**Follow-ups:**
- Why predict the residual rather than the ETA directly? → The routing engine already encodes the road physics; the residual is easier to learn and degrades gracefully.
**Trap:** pure MSE: it is skewed by outliers (stuck trips) and ignores that late costs more than early.
**Source:** https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/

### S-07. Design visual search ("shop the look" / Pinterest Lens / Google Lens).  `★★☆` `design`
**Why it's asked:** It tests embedding learning, ANN at billion scale, and evaluation without explicit labels.
**Strong answer:**
- **Pipeline:** an optional object detector crops the region → an image encoder (contrastive: CLIP/DINOv2-style, fine-tuned on (query crop, engaged pin) pairs) → ANN (HNSW, or IVF-PQ for billions) → re-rank with engagement and metadata.
- **Training data:** natural positives from co-engagement (saved or clicked after the query); hard negatives from ANN neighbours that were not engaged with.
- **Index:** 1B items × 256-d fp32 = 1 TB → PQ at 32 B/vector ≈ 32 GB in RAM; recall@100 vs latency trade-off (nprobe, efSearch).
- **Metrics:** recall@k and mAP on a labelled set, human relevance ratings, online save/click-through.
**Follow-ups:**
- What happens when you update the encoder? → All item embeddings are now stale: re-embed the corpus (backfill) and rebuild the index; you can't mix versions.
**Trap:** ignoring dedup and near-duplicates. The results page fills with the same product.
**Source:** https://bytebytego.com/courses/machine-learning-system-design-interview, https://medium.com/pinterest-engineering/introducing-pinterest-lens-2a34ad0f6c43

### S-08. Design harmful-content moderation (posts with text + image + video).  `★★★` `design`
**Why it's asked:** Multimodal, multi-label, adversarial; precision vs recall has legal consequences; it tests human-in-the-loop design.
**Strong answer:**
- **Model:** a multimodal fused embedding (late fusion of text/image/video encoders, or an early-fusion VLM) → multi-label heads (violence, nudity, hate, spam…). Few-shot or LLM classifiers for **new** policy categories (Meta's Few-Shot Learner adapts in weeks instead of months).
- **Decisions per class:** auto-remove above a high-precision threshold, send the middle band to human review (prioritised by predicted severity × reach), demote below it.
- **Labels:** policy-expert reviewers, appeals as noisy labels, and active learning to choose what to review.
- **Metrics:** prevalence (views of violating content / all views, measured by sampling), proactive rate, precision at the auto-action threshold, appeal overturn rate, reviewer throughput.
**Follow-ups:**
- Why measure prevalence and not model recall? → Recall needs knowing all violations; prevalence via random sampling is unbiased and is weighted by actual harm (views).
- How do you handle adversarial evasion (text in images, misspellings)? → OCR, character-level models, perceptual hashing of known bad content, rapid retraining.
**Trap:** a single threshold for all classes. Child-safety and spam need very different precision/recall points.
**Source:** https://ai.meta.com/blog/harmful-content-can-evolve-quickly-our-new-ai-system-adapts-to-tackle-it/, https://bytebytego.com/courses/machine-learning-system-design-interview

### S-09. Design a data engine that mines rare events (e.g. emergency vehicles, debris, cut-ins) from a car fleet.  `★★★` `design`
**Why it's asked:** It is the automotive version of active learning under upload, compute and privacy constraints. AV and ADAS companies ask it.
**Strong answer:**
- **On-vehicle triggers:** hand-written rules (hard braking, driver takeover, detection flicker, disagreement between the shadow model and the production model, low confidence, OOD score) plus embedding-similarity queries to a small set of examples (shipped OTA). Tesla described hundreds of such triggers.
- **Budget:** upload a few seconds of clips around the trigger with rate limits per car per day, prioritised by a novelty score; anonymise faces and plates on the car or at ingest.
- **Back end:** auto-label offline with large models and multi-frame or hindsight tracking (the future reveals the past), then human QA on a sample → add to versioned dataset slices → retrain → **regression suite per slice** → shadow on the fleet → release.
- **Metrics:** yield of the mining (true rare events / uploaded clips), per-slice recall, and closing time from "failure observed" to "fixed in release".
**Follow-ups:**
- How do you avoid overfitting to triggered data? → Keep a stratified random-sample "unbiased" eval set alongside the curated hard sets, and reweight sampling.
- Why does shadow mode help here? → It compares the candidate vs production on real drives without actuation, and the disagreements are themselves triggers.
**Trap:** "upload everything". Bandwidth (~GB/hour/camera rig) and labelling cost make it impossible; the value is in selection.
**Source:** https://www.youtube.com/watch?v=g6bOwQdCJrc, https://www.youtube.com/watch?v=j0z4FweCy4M

### S-10. Design an in-cabin driver-monitoring system (drowsiness and distraction).  `★★☆` `design`
**Why it's asked:** Edge ML combined with safety requirements, fairness, and a labelling problem where ground truth is hard.
**Strong answer:**
- **Sensors:** an NIR camera with IR illumination (works at night and through many sunglasses), ~30–60 fps on the cabin ECU/NPU.
- **Pipeline:** face detection → landmarks / head pose / gaze → eye openness → temporal model producing PERCLOS (% of time eyes ≥80% closed over a window), blink duration, and gaze-off-road duration → state machine with escalating warnings.
- **Labels:** drowsiness ground truth comes from KSS self-ratings, expert video ratings, or lane-keeping and simulator studies; it is noisy, so use temporal smoothing and ordinal targets.
- **Requirements:** latency to a warning in a few seconds, false-alert rate per hour (nuisance alerts get the feature disabled), per-slice performance (eyewear, skin tone, age, lighting, head coverings), and privacy (on-device only).
- **Validation:** an evaluation suite per slice, and mapping to regulatory and consumer-test protocols (EU GSR, Euro NCAP).
**Follow-ups:**
- Frame-level or event-level metrics? → Event-level: detected drowsy episodes and false alarms per hour of driving is what the driver experiences.
**Trap:** reporting frame accuracy. A 99% frame accuracy can still mean a false alert every few minutes at 30 fps.
**Source:** https://bytebytego.com/courses/machine-learning-system-design-interview, https://raw.githubusercontent.com/alirezadir/Machine-Learning-Interviews/main/src/MLSD/classic-ml-system-design.md

---

## Data, features and leakage

### S-11. Offline AUC improved by +2%, but online CTR dropped after launch. Debug it.  `★★★` `debug`
**Why it's asked:** It is the most common MLOps scenario; it shows whether you have actually shipped models.
**Strong answer:** go through the hypotheses in order of likelihood:
1. **Training–serving skew:** compare logged serving features with the offline features for the same requests (feature-parity diff). Typical causes: a missing real-time feature defaults to 0 online, a different tokenizer or version, timezone bugs.
2. **Leakage offline:** a feature that is only known after the label (e.g. "session length" when predicting a click), or a random split on temporal data. The offline gain is fake.
3. **Metric mismatch:** AUC across all pairs ≠ top-k quality within a request. Check per-request AUC or nDCG@k, and calibration (the auction or blending uses the raw scores).
4. **Feedback loop or distribution:** the new model shows different items, so the logged data no longer covers them (off-policy).
5. **Experiment bugs:** SRM, caching or a stale model in some replicas, novelty effect.
**Follow-ups:**
- What fast test isolates skew? → Replay: score the logged served features with the offline pipeline vs the online scores; a large difference means skew.
**Trap:** "the model overfits, add regularisation". Overfitting doesn't make offline AUC look better on held-out data.
**Source:** https://developers.google.com/machine-learning/guides/rules-of-ml, https://huyenchip.com/2022/01/02/real-time-machine-learning-challenges-and-solutions.html

### S-12. Explain point-in-time correctness with a concrete leakage example, and how to implement it.  `★★☆` `why`
**Why it's asked:** Most leakage in production comes from joining "latest" feature values onto historical labels.
**Strong answer:**
- **Example:** to predict churn for an event on Mar 1, you join `user.total_support_tickets` from today's snapshot (it includes the angry tickets filed *after* Mar 1). The offline model looks great and fails online.
- **Fix:** an **as-of join** — for each (entity, label_timestamp) take the latest feature row with feature_ts < label_ts (strictly before, and after any ingestion delay). Store features as time series (SCD type 2 / event logs), never overwrite.
- **Tools:** Feast/Tecton `get_historical_features`, Airbnb Chronon backfills, pandas `merge_asof(direction="backward", allow_exact_matches=False)`.
- Also model **availability lag**: if a batch feature lands at 06:00 daily, the as-of time is label_ts − lag.
**Follow-ups:**
- Why is "strictly before" important? → Events at the same timestamp (e.g. the label event itself updating a counter) leak.
**Trap:** "we split by time so we're safe". A temporal split doesn't fix features that were computed with future data.
**Source:** https://docs.feast.dev/getting-started/concepts/point-in-time-joins, https://medium.com/airbnb-engineering/chronon-a-declarative-feature-engineering-framework-b7b8ce796e04

### S-13. When is a feature store NOT worth it, and what is the hardest part when it is?  `★★★` `design`
**Why it's asked:** It tests judgement beyond buzzwords (the flashcards cover what a feature store is).
**Strong answer:**
- **Not worth it:** one or two models, batch-only scoring, features computed inside the model from the raw request (text, images), or a small team. A shared Python feature library plus logged features is enough.
- **Hard parts when it is worth it:** (1) **streaming aggregations** with exactly-once semantics and correct windows; (2) **backfills** that reproduce the streaming value bit-for-bit (same code path, e.g. Chronon/Tecton compile one definition to batch and stream); (3) online store p99 latency at fan-out (500 candidates × 50 features per request); (4) feature freshness SLAs and ownership/deprecation.
- **Alternative:** "log and wait" — log the served features and train on those logs. There is no skew by construction, but new features need weeks of logging before they can be used.
**Follow-ups:**
- Log-and-wait vs backfill trade-off? → Log-and-wait: guaranteed parity but slow iteration. Backfill: instant experiments, but risk of skew.
**Trap:** "a feature store eliminates training–serving skew". It only does if online and offline values come from one definition and you test parity.
**Source:** https://medium.com/airbnb-engineering/chronon-a-declarative-feature-engineering-framework-b7b8ce796e04, https://www.uber.com/blog/michelangelo-machine-learning-platform/

### S-14. Labels arrive 30–90 days late (chargebacks, loan default, conversions). How do you train, evaluate and monitor?  `★★★` `scenario`
**Why it's asked:** Label delay breaks naive retraining and monitoring.
**Strong answer:**
- **Training:** a training window that ends at T − maturation period, so labels are complete. Alternatively, use delayed-feedback models (e.g. model P(convert) × P(delay ≤ t), or treat recent unlabelled data as "unknown" rather than negative).
- **Fast proxies:** early signals (first-week disputes, 3-D Secure failures, early-payment status) as auxiliary labels for faster feedback.
- **Monitoring before labels arrive:** prediction drift (score distribution, PSI), input drift, rule hit rates, and the **calibration on matured cohorts** with a vintage plot (performance by cohort month).
- **Evaluation:** backtest on cohorts whose labels have matured; never compare a fresh cohort's apparent precision with a mature one.
**Follow-ups:**
- What bias appears if you treat "no conversion yet" as negative? → Recent positives are counted as negatives, so the model underpredicts, most strongly for slow-converting segments.
**Trap:** retraining daily on the latest data, where most recent positives are still labelled negative.
**Source:** https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html, https://stripe.com/blog/how-we-built-it-stripe-radar

### S-15. How do you split data for a model that will forecast or score future events?  `★★☆` `trap`
**Why it's asked:** Random K-fold on temporal or user-correlated data is the most common silent leak.
**Strong answer:**
- **Time-based split:** train on [t0, t1), validate on [t1 + gap, t2). The gap equals the label horizon or feature lag, so feature windows don't overlap the labels.
- **Rolling-origin backtest:** several folds walk forward. Report the mean and variance across folds; this also estimates how fast performance decays.
- **Group split** by user, device or vehicle when the same entity appears many times (otherwise the model memorises the entity). For AV data, split by **drive/scene and location**, not by frame.
- Fit preprocessing (scalers, target encoders, vocabularies) on the train fold only.
**Follow-ups:**
- Frame-level random split on driving video — what goes wrong? → Adjacent frames are near-duplicates; test mAP is inflated by 10+ points.
**Trap:** "I shuffle and stratify". It is fine for i.i.d. data, but wrong for anything with time or entity correlation.
**Source:** https://huyenchip.com/ml-interviews-book/, https://developers.google.com/machine-learning/guides/rules-of-ml

---

## Bias, feedback loops, sampling and calibration

### S-16. What is a degenerate feedback loop in recommendations, and how do you detect and break it?  `★★☆` `why`
**Why it's asked:** The model trains on data that its own past decisions generated.
**Strong answer:**
- **Mechanism:** the model shows item A → A gets clicks because it was shown → A ranks higher → popular items get more popular, and the catalogue coverage collapses. Similar loops exist in fraud (blocked transactions are never labelled) and moderation.
- **Detect:** track aggregate diversity, catalogue coverage, Gini of impressions, and the share of impressions going to the top 1% of items over time; check whether exposure predicts the score.
- **Break it:** exploration traffic (ε-greedy, Thompson sampling, randomised slots), propensity-logged data with IPS-weighted training, popularity-debiasing in the loss, and diversity constraints in re-ranking.
**Follow-ups:**
- How much exploration? → Small (1–5%) and targeted (new items, uncertain users); measure its cost as a "regret" metric.
**Trap:** "retrain more often" makes the loop tighter, not looser.
**Source:** https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html, https://eugeneyan.com/writing/counterfactual-evaluation/

### S-17. How do you correct position bias in ranking training data?  `★★★` `derive`
**Why it's asked:** Clicks reflect both relevance and position; training naively learns "top = good".
**Strong answer:**
- **Model:** P(click) = P(examined | position) · P(relevant | item, user).
- **Option 1 – position as a feature:** train with the position as a feature, and at serving set it to a fixed value (e.g. position 1) for all candidates. YouTube used a **shallow tower** for position and device whose output is added to the main logit, with dropout on the position feature, and the tower dropped at serving.
- **Option 2 – IPS:** weight each click by 1/P(examined | pos). Estimate propensities by result randomisation (swap positions k and k+1 for a small slice of traffic) or with EM on click logs.
- **Evaluation:** use interleaving or counterfactual estimators; offline metrics on biased logs still favour the incumbent.
**Follow-ups:**
- Why a separate shallow tower instead of a normal feature? → It prevents position from interacting with relevance features, so dropping it at serving is clean.
**Trap:** "just drop the position feature". The bias is still in the labels; the model then learns it through correlated features.
**Source:** https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/, https://eugeneyan.com/writing/counterfactual-evaluation/

### S-18. You downsample negatives to 10% to train a CTR model. What happens to the predictions, and how do you fix them?  `★★☆` `derive`
**Why it's asked:** It checks whether you understand the effect of sampling on calibration (a classic Facebook-paper question).
**Strong answer:**
- Keeping each negative with rate w multiplies the odds by 1/w: odds' = odds / w. So predictions p are inflated.
- **Correction:** q = p / (p + (1 − p)/w). Example: w = 0.1, p = 0.5 → q = 0.5 / (0.5 + 5) ≈ 0.091.
- Equivalent in logit space: logit(q) = logit(p) + log(w), so you can just add log(w) to the bias term.
- Ranking order is unchanged (monotone transform), so AUC is the same; only calibration and NE change.
**Follow-ups:**
- What if you also used class weights? → Same effect on the odds; apply the inverse correction, or recalibrate with isotonic/Platt on an unsampled holdout.
**Trap:** "it doesn't matter, AUC is unchanged". Bidding, thresholds and multi-objective blends all consume raw probabilities.
**Source:** https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/

### S-19. Two-tower retrieval with in-batch negatives over-penalises popular items. Why, and what is the logQ correction?  `★★★` `derive`
**Why it's asked:** It is a modern recsys gem; it separates people who have trained retrieval models.
**Strong answer:**
- In-batch negatives are other positives in the batch, so an item appears as a negative with probability ∝ its popularity Q(i). The sampled softmax is then biased toward demoting popular items.
- **Fix (Yi et al., 2019):** use the corrected logit s'(u, i) = s(u, i) − log Q(i) in the softmax during training. Q is estimated with a streaming frequency estimator (hashed step counts). No correction at serving.
- Other approaches: mixed negatives (in-batch + uniform random from the corpus), temperature tuning, and hard-negative mining (but watch for false negatives).
**Follow-ups:**
- Why not uniformly sample negatives only? → They are too easy; the model learns little. In-batch negatives are cheap and hard but biased; mixing them balances both.
**Trap:** "the model is right, popular items should rank lower". The aim is unbiased relevance; popularity control belongs in re-ranking.
**Source:** https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/

### S-20. Your multi-task ranker outputs pLike, pComment, pShare, pHide. How do you combine them into one score, and how do you tune the weights?  `★★★` `design`
**Why it's asked:** Real feeds rank by a value model, and the weights are where product meets ML.
**Strong answer:**
- Score = Σ wₖ·pₖ (linear value model) or Π pₖ^{wₖ} (multiplicative, which is scale-invariant). Negative-feedback heads get negative weights.
- Each pₖ must be **calibrated**, or the weights are meaningless when a head is retrained.
- Tune weights with online experiments: grid or Bayesian optimisation over A/B arms, or offline counterfactual estimates to shortlist. Target the top-line metric under guardrails.
- Re-tune when heads are retrained, because the score distributions shift.
**Follow-ups:**
- What breaks if one head's calibration drifts by 2×? → The ranking silently shifts toward that action; monitor the calibration ratio per head.
**Trap:** learning the weights by "regression on the business metric" from observational logs; it is confounded by the old ranking policy.
**Source:** https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/, https://bytebytego.com/courses/machine-learning-system-design-interview

### S-21. How do you evaluate a new ranking policy offline when logs come from the old policy?  `★★★` `derive`
**Why it's asked:** Offline replay is biased toward the logging policy; counterfactual evaluation is the fix.
**Strong answer:**
- **IPS estimator:** V̂(π) = (1/n) Σ r · π(a|x) / μ(a|x), where μ is the logging policy's propensity. It is unbiased if μ(a|x) > 0 wherever π(a|x) > 0 (needs exploration).
- High variance when the policies differ → clipped IPS, self-normalised IPS (SNIPS), or doubly robust (a reward model plus an IPS correction of its residual).
- Requires logging the propensities at serving time — a design requirement you should state.
**Follow-ups:**
- What if the old policy was deterministic? → μ is 0 for unshown actions, so IPS can't evaluate them; you need randomisation or must fall back to online tests or interleaving.
**Trap:** "compute nDCG of the new model on logged clicks". It only rewards agreeing with what the old model happened to show.
**Source:** https://eugeneyan.com/writing/counterfactual-evaluation/

---

## Serving, latency and deployment

### S-22. You have a 100 ms p99 budget for a feed request. Allocate it and say where ML compression helps.  `★★☆` `design`
**Why it's asked:** It tests systems thinking: p99 latency, fan-out, and where the milliseconds actually go.
**Strong answer:**
- **Example budget:** network and auth 10 ms, candidate retrieval (ANN + rules, in parallel) 15 ms, feature fetch (batched multi-get) 15 ms, heavy ranker on 500 candidates 35 ms, re-rank and business logic 10 ms, headroom 15 ms.
- **Ranker levers:** a cascade (a light model prunes 2000 → 500), distillation to a smaller student, INT8/FP16 quantisation, caching user-tower embeddings per session, batching candidates as one GPU call, and early exit.
- **Tail latency:** with fan-out to many shards, p99 of the request ≈ max over shards, so hedge requests and set timeouts with partial results.
**Follow-ups:**
- Quantisation broke calibration. Fix? → Recalibrate after quantisation (Platt/isotonic on a holdout), or use quantisation-aware training.
**Trap:** quoting average latency. SLAs are p99, and fan-out amplifies the tail.
**Source:** https://eugeneyan.com/writing/system-design-for-discovery/, https://www.uber.com/blog/michelangelo-machine-learning-platform/

### S-23. Nightly batch recommendations for 300M users: what breaks, and when do you move to online inference?  `★★☆` `scenario`
**Why it's asked:** It is a concrete version of the batch vs online question (the flashcards cover the definitions).
**Strong answer:**
- **Breaks:** staleness (new behaviour today isn't used until tomorrow); wasted compute (most users won't visit, often >70% of precomputation is unused); new users have nothing; storage of 300M × 100 items; and a failed job shows yesterday's (or empty) results.
- **Hybrid fix:** batch-compute embeddings and candidates, then do online re-ranking with session features; compute only for users active in the last N days; and a popularity fallback.
- **Go fully online when** session intent matters (search, short video), or the catalogue changes fast (news, marketplace inventory), and the latency budget allows it.
**Follow-ups:**
- Cheap middle ground? → Event-triggered recomputation: recompute a user's recs on a meaningful action via a stream processor.
**Trap:** "online is always better". It costs more in infrastructure and on-call complexity; many surfaces (email, push) are batch by nature.
**Source:** https://huyenchip.com/2022/01/02/real-time-machine-learning-challenges-and-solutions.html

### S-24. Design a safe rollout for a new model, including automatic rollback criteria.  `★★☆` `design`
**Why it's asked:** The flashcards define shadow/canary; this tests the operational plan and gates.
**Strong answer:**
1. **Offline gates:** metric ≥ the production model on the golden set and **every critical slice** (no slice regresses > X%), calibration, latency on target hardware, model-card review.
2. **Shadow (1–7 days):** mirrored traffic. Compare prediction distributions, agreement rate, latency/memory, and error rates; investigate the disagreements.
3. **Canary (1% → 5%):** auto-rollback if error rate, p99 latency, or guardrail metrics (e.g. report rate, empty-result rate) exceed thresholds for N minutes.
4. **A/B (powered for the MDE):** a ship decision based on the primary metric + guardrails.
5. **Ramp to 100% with a holdback** (e.g. 1–5% kept on the old model for weeks) to measure long-term effects.
- Version everything (model, features, data) so rollback is one config flip.
**Follow-ups:**
- What can shadow mode not tell you? → Anything that depends on user reaction to the new predictions (CTR, feedback loops).
**Trap:** gating only on the aggregate metric; slice regressions (a country, a camera type) slip through.
**Source:** https://www.uber.com/blog/michelangelo-machine-learning-platform/, https://www.youtube.com/watch?v=g6bOwQdCJrc

### S-25. After a two-tower encoder update, retrieval quality collapses. What happened?  `★★☆` `debug`
**Why it's asked:** Embedding-version consistency is a real outage pattern.
**Strong answer:**
- The query tower was updated online while the item index still holds embeddings from the old item tower. The two spaces are not aligned, so the dot products are meaningless.
- **Fix:** version the embeddings with the model; build a new index offline (re-embed the whole corpus), then flip the query tower and index **atomically** (blue-green indexes). Gate on retrieval recall@k against an offline golden set.
- Related: if you fine-tune only the query tower, freeze the item tower explicitly; and if items are added incrementally, they must use the same item-tower version.
**Follow-ups:**
- How do you re-embed 1B items cheaply? → Batch GPU inference (~10⁴ items/s/GPU for small encoders → 1B in ~28 GPU-hours), or backward-compatible training that keeps the new embeddings aligned with the old ones.
**Trap:** blaming the model quality. The model can be better and still fail when the versions are mixed.
**Source:** https://eugeneyan.com/writing/system-design-for-discovery/

---

## Monitoring, drift and retraining

### S-26. A PSI alert fires on a top feature. Walk through what you do.  `★★★` `scenario`
**Why it's asked:** Most candidates say "retrain"; strong ones triage first.
**Strong answer:**
- **PSI** = Σᵢ (aᵢ − eᵢ)·ln(aᵢ/eᵢ) over bins (expected vs actual shares). Rules of thumb: <0.1 stable, 0.1–0.25 moderate, >0.25 major shift.
- **Triage:** (1) **Is it a data bug?** Schema change, a unit change (km → m), an upstream null default, a new category → fix the pipeline, don't retrain on garbage. (2) **Is it real-world shift?** Season, marketing campaign, new market. (3) **Does it matter?** Check the prediction distribution, the performance on any labels available, and the feature importance; many drifts are harmless.
- **Actions:** fix upstream, retrain or fine-tune on recent data (if real and harmful), recalibrate only (if the ranking is fine but the base rate moved), or add a feature to capture the new regime.
**Follow-ups:**
- Why not KS on everything? → At large n, KS flags tiny, meaningless differences (p-values → 0). Use effect-size metrics (PSI, Wasserstein) with thresholds, or KS on samples.
- Monitoring 500 features? → Weight alerts by feature importance, aggregate them, and suppress repeated alerts; otherwise alert fatigue sets in.
**Trap:** "drift detected → retrain automatically". If the cause is a broken pipeline, you just trained on the bug.
**Source:** https://www.evidentlyai.com/blog/data-drift-detection-large-datasets, https://www.evidentlyai.com/ml-in-production/data-drift

### S-27. How do you choose the retraining cadence?  `★★☆` `derive`
**Why it's asked:** "Weekly" is a guess; the strong answer measures it.
**Strong answer:**
- **Measure decay:** train on data up to T, evaluate on weeks T+1, T+2, …, T+8. Plot metric vs model age. The slope tells you the value of freshness.
- **Compare with cost:** retrain compute plus the validation and rollout effort and risk. Retrain when the expected metric loss × business value per metric point > cost.
- **Typical outcomes:** ads/feeds → daily or online incremental (Facebook found big freshness gains); fraud → days to weeks plus fast rules; perception → per release, triggered by the data engine; credit risk → quarterly with regulatory validation.
- **Stateful fine-tuning** (warm start from the last model on new data) vs **stateless** retraining: warm start is cheaper; do periodic full retraining to avoid drift accumulation.
**Follow-ups:**
- Trigger-based retraining? → Combine schedule + performance triggers (on matured labels) + drift triggers, gated by the same eval suite.
**Trap:** retraining frequently without an automated evaluation gate, so a bad data day ships a bad model.
**Source:** https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/, https://huyenchip.com/2022/01/02/real-time-machine-learning-challenges-and-solutions.html

### S-28. Performance is fine overall but has quietly dropped for one segment. How should monitoring have caught it?  `★★☆` `design`
**Why it's asked:** Aggregate metrics hide slice failures (Simpson's paradox, mix shift).
**Strong answer:**
- Define **critical slices** up front (country, device, new vs returning users, camera type, weather or night for perception) and track metrics and drift per slice.
- Automatic slice discovery: find slices with the largest gap (e.g. by decision-tree error analysis or SliceFinder-style search) on matured labels.
- **Mix shift:** the aggregate can improve while every slice degrades, if traffic moves toward easy slices. Report both per-slice values and a mix-adjusted aggregate.
- Alerting: minimum sample sizes and confidence intervals per slice to avoid noise.
**Follow-ups:**
- Example of mix shift? → Traffic moves to daytime highway driving (easy) → overall mAP rises even though night pedestrian recall fell.
**Trap:** "we monitor overall AUC daily". It is too coarse, and too late with delayed labels.
**Source:** https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html, https://www.evidentlyai.com/ml-in-production/data-drift

---

## Online experimentation (A/B pitfalls)

### S-29. Your A/B test was designed as 50/50, but you got 50,500 vs 49,500 users. Is this OK?  `★★☆` `trap`
**Why it's asked:** Sample ratio mismatch (SRM) is the #1 trust check, and most candidates don't run it.
**Strong answer:**
- Chi-square test: expected 50,000 each → χ² = 2·(500²/50,000) = 10 → p ≈ 0.0016. That is an SRM, so the results are **untrustworthy** until it is explained. Platforms typically alert at p < 0.001–0.01.
- **Causes:** the treatment crashes or is slower, so fewer users log events; bot filtering that interacts with the treatment; redirect or cache differences; the triggering condition depends on the treatment; assignment bugs.
- **Action:** find the cause (slice the SRM by browser, country, day), fix it, rerun. Don't "reweight" it away.
**Follow-ups:**
- Why is a 1% imbalance a big deal? → Whatever removed those users is probably correlated with the outcome (e.g. the crashing users were the most engaged).
**Trap:** "the difference is only 1%, so it's fine". With large n, a 1% imbalance is highly significant.
**Source:** https://www.microsoft.com/en-us/research/group/experimentation-platform-exp/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/, https://www.exp-platform.com/Documents/2017-08%20KDDMetricInterpretationPitfalls.pdf

### S-30. A new recommendation UI gives +4% engagement in week 1 and +0.5% in week 3. What is happening, and what do you report?  `★★☆` `scenario`
**Why it's asked:** It tests novelty and primacy effects.
**Strong answer:**
- **Novelty effect:** users explore something new, and the effect decays. (The opposite, primacy or change aversion, starts negative and recovers.)
- **Diagnose:** plot the treatment effect by **days since first exposure** (not calendar day); compare new users (no novelty possible) with existing users.
- **Report** the stabilised effect (later weeks or the new-user cohort); run longer, or keep a long-term holdback.
- **Other causes** to rule out: a seasonal interaction, cannibalisation, the metric saturating.
**Follow-ups:**
- Why is "days since exposure" better than calendar day? → Users enter the experiment on different days; calendar plots mix fresh and habituated users.
**Trap:** shipping on the week-1 number, or averaging all weeks and calling it the effect.
**Source:** https://www.exp-platform.com/Documents/2017-08%20KDDMetricInterpretationPitfalls.pdf

### S-31. Why can user-level A/B tests be invalid for a ride-hailing pricing or dispatch model, and what do you use instead?  `★★★` `why`
**Why it's asked:** Interference (a violation of SUTVA) is a staff-level experimentation topic for marketplaces and social networks.
**Strong answer:**
- **Interference:** treatment and control riders compete for the **same drivers**. If treatment takes the drivers, control gets worse, so the measured difference overstates the true effect at 100% rollout. Social networks have the same issue: treated users' posts reach control users.
- **Designs:** **switchback** (randomise by region × time window, e.g. 30–60 min blocks, alternating), geo or cluster randomisation (market-level, or graph clusters for social), and ego-network randomisation.
- **Cost:** fewer randomisation units → much larger variance; use variance reduction and longer runs; watch for carryover between switchback windows (use burn-in periods).
**Follow-ups:**
- How do you detect interference? → Run user-level and cluster-level designs together and compare the effect estimates; a large difference means interference.
**Trap:** assuming user-level randomisation is always the gold standard.
**Source:** https://www.exp-platform.com/Documents/2017-08%20KDDMetricInterpretationPitfalls.pdf

### S-32. How many users do you need to detect a 1% relative CTR lift at a 5% baseline? How can you reduce that?  `★★☆` `derive`
**Why it's asked:** It tests power-analysis literacy and variance-reduction tricks.
**Strong answer:**
- n per arm ≈ 16·σ²/δ² (α = 0.05 two-sided, 80% power). σ² = p(1−p) = 0.0475; δ = 0.0005 → n ≈ 16·0.0475/2.5e-7 ≈ **3.0M per arm**.
- **Reduce:** **CUPED** — Y' = Y − θ(X − X̄) with θ = cov(X, Y)/var(X), using the pre-period metric X; the variance shrinks by a factor of (1 − ρ²). Also use trigger-based analysis (only users who saw the change), more sensitive metrics, and **interleaving** for rankers (Netflix reports needing ~100× fewer users).
- **Avoid peeking:** stopping early on significance inflates false positives; use fixed horizons or sequential tests.
**Follow-ups:**
- Why does interleaving need fewer users? → Each user sees both rankers mixed in one list, a within-user comparison that removes between-user variance.
**Trap:** stopping the test the first day p < 0.05.
**Source:** https://netflixtechblog.com/interleaving-in-online-experiments-at-netflix-a04ee392ec55, https://www.exp-platform.com/Documents/2017-08%20KDDMetricInterpretationPitfalls.pdf

### S-33. Offline nDCG improves consistently, but A/B tests are flat. What is structurally wrong?  `★★★` `why`
**Why it's asked:** The offline–online gap is the core challenge in recsys and search.
**Strong answer:**
- **Off-policy logs:** offline metrics only score items the old model showed (selection bias) → use counterfactual estimators or interleaving.
- **Proxy mismatch:** offline labels (click) ≠ online objective (retention, purchase). Move offline labels closer, e.g. dwell- or purchase-weighted gains.
- **Saturated ranking:** the top-k barely changes (measure the overlap of top-10 lists between models; a change that only affects positions 30–50 won't show online).
- **System effects:** re-ranking or business rules override model differences; latency increases cancel out gains.
- **Fix:** build an **offline–online correlation history** across past launches and keep only offline metrics that predicted online wins.
**Follow-ups:**
- What quick check before an A/B? → Rank-overlap and score-correlation between old and new models on live traffic (via shadow).
**Trap:** "the A/B was underpowered" as the only explanation.
**Source:** https://eugeneyan.com/writing/counterfactual-evaluation/, https://netflixtechblog.com/interleaving-in-online-experiments-at-netflix-a04ee392ec55

---

## Back-of-envelope estimation

### S-34. Estimate QPS and ranking compute for a feed with 500M DAU.  `★★☆` `derive`
**Why it's asked:** Interviewers want to see numbers with explicit assumptions.
**Strong answer:**
- 500M DAU × 20 feed loads/day = 10¹⁰ requests/day ÷ 86,400 ≈ **116k QPS average**; peak ≈ 2–3× → ~300k QPS.
- Heavy ranker scores 500 candidates/request → 1.5×10⁸ item-scores/s at peak.
- If one GPU does ~10⁶ item-scores/s for a mid-size DLRM, you need ~150 GPUs + 30–50% headroom + redundancy across regions → ~250–300 GPUs. CPU alternative: ~10⁴ item-scores/s/core → 15k cores, which is why the light ranker prunes first.
- **Logging:** 10¹⁰ requests × 20 impressions × ~1 KB ≈ 200 TB/day raw → sample or keep only features plus IDs.
**Follow-ups:**
- Cheapest lever to halve the cost? → Cut the heavy-ranker candidate count with a better light ranker (linear in candidates), or cache per-user tower outputs.
**Trap:** forgetting the per-request fan-out (QPS × candidates), which is what actually drives compute.
**Source:** https://raw.githubusercontent.com/alirezadir/Machine-Learning-Interviews/main/src/MLSD/ml-system-design.md

### S-35. Estimate memory for an embedding-based retrieval system: 1B items, 200M users.  `★★☆` `derive`
**Why it's asked:** It shows that ANN index and embedding-table sizing drive the architecture.
**Strong answer:**
- Items: 10⁹ × 256-d × 4 B = **1 TB** fp32; fp16 → 512 GB; IVF-PQ with 32-byte codes → **32 GB** (+ IDs ~8 GB) → fits on one large host or a few shards.
- Users: 2×10⁸ × 256 × 2 B (fp16) ≈ 100 GB in a key-value store (or computed on the fly by the user tower).
- Embedding tables in a DLRM ranker: e.g. 1B IDs × 64-d fp32 = 256 GB → shard across GPUs or a parameter server, or use hashing or quantised (INT8) tables.
- **Index build:** k-means training on a sample (~10⁷ vectors) plus encoding 1B vectors: hours on GPU (FAISS).
**Follow-ups:**
- Recall cost of PQ? → Usually a few points of recall@100 lost; re-rank the top 1000 by exact dot products with fp16 vectors.
**Trap:** assuming raw fp32 vectors in RAM; at billion scale compression is mandatory.
**Source:** https://eugeneyan.com/writing/system-design-for-discovery/

### S-36. How many GPUs do you need to serve a 7B-parameter LLM at 50 requests/s, with 1k input and 300 output tokens each?  `★★★` `derive`
**Why it's asked:** It is the 2024–2026 capacity question for GenAI design rounds.
**Strong answer:**
- **Weights:** 7B × 2 B (fp16) = 14 GB. **KV cache** per token = 2 (K,V) × layers × hidden × bytes = 2 × 32 × 4096 × 2 B ≈ 0.5 MB (Llama-2-7B, MHA) → 1.3k tokens ≈ 0.68 GB per sequence. On an 80 GB GPU, ~60 GB for KV ≈ 85 concurrent sequences.
- **Throughput:** decode is memory-bound; with continuous batching a single A100/H100 delivers roughly 1–3k output tokens/s for a 7B model (depends on batch and engine).
- **Demand:** 50 req/s × 300 output tokens = 15k output tokens/s, plus prefill of 50k input tokens/s (compute-bound but fast) → 15k ÷ ~2k tok/s per GPU ≈ 8 GPUs (5–15 across the 1–3k range) + ~30% headroom → **~10–12 GPUs**.
- **Levers:** GQA (cuts KV by n_heads/n_kv_heads), INT8/FP8 weights and KV, prefix caching, speculative decoding.
**Follow-ups:**
- What dominates latency for the user? → Time to first token (prefill + queueing) and time per output token (decode); state SLAs for both.
**Trap:** sizing only by weights ("14 GB fits on one GPU, so one GPU"). KV cache and throughput set the count.
**Source:** https://raw.githubusercontent.com/alirezadir/Machine-Learning-Interviews/main/src/MLSD/ml-system-design.md

---

## Platform and process

### S-37. Fraud model: how do you pick the operating threshold, and who owns it?  `★★☆` `scenario`
**Why it's asked:** Threshold choice is a business decision expressed in ML terms.
**Strong answer:**
- Derive it from costs: block if p > C_fp / (C_fp + C_fn) when the costs are fixed. With per-transaction amounts, it becomes p·amount·loss > cost(decline) → the threshold varies by amount.
- Respect capacity: if 200 analysts can review 10k cases/day, the review band is the top-10k scores, not a fixed p.
- Calibrate first (isotonic on recent matured data), otherwise threshold math on raw scores is wrong.
- **Ownership:** product/risk sets the cost ratios and the review capacity; ML provides calibrated scores and trade-off curves; thresholds live in config, not in the model.
**Follow-ups:**
- Threshold drift after retraining? → Pin the threshold to a target (e.g. block rate or precision) and re-derive it on each release, with a shadow comparison.
**Trap:** "use 0.5". It only makes sense for calibrated probabilities with equal costs.
**Source:** https://stripe.com/blog/how-we-built-it-stripe-radar

### S-38. What belongs in an ML platform (Michelangelo-style), and what is the most common failure of internal ML platforms?  `★★★` `design`
**Why it's asked:** Staff-level candidates are expected to reason about platforms and their adoption.
**Strong answer:**
- **Components:** data and feature management (offline + online, shared definitions), training orchestration on versioned datasets, an experiment tracker and model registry, evaluation reports and gates, deployment (batch, online, streaming) with shadow/canary, prediction logging, and monitoring. Michelangelo framed this as manage data → train → evaluate → deploy → predict → monitor.
- **Golden path:** a standard path for 80% of use cases, with escape hatches for research models.
- **Common failure:** building for hypothetical users — a platform that is too rigid (one framework) or too abstract — so teams bypass it. Success measure: time from idea to production A/B, and the % of models on the platform.
**Follow-ups:**
- Build vs buy? → Buy commodity layers (tracking, orchestration, serving runtimes); build what is specific to your data (feature definitions, evaluation suites, domain gates).
**Trap:** listing tools (MLflow, Kubeflow, Feast) without saying what problem each solves or how adoption is measured.
**Source:** https://www.uber.com/blog/michelangelo-machine-learning-platform/

### S-39. When should the answer to an ML design question be "don't use ML (yet)"?  `★★☆` `trap`
**Why it's asked:** Interviewers reward judgement; Google's Rule #1 is "don't be afraid to launch a product without ML".
**Strong answer:**
- Use heuristics or rules when: there is no labelled data or feedback signal yet; the logic is simple and stable; mistakes are costly and must be explainable; or the volume is small enough for humans.
- **Plan:** launch with a heuristic plus logging → collect labels and behaviour → ML v1 must beat the heuristic in an A/B → iterate. The heuristic stays as a fallback and as a feature.
- In LLM-era designs, the same applies: a rule or workflow before an agent; a classic model before an LLM for scoring tasks.
**Follow-ups:**
- What should v1 ML optimise? → A simple, directly observed objective with a robust baseline model (LR/GBDT); invest in the pipeline first.
**Trap:** proposing a deep model for a problem with 2k labelled rows and no logging.
**Source:** https://developers.google.com/machine-learning/guides/rules-of-ml, https://raw.githubusercontent.com/alirezadir/Machine-Learning-Interviews/main/src/MLSD/ml-system-design.md

### S-40. Training is reproducible on your laptop, but two production retrains on "the same data" give AUCs that differ by 0.01. Why?  `★★☆` `debug`
**Why it's asked:** Reproducibility and lineage are core MLOps skills.
**Strong answer:**
- **Data is not the same:** a query over a mutable table (late-arriving rows, upstream backfills), non-deterministic sampling without a seed, or `LIMIT` without `ORDER BY`.
- **Non-deterministic training:** GPU atomics (cuDNN non-deterministic kernels), data-loader ordering with multiple workers, distributed reduction order, different library versions.
- **Normal variance:** even with identical data, seeds alone can move AUC by ~0.002–0.005 on small eval sets → report mean ± std over seeds, and use bootstrap CIs on the eval set.
- **Fix:** snapshot datasets (immutable versions, e.g. Delta/lakeFS/DVC), pin environment images, log the data hash, and set deterministic flags for debugging.
**Follow-ups:**
- How do you decide that a +0.003 AUC change is real? → A paired bootstrap on the same eval set, plus several seeds per model.
**Trap:** declaring a win from a single run's difference that is within seed noise.
**Source:** https://www.uber.com/blog/michelangelo-machine-learning-platform/, https://developers.google.com/machine-learning/guides/rules-of-ml

---

## Rapid-fire (one-liners)
- First thing to diff when online ≠ offline? → Logged serving features vs offline features for the same request IDs.
- Calibration fix after keeping negatives at rate w? → q = p / (p + (1−p)/w), or add log(w) to the logit.
- logQ correction? → Subtract log(sampling probability of the item) from the logit for in-batch negatives during training.
- NE in ads? → Logloss normalised by the entropy of the background CTR; lower is better, and it is sensitive to calibration.
- PSI thresholds? → <0.1 stable, 0.1–0.25 moderate, >0.25 significant.
- Why not KS on 10M rows? → It flags tiny, irrelevant shifts; use effect sizes.
- SRM check? → Chi-square on assignment counts; p < 0.001 → don't trust the results.
- Novelty effect diagnosis? → Effect vs days since first exposure; new-user cohort.
- Marketplace experiment design? → Switchback or geo randomisation.
- Sample size rule of thumb? → n ≈ 16σ²/δ² per arm (80% power, α = 0.05).
- CUPED variance reduction factor? → (1 − ρ²), with ρ = correlation with the pre-period metric.
- Interleaving benefit? → Within-user comparison; ~100× fewer users for ranking decisions (Netflix).
- Position-bias fix at serving? → Fix the position feature to a constant or drop the shallow tower.
- Unlabelled blocked transactions? → Keep a small random let-through holdout for unbiased labels.
- QPS from DAU? → DAU × requests per user per day ÷ 86,400; peak ≈ 2–3× average.
- Temporal split gap? → At least the label horizon plus the feature lag.
- Encoder update and the ANN index? → Re-embed everything; swap the query model and index atomically.
- What does shadow mode miss? → User reaction effects (clicks, feedback loops).
- Long-term effect measurement? → A holdback group kept on the old model for weeks.
- Rule #1 of ML (Zinkevich)? → Don't be afraid to launch without ML; build the pipeline first.

## Best sources for this topic
- https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html — Chip Huyen (DMLS author) on drift types, label delay, and monitoring; the backbone of MLOps rounds.
- https://huyenchip.com/2022/01/02/real-time-machine-learning-challenges-and-solutions.html — Online prediction and continual learning stages, with the real infrastructure trade-offs.
- https://raw.githubusercontent.com/alirezadir/Machine-Learning-Interviews/main/src/MLSD/classic-ml-system-design.md — The 9-step formula plus case studies; the closest match to real FAANG rubrics.
- https://bytebytego.com/courses/machine-learning-system-design-interview — Ali Aminian / Alex Xu's TOC lists the exact prompts asked (visual search, harmful content, ads, feed, PYMK).
- https://eugeneyan.com/writing/system-design-for-discovery/ — The offline/online × retrieval/ranking 2×2 with real company designs.
- https://eugeneyan.com/writing/counterfactual-evaluation/ — IPS and off-policy evaluation, the answer to "why offline ≠ online".
- https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/ — NE, calibration after downsampling, data freshness: classic ads-design follow-ups.
- https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/ — The logQ correction for two-tower retrieval.
- https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/ — Multi-task ranking with MMoE and the position-bias shallow tower.
- https://www.exp-platform.com/Documents/2017-08%20KDDMetricInterpretationPitfalls.pdf — Microsoft ExP's A/B pitfalls (SRM, novelty, interpretation) from people who run thousands of tests.
- https://www.evidentlyai.com/blog/data-drift-detection-large-datasets — An empirical comparison of KS/PSI/Wasserstein etc. on large data.
- https://www.youtube.com/watch?v=g6bOwQdCJrc — Karpathy's CVPR'21 talk: fleet triggers, shadow mode, and the data engine loop for automotive.
