# Interview Gems: high-signal interview questions by topic

The [flashcards](../flashcards) cover the **basics**: definitions you must say fluently. These files cover what separates strong candidates:
- trap questions where the common answer is wrong
- derivations and "why" chains
- debugging scenarios ("loss is NaN after 2k steps", "offline AUC up, online CTR down")
- design trade-offs
- the **follow-up questions** interviewers use to drill down

Each gem was researched from public interview banks, engineering blogs, papers and reported interview experiences, then fact-checked. Answers are written in our own words, with sources linked.

| # | File | Gems | Prefix | Weighted towards |
|---|---|---|---|---|
| 01 | [Math, probability & statistics](01-math-probability-stats.md) | 42 | M | SVD/conditioning, backprop derivations, optimizer theory, probability puzzles, A/B-testing traps (peeking, SRM, CUPED), information theory |
| 02 | [Classical ML & tabular](02-classical-ml-tabular.md) | 38 | C | Boosting internals (XGBoost gain, GOSS, CatBoost), evaluation and calibration traps, leakage, causal vs predictive, recsys/ranking |
| 03 | [Deep learning](03-deep-learning.md) | 40 | D | Init/normalization, AdamW/warmup/large batch, training-debug scenarios, fp16/bf16, DDP/FSDP/ZeRO, memory math, generative and SSL |
| 04 | [Computer vision & automotive perception](04-computer-vision-perception.md) | 40 | V | Detection internals, BEV (LSS/BEVFormer/BEVFusion), geometry and depth error math, fusion and calibration, tracking metrics, AV data engine, SOTIF, INT8 |
| 05 | [NLP & LLM fundamentals](05-nlp-llm-fundamentals.md) | 45 | L | Param/FLOP/KV-cache arithmetic, RoPE/context extension, MoE, SFT bugs, DPO/GRPO/RLVR, inference roofline, quantization, distillation |
| 06 | [RAG, agents, evals & LLMOps](06-rag-agents-llmops.md) | 46 | G | RAG debugging, ACLs, evals (judge-human agreement), workflow vs agent, prompt-injection defence, cost/latency math, design skeletons |
| 07 | [ML system design & MLOps](07-ml-system-design-mlops.md) | 40 | S | 45-min framework, 10 design prompts (incl. fleet data engine, driver monitoring), leakage/feedback loops, rollout, drift, A/B pitfalls, back-of-envelope |
| 08 | [ML coding & behavioral](08-ml-coding-and-behavioral.md) | 41 | K | From-scratch implementations (tested snippets), PyTorch gotchas, leakage-free SQL/pandas, STAR + metrics stories and drill-downs |

**Total: 332 gems + 175 rapid-fire one-liners.** Each file ends with a *Rapid-fire* list and a *Best sources* list.

## How to drill a gem (≈4 min each)
1. Read **only the question**. Answer **out loud** for 60–90 s, as in the interview. Say the numbers.
2. Read *Strong answer*. Did you hit the key points? Did you fall into the *Trap*?
3. Answer the *Follow-ups* before reading them. This is where interviews are won.
4. Hesitated or wrong? Log it in [gap-log.md](../templates/gap-log.md) and re-drill it 2 days later.

The [ROADMAP](../roadmap/4-week-crash.md) assigns gems to each day in the **Interview gems** column. **Bold IDs are must-do**; do the rest in spare time or on weekends.

## Top 50 must-drill (if you only have time for these)
| Area | Gems |
|---|---|
| Math & stats | M-06 (random-embedding cosine) · M-22 (Bayes, rare disease) · M-31 (p-value misreading) · M-32 (peeking) · M-36 (SRM) · M-40 (loss at init = ln K) |
| Classical ML | C-13 (ROC-AUC 0.98 but useless alerts) · C-14 (offline up, online down) · C-16 (negative-downsampling recalibration) · C-19 (frame-level split leakage) · C-24 (target-encoding leak) |
| Deep learning | D-16 (fp16 NaN triage) · D-17 (can't overfit one batch) · D-26 (grad accumulation ≠ big batch) · D-27 (memory budget on a whiteboard) |
| CV / perception | V-07 (NMS in crowds) · V-08 (mAP pitfalls) · V-16 (mono depth error) · V-22 (Lift-Splat-Shoot) · V-33 (mAP up but safety blocks) · V-36 (INT8 night regression) · V-38 (missing far objects) |
| LLM fundamentals | L-11 (12·L·d²) · L-12 (6ND) · L-24 (SFT loss masking) · L-29 (DPO from KL-RL) · L-33 (prefill vs decode roofline) · L-34 (KV-cache sizing) · L-36 (speculative decoding) |
| RAG / agents / LLMOps | G-01 (recall high, answers wrong) · G-05 (ACLs: pre- vs post-filter) · G-09 (is RAG dead?) · G-14 (eval set from logs) · G-17 (judge accuracy correction) · G-23 (0.95ⁿ) · G-31 (indirect injection) · G-35 (cost per request) · G-45 (enterprise doc QA design) |
| System design | S-09 (fleet rare-event data engine) · S-11 (offline/online mismatch) · S-24 (safe rollout + rollback) · S-26 (PSI alert) · S-36 (GPUs to serve a 7B LLM) |
| Coding & behavioral | K-01 (stable softmax) · K-04 (AUC with ties) · K-08 (IoU + NMS) · K-09 (causal MHA) · K-14 (top-p) · K-21 (`total_loss += loss` leak) · K-30 (project deep-dive) · K-33 (model failed in prod) |

## Same topic, two angles
Some topics appear twice on purpose (theory angle vs production angle). Drill both together:
- Negative downsampling + calibration: C-16 ↔ S-18
- In-batch negatives / logQ: C-34 ↔ S-19
- Offline-up / online-down: C-14 ↔ S-11
- Position bias: C-35 ↔ S-17
- Val loss < train loss: C-03 ↔ D-19
- fp16 NaN: M-11 ↔ D-16
- AdamW vs L2: M-19 ↔ D-10
- Reservoir sampling: M-26 ↔ K-17
- Memory leak per iteration: D-29 ↔ K-21
- Target encoding: C-24 ↔ K-29
- Automotive split leakage: C-19 ↔ V-40
- Rare-event mining: V-31 ↔ S-09

## Anki
Run [`python scripts/make_anki.py`](../scripts/make_anki.py) (after any edit) and import [anki/all-gems.tsv](anki/all-gems.tsv): File → Import → Type *Basic*, separator *Tab*, *Allow HTML* on.
- One card per gem: the question is on the front; the back holds *why asked*, the answer, follow-ups, the trap and the source.
- Plus one card per rapid-fire line.
- Tags: `gems::<topic>`, `gems::level-1..3`, `gems::<type>` (trap, debug, derive…), `gems::rapid-fire`. Filter with, e.g., `tag:gems::debug` for a debugging-only session.

## Open question banks
Each links to its original source. More in the [Interview prep section of the cheatsheet library](../resources/cheatsheet-library.md#09-interview-prep):

| File | Best for |
|---|---|
| [BOOK-Deep-Learning-Interviews-Kashani.pdf](https://arxiv.org/abs/2201.00650) | Hundreds of solved math/DL problems (info theory, Bayesian, backprop, CNNs). Best for math depth. |
| [ML-Interviews-Book-ChipHuyen-Questions.md](https://huyenchip.com/ml-interviews-book/) | Chip Huyen's question chapters: math, stats, ML, DL, training (no answers, which makes it good self-test material). |
| [DS-Interviews-Theory-alexeygrigorev.md](https://github.com/alexeygrigorev/data-science-interviews/blob/master/theory.md) / [Technical](https://github.com/alexeygrigorev/data-science-interviews/blob/master/technical.md) | Crisp screen-round answers, plus SQL/coding screen questions. |
| [ML-Questions-andrewekhalel.md](https://github.com/andrewekhalel/MLQuestions) | Big-tech style ML/CV questions with answers. |
| [ML-Interview-khangich.md](https://github.com/khangich/machine-learning-interview) | Big-tech ML interview loop overview and design case studies. |
| [ML-System-Design-alirezadir.md](https://github.com/alirezadir/Machine-Learning-Interviews/blob/main/src/MLSD/ml-system-design.md) | ML system design template and worked examples. |
| [LLM-Interview-QA-Hub-KalyanKS.md](https://github.com/KalyanKS-NLP/LLM-Interview-Questions-and-Answers-Hub), [LLM-Interview-Questions-llmgenai.md](https://github.com/llmgenai/LLMInterviewQuestions), [LLMs-Interview-Questions-Devinterview.md](https://github.com/Devinterview-io/llms-interview-questions) | Broad LLM/GenAI question lists (breadth check). |
| [CV-Interview-Questions-Devinterview.md](https://github.com/Devinterview-io/computer-vision-interview-questions) | CV breadth check. |
| [DS-Interview-QA-youssefHosni.md](https://github.com/youssefHosni/Data-Science-Interview-Questions-Answers) | Index of DS/ML Q&A collections. |

## Online gems worth bookmarking
| Resource | Why it's a gem |
|---|---|
| [Hamel Husain — Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) | How practitioners actually build LLM evals. Interviewers increasingly ask exactly this. |
| [Anthropic — Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | The workflow vs agent vocabulary used in GenAI design rounds. |
| [Chip Huyen — Building a GenAI platform](https://huyenchip.com/2024/07/25/genai-platform.html) | One-page architecture for LLM system-design answers. |
| [kipply — Transformer inference arithmetic](https://kipp.ly/transformer-inference-arithmetic/) and the [JAX scaling book](https://jax-ml.github.io/scaling-book/) | The source for every KV-cache, FLOPs and latency question. |
| [Karpathy — A recipe for training neural nets](https://karpathy.github.io/2019/04/25/recipe/) and the [Google tuning playbook](https://github.com/google-research/tuning_playbook) | The debugging-round canon. |
| [Eugene Yan — LLM patterns](https://eugeneyan.com/writing/llm-patterns/) and [system design for discovery](https://eugeneyan.com/writing/system-design-for-discovery/) | Applied patterns with production numbers. |
| [Evan Miller — How not to run an A/B test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html) | The peeking trap in one page. |
| [Simon Willison — The lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) and [OWASP LLM Top 10](https://genai.owasp.org/llm-top-10/) | The security vocabulary for agent design rounds. |
| [Karpathy CVPR'21 keynote (Tesla data engine)](https://www.youtube.com/watch?v=g6bOwQdCJrc) | The reference answer for "design a data engine for a fleet". |
| [Sebastian Raschka — Machine Learning Q and AI](https://sebastianraschka.com/books/ml-q-and-ai/) | 30 deep "why" questions with free chapters online. |
