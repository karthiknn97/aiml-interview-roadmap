# LLMs and agents cheatsheet

One dense page of the LLM and agentic-AI topics that come up in applied AI/ML engineer interviews: transformer internals, training and alignment, inference and serving, RAG, evaluation, agents, orchestration, harnesses, context engineering, memory and security.

Each section ends with the papers to read. Explainers for every topic are in the [online references](../resources/online-references.md#llm-and-agentic-ai-deep-dive); all LLM and agent links are in the [cheatsheet library](../resources/cheatsheet-library.md#06-nlp-and-llms).

**Contents:** [Transformer](#1-transformer-internals) · [Numbers](#2-numbers-to-know) · [Training](#3-pretraining-and-scaling) · [Fine-tuning](#4-fine-tuning-and-alignment) · [Decoding](#5-decoding) · [Serving](#6-inference-and-serving) · [RAG](#7-rag) · [Evals](#8-evaluation) · [Agents](#9-agents-and-workflow-patterns) · [Tools and protocols](#10-tools-mcp-and-a2a) · [Orchestration](#11-orchestration-and-multi-agent) · [Harness and context](#12-harness-and-context-engineering) · [Memory](#13-memory) · [Security](#14-security-and-guardrails) · [Quick-fire Q&A](#15-quick-fire-interview-answers)

---

## 1. Transformer internals

```
tokens → embedding (V×d) → L × [ x + Attn(RMSNorm(x)) ;  x + FFN(RMSNorm(x)) ] → RMSNorm → LM head (d×V) → softmax
Attention(Q, K, V) = softmax(QKᵀ / √d_k + causal_mask) · V        cost: O(n²·d) compute, O(n²) scores
```

| Piece | What to say | Why it matters |
|---|---|---|
| Tokenization | BPE / SentencePiece merges frequent byte pairs; ~0.75 English words per token | Cost, context limits, odd arithmetic and spelling behaviour |
| Scaling by √d_k | Keeps dot-product variance ~1 so softmax doesn't saturate | Classic "why" question |
| MHA → MQA → GQA | Many query heads share 1 (MQA) or g (GQA) key/value heads | Shrinks the KV cache by `n_heads / n_kv_heads` with little quality loss |
| RoPE | Rotate each (q, k) dimension pair by angle `m·θ_i`, `θ_i = 10000^(−2i/d)` | q·k depends only on relative position; extend context with NTK/YaRN scaling |
| Pre-norm + RMSNorm | Normalise before each sub-layer; RMSNorm drops the mean | Stable deep training; cheaper than LayerNorm |
| SwiGLU FFN | `(xW₁ ⊙ SiLU(xW₃))W₂`, hidden ≈ 8/3·d | Standard in LLaMA-style models |
| FlashAttention | Tiled, fused exact attention kept in on-chip SRAM | Same result, far less memory traffic, O(n) memory |
| MoE | Router sends each token to top-k of E expert FFNs; aux loss balances load | More parameters at the same FLOPs per token (Mixtral: 47 B total, ~13 B active) |
| Encoder vs decoder | BERT (bidirectional, MLM) for embeddings/classification; GPT (causal) for generation; T5 (enc-dec) for seq2seq | Pick the family for the task |

📄 [Transformer](https://arxiv.org/abs/1706.03762) · [RoPE](https://arxiv.org/abs/2104.09864) · [GQA](https://arxiv.org/abs/2305.13245) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Mixtral](https://arxiv.org/abs/2401.04088)

## 2. Numbers to know

| Quantity | Formula | Worked example |
|---|---|---|
| Parameters (dense) | `≈ 12·L·d²` + embeddings `V·d` | L = 32, d = 4096 → ~6.4 B + 0.13 B per embedding matrix ≈ 7 B |
| Weight memory | `params × bytes` | 7 B: FP16 14 GB · INT8 7 GB · INT4 ~3.5 GB |
| KV cache per token | `2 · L · n_kv_heads · d_head · bytes` | 7 B MHA, FP16: 2·32·32·128·2 = 0.5 MB/token → 2 GB for one 4k sequence |
| Training compute | `≈ 6·N·D` FLOPs (N params, D tokens) | 7 B × 2 T tokens ≈ 8.4·10²² FLOPs |
| Inference compute | `≈ 2·N` FLOPs per generated token | Why decode is memory-bound: tiny FLOPs, all weights read every step |
| Full fine-tune memory | `≈ 16 bytes/param` with Adam + mixed precision | 7 B → ~112 GB before activations; hence LoRA/QLoRA |
| Decode speed ceiling | `memory bandwidth / bytes of weights` | 7 B FP16 on ~2 TB/s → ~140 tokens/s at batch 1 |

## 3. Pretraining and scaling

- **Objective:** next-token cross-entropy; perplexity = `exp(loss)`.
- **Scaling laws:** loss falls as a power law in N, D and compute. **Chinchilla:** compute-optimal ≈ **20 tokens per parameter**. Modern models train far past this (over-training) because inference cost depends on N, not D.
- **Data:** dedup, quality filtering, mixture weights; contamination checks against benchmarks.
- **Pipeline:** pretrain → SFT (instructions) → preference tuning (RLHF/DPO) → optionally RL with verifiable rewards for reasoning.
- **Emergent reasoning:** chain-of-thought prompting, then test-time compute (sample more, verify, think longer). DeepSeek-R1 got long reasoning from pure RL (GRPO) with rule-based rewards.

📄 [Kaplan scaling](https://arxiv.org/abs/2001.08361) · [Chinchilla](https://arxiv.org/abs/2203.15556) · [CoT](https://arxiv.org/abs/2201.11903) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [Test-time compute survey](https://arxiv.org/abs/2501.02497)

## 4. Fine-tuning and alignment

| Method | Core idea | Remember |
|---|---|---|
| **SFT** | Cross-entropy on (prompt, response), loss on response tokens only | Teaches format and style; quality of data > quantity |
| **LoRA** | `W' = W + (α/r)·B·A`, B∈ℝ^{d×r} (init 0), A∈ℝ^{r×k}; W frozen | Trains `r(d+k)` params per matrix (<1 %); merge into W at inference → zero latency cost |
| **QLoRA** | 4-bit NF4 frozen base + double quantization + paged optimizers; LoRA in BF16 | Fine-tune a 65 B model on one 48 GB GPU |
| **RLHF (PPO)** | Train reward model on preference pairs; maximise `E[r] − β·KL(π‖π_ref)` | KL term stops reward hacking and drift; needs 4 models (policy, ref, reward, value) |
| **DPO** | `−log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)])` | No reward model, no sampling; just a classification-style loss on pairs |
| **GRPO** | Sample G answers per prompt; advantage = `(rᵢ − mean)/std` within the group | No value network; works with verifiable rewards (math, code) |
| **Distillation** | Student matches teacher logits or teacher-generated data | Small fast models; the usual route to on-device |

**When to fine-tune vs RAG vs prompt:** prompt first; RAG for knowledge that changes or must be cited; fine-tune for behaviour, format, latency (smaller model) or domain style. They combine.

📄 [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [PEFT survey](https://arxiv.org/abs/2403.14608) · [RL for LLMs survey](https://arxiv.org/abs/2507.04136)

## 5. Decoding

| Strategy | How | Use |
|---|---|---|
| Greedy | argmax each step | Deterministic extraction; can loop |
| Beam search | Keep top-B partial sequences | Translation, short outputs; bland for open text |
| Temperature | `pᵢ ∝ exp(zᵢ / T)` | T < 1 sharper, T > 1 more diverse; T → 0 is greedy |
| Top-k / top-p | Sample from the k best, or the smallest set with cumulative prob ≥ p | Default for chat (e.g. T 0.7, p 0.9) |
| Structured output | Constrain logits to a JSON schema / grammar | Guaranteed parseable tool calls |
| Self-consistency | Sample several CoT answers, majority vote | Cheap accuracy gain on reasoning |

## 6. Inference and serving

- **Two phases:** *prefill* processes the prompt in parallel (compute-bound, sets **TTFT**); *decode* emits one token at a time (memory-bandwidth-bound, sets **TPOT / inter-token latency**).
- **KV cache** avoids recomputing past keys/values; it is the main memory consumer at long context or large batch.
- **PagedAttention (vLLM):** KV cache in fixed-size blocks like OS pages → near-zero fragmentation, prefix sharing, bigger batches.
- **Continuous batching:** add and remove requests every step instead of waiting for the whole batch.
- **Speculative decoding:** a small draft model proposes k tokens; the large model verifies them in one pass; rejection sampling keeps the output distribution **identical**.
- **Quantization:** weight-only INT8/INT4 (GPTQ, AWQ) for memory; FP8 for compute. AWQ protects the ~1 % salient channels found from activations.
- **Other levers:** prefix/prompt caching, chunked prefill, tensor/pipeline parallelism, smaller or distilled model, routing easy queries to cheap models.

📄 [vLLM](https://arxiv.org/abs/2309.06180) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [Efficient inference survey](https://arxiv.org/abs/2404.14294)

## 7. RAG

```
INDEX:  docs → parse/clean → chunk (200–800 tokens, overlap) → embed → vector index (+ BM25 index, metadata, ACLs)
QUERY:  question → (rewrite / HyDE / decompose) → hybrid retrieve top-50 → rerank (cross-encoder) → top-5 → prompt with citations → answer
```

| Topic | Key facts |
|---|---|
| ANN indexes | **HNSW:** layered graph, high recall, memory-heavy. **IVF-PQ:** cluster + compress vectors, small memory, lower recall. Flat for < ~100 k vectors |
| Hybrid search | BM25 catches exact terms (IDs, names); dense catches paraphrase. Fuse with **RRF**: `score = Σ 1/(60 + rank)` |
| Reranking | Bi-encoder retrieves fast; cross-encoder scores (query, chunk) jointly, more accurate, run on top-k only |
| Chunking | Too small loses context, too big dilutes the embedding. Add titles/headers; contextual retrieval prepends a chunk summary |
| Long context | Models use the start and end best ("lost in the middle"), so put the best chunks at the edges |
| GraphRAG | Build an entity graph + community summaries; good for global "what are the themes" questions |
| Agentic RAG | Agent decides when/what to retrieve, iterates, checks sufficiency |
| Metrics | Retrieval: recall@k, MRR, nDCG. Generation: faithfulness/groundedness, answer relevance, context precision/recall (RAGAS) |

**Debug order:** is the answer in the corpus? → was it retrieved (recall@k)? → did it survive reranking? → did the model use it (faithfulness)?

📄 [RAG](https://arxiv.org/abs/2005.11401) · [RAG survey](https://arxiv.org/abs/2312.10997) · [Lost in the middle](https://arxiv.org/abs/2307.03172) · [GraphRAG](https://arxiv.org/abs/2404.16130) · [RAGAS](https://arxiv.org/abs/2309.15217)

## 8. Evaluation

- **Start with error analysis:** read ~100 real traces, label failure modes, then build evals for the top failures.
- **Eval types:** code assertions (format, schema, regex) → reference-based (exact match, F1) → **LLM-as-judge** with a rubric → human review.
- **LLM-as-judge biases:** position, verbosity, self-preference. Mitigate: swap order, binary pass/fail with a rubric, few-shot examples, measure agreement with human labels (Cohen's κ).
- **Benchmarks:** MMLU (knowledge), GSM8K/MATH (reasoning), HumanEval/SWE-bench (code), MT-Bench/Arena (chat). Watch for contamination.
- **Online:** thumbs up/down, edit rate, task completion, A/B tests; trace everything (LangSmith, Langfuse, Phoenix).
- **Agent evals:** task success, **trajectory** (right tools, right order), tool-call accuracy, steps/cost/latency per task, and **pass^k** (succeeds on all k tries, from τ-bench) for reliability.

📄 [LLM-as-a-judge (MT-Bench)](https://arxiv.org/abs/2306.05685) · [LLM-as-a-judge survey](https://arxiv.org/abs/2411.15594) · [RAG evaluation survey](https://arxiv.org/abs/2504.14891) · [τ-bench](https://arxiv.org/abs/2406.12045)

## 9. Agents and workflow patterns

**Agent = an LLM using tools in a loop, deciding its own next step, until a stop condition.** A **workflow** follows a path fixed in code. Use the simplest thing that works.

```
while not done and steps < max_steps:
    response = llm(system + context + tool_schemas)
    if response.tool_calls:  results = [run(t) for t in response.tool_calls]; context += results   # observe
    else:                    done = True                                                       # final answer
```

| Pattern | Shape | Use when |
|---|---|---|
| Prompt chaining | Fixed sequence of LLM calls with checks between | Task splits cleanly into steps |
| Routing | Classifier sends input to a specialised prompt/model | Distinct input types; cheap model for easy cases |
| Parallelization | Sectioning (split work) or voting (same task N times) | Speed, or confidence via agreement |
| Orchestrator-workers | LLM plans sub-tasks dynamically and delegates | Sub-tasks unknown in advance (coding, research) |
| Evaluator-optimizer | One LLM generates, another critiques, loop | Clear criteria, iterative improvement helps |
| ReAct | Interleave Thought → Action → Observation | Default single-agent loop |
| Reflexion | Store verbal self-critique of failures, retry | Tasks with a success signal (tests) |
| Plan-and-execute / ToT | Plan first, or search over a tree of thoughts | Long or branching tasks |

📄 [ReAct](https://arxiv.org/abs/2210.03629) · [Reflexion](https://arxiv.org/abs/2303.11366) · [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [Toolformer](https://arxiv.org/abs/2302.04761) · [Agent survey](https://arxiv.org/abs/2308.11432)

## 10. Tools, MCP and A2A

- **Function calling:** you send JSON-schema tool definitions; the model returns `{name, arguments}`; **your code** executes and appends the result; the model continues. The model never runs anything itself.
- **Good tools:** few, clearly named, distinct; descriptive parameters; return concise, high-signal output (not raw dumps); helpful error messages the model can act on; paginate/truncate.
- **MCP (Model Context Protocol):** standard way to plug tools and data into any agent. *Host* (the app) runs one *client* per *server*. Servers expose **tools** (actions), **resources** (read-only data) and **prompts** (templates). JSON-RPC 2.0 over stdio (local) or Streamable HTTP (remote).
- **A2A (Agent2Agent):** agent ↔ agent. Each agent publishes an **agent card** (skills, endpoint, auth); work is a **task** with messages and artifacts. **MCP = agent-to-tool, A2A = agent-to-agent.**

## 11. Orchestration and multi-agent

| Topology | How | Trade-off |
|---|---|---|
| Single agent + tools | One loop, many tools | Simplest; degrades with too many tools or very long context |
| Supervisor / orchestrator-worker | Lead agent delegates to sub-agents with clean contexts, merges results | Parallel and broad (research); far more tokens (Anthropic reports ~15× a chat) |
| Hierarchical | Supervisors of supervisors | Large tasks; harder to debug |
| Handoff / swarm | Agents pass control to each other (OpenAI SDK handoffs) | Natural for customer-service style routing |
| Debate / critic | Agents argue or review each other | Quality on hard reasoning; cost |

**Counterpoint (Cognition):** parallel sub-agents that don't share full context make conflicting decisions; for tightly coupled work (coding) prefer one agent with good context management.

**Graph frameworks (LangGraph):** nodes = steps, edges = control flow, shared typed **state**; a **checkpointer** saves state after every step → durable execution, resume after crash, time travel, and **interrupts** for human approval.

📄 [AutoGen](https://arxiv.org/abs/2308.08155) · [Multi-agent survey](https://arxiv.org/abs/2402.01680)

## 12. Harness and context engineering

**Harness = everything around the model:** the loop, tool set, context assembly, permissions and sandbox, state persistence, retries/timeouts, budgets, logging/tracing. Same model, different harness → very different results (SWE-agent's agent-computer interface showed this).

| Technique | What it does |
|---|---|
| Context engineering | Treat context as a scarce budget: the smallest set of high-signal tokens for the next step |
| Compaction | Summarise old turns when near the limit; keep decisions, open issues, file paths |
| Tool-result clearing | Drop bulky old tool outputs once used |
| Structured note-taking | Agent writes a progress/notes file outside the context and re-reads it |
| Sub-agents | Explore in a fresh context, return a short summary to the parent |
| Just-in-time retrieval | Keep references (paths, IDs) and load content only when needed |
| KV-cache-friendly prompts | Stable prefix, append-only history, deterministic serialisation → cache hits cut cost and latency (Manus) |
| Mask, don't remove tools | Constrain tool choice via logits rather than changing the tool list mid-run (keeps the cache valid) |
| Long-running agents | Initialiser sets up env + feature list; each session does one increment, runs tests, commits, updates a progress file |
| Sandboxing | File-system and network isolation so the agent can act autonomously with less approval friction |

📄 [SWE-agent](https://arxiv.org/abs/2405.15793) · [SWE-bench](https://arxiv.org/abs/2310.06770)

## 13. Memory

| Type | Holds | Typical implementation |
|---|---|---|
| Short-term / working | Current conversation and scratchpad | Context window + thread state (checkpointer) |
| Semantic | Facts about the user or world | Extracted facts in a vector store or knowledge graph |
| Episodic | Past experiences and outcomes | Logged trajectories, retrieved as few-shot examples |
| Procedural | How to behave | System prompt / rules the agent can update |

- **Write path:** extract salient facts → **consolidate** against existing memories (add / update / delete / no-op, as in Mem0) → store with timestamps.
- **Read path:** score by **relevance + recency + importance** (Generative Agents); temporal knowledge graphs (Zep) handle facts that change over time.
- **MemGPT:** OS-style virtual memory: the model pages data between main context and archival/recall storage with function calls.
- **Pitfalls:** stale or contradictory memories, privacy (PII retention), memory poisoning via injected content.

📄 [MemGPT](https://arxiv.org/abs/2310.08560) · [Generative Agents](https://arxiv.org/abs/2304.03442) · [CoALA](https://arxiv.org/abs/2309.02427) · [Memory survey](https://arxiv.org/abs/2404.13501) · [Mem0](https://arxiv.org/abs/2504.19413) · [Zep](https://arxiv.org/abs/2501.13956)

## 14. Security and guardrails

- **Prompt injection** (OWASP LLM01): *direct* (user) or *indirect* (instructions hidden in web pages, documents, emails, tool outputs). No complete fix exists; design so a hijacked model can do little harm.
- **Dangerous combination:** private data access + untrusted content + a way to send data out. Remove at least one leg.
- **Defences:** least-privilege, scoped tools; human approval for consequential actions; sandboxed execution; treat model output as untrusted (validate, escape, parameterise); separate privileged and quarantined LLMs; input/output classifiers; rate and spend limits.
- **Other OWASP LLM risks:** sensitive information disclosure, supply chain, data and model poisoning, improper output handling, **excessive agency**, system prompt leakage, vector and embedding weaknesses, misinformation, unbounded consumption.
- **Guardrail layers:** input (PII, jailbreak, topic) → retrieval (ACL filtering per user) → output (groundedness, toxicity, schema) → action (allow-list, approval).

---

## 15. Quick-fire interview answers

1. **Why is decode slow even on a big GPU?** Each token reads all weights and the KV cache from memory for very little compute, so it is bandwidth-bound. Batch more requests, quantize, or use speculative decoding.
2. **How much KV cache for Llama-2-7B at 4k context, batch 8?** 0.5 MB/token × 4096 × 8 ≈ 16 GB in FP16. GQA with 8 KV heads would cut it 4×.
3. **LoRA rank: what does it trade?** Higher r = more capacity and memory; r 8–16 is typical. Apply to attention and MLP projections for best results.
4. **DPO vs PPO?** DPO is simpler and stable (offline pairs, no reward model). PPO/GRPO can exploit online exploration and verifiable rewards, which matters for reasoning.
5. **RAG answers are wrong. Where do you start?** Measure retrieval recall@k on a labelled set first; most failures are retrieval, not generation.
6. **Hybrid search, why?** Dense embeddings miss exact identifiers and rare terms; BM25 misses paraphrases. RRF fusion gets both.
7. **When is an agent the wrong choice?** When the steps are known: a workflow is cheaper, faster, easier to test. Agents add latency, cost and compounding errors.
8. **How do you stop an agent looping?** Max steps and budget, detect repeated tool calls, better tool errors, explicit stop criteria, and evaluator checks.
9. **MCP vs function calling?** Function calling is the model API mechanism; MCP is a protocol so any host can discover and call tools from any server without custom glue.
10. **How do you give an agent long-term memory?** Extract and consolidate facts after each session, store with metadata and timestamps, retrieve by relevance + recency, and let the user view and delete them.
11. **The context window fills up mid-task. Options?** Compact (summarise), clear old tool results, write notes to a file, hand sub-tasks to sub-agents, retrieve just in time.
12. **How do you evaluate an agent?** A task set with checkable outcomes; score success, trajectory and cost; run several times and report pass^k; trace every run and do error analysis.
13. **How do you defend a browsing agent against prompt injection?** Least privilege, no secrets in context, approval before sending data or acting externally, treat page content as data, and monitor tool calls.
14. **Multi-agent or single agent?** Multi-agent for broad, parallel, loosely coupled work (research); single agent with good context management for tightly coupled work (coding).

---

*Part of [aiml-interview-roadmap](../README.md). Content CC BY-SA 4.0. Corrections welcome via an issue or pull request.*
