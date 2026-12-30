# Flashcards — 05 NLP, LLMs, RAG & Agents
Answer out loud first, then check. Mark the ones you hesitate on in your gap log ([template](../templates/gap-log.md)).

**Q:** How does BPE tokenization work, and why use subword tokenization at all?
**A:** Start from characters or bytes and repeatedly merge the most frequent adjacent pair until the vocabulary reaches its target size. Subwords balance vocabulary size against sequence length, avoid out-of-vocabulary tokens (byte-level BPE covers any string), and share roots across words. WordPiece (BERT) merges by likelihood instead of frequency; SentencePiece/Unigram (T5, Llama) works on raw text that includes spaces.

**Q:** What tokenization quirks cause LLM failures?
**A:** Character-level tasks (counting letters, reversing strings), arithmetic on multi-digit tokens, non-English text using 2–4× more tokens (higher cost and lower quality), leading-space and whitespace sensitivity, and glitch tokens. Cost and context limits are counted in tokens, not words (≈ 0.75 words per token in English).

**Q:** Static vs contextual embeddings.
**A:** Static embeddings (word2vec skip-gram/CBOW with negative sampling, GloVe) give one vector per word type, so "bank" is ambiguous. Contextual embeddings (ELMo, BERT, GPT hidden states) depend on the surrounding text. Sentence embeddings (SBERT, E5, BGE) are trained contrastively for retrieval and similarity.

**Q:** Walk through one Transformer decoder block.
**A:** x → RMSNorm/LayerNorm → masked multi-head self-attention (+RoPE on Q and K) → residual add → norm → feed-forward MLP (SwiGLU, usually 4× hidden or 8/3× with GLU) → residual add. Modern models use pre-norm. A causal mask prevents attending to future tokens. The final norm feeds the LM head, which is often tied to the input embeddings.

**Q:** Why scale by √d_k, and why have multiple heads?
**A:** For random q, k the dot product has variance d_k. Without scaling, the softmax saturates into near one-hot outputs with tiny gradients. Multiple heads attend to different subspaces and relations (syntax, coreference, position) in parallel at the same total cost.

**Q:** Absolute vs relative position encodings — what is RoPE?
**A:** Sinusoidal or learned absolute embeddings are added to the inputs. RoPE rotates query and key vectors by position-dependent angles, so q·k depends only on relative position. It extrapolates better and can be extended to longer contexts with position interpolation, NTK scaling or YaRN. ALiBi adds a linear distance bias to attention scores instead.

**Q:** What is the complexity of self-attention, and how do you handle long context?
**A:** O(n²·d) time and O(n²) memory for the attention scores. Mitigations: FlashAttention (exact, IO-aware tiling, avoids storing the n² matrix), sliding-window or sparse attention, GQA/MQA (smaller KV cache), RoPE scaling, state-space models (Mamba) or hybrids, and retrieval in place of a huge context.

**Q:** What is the KV cache, and how large is it?
**A:** During autoregressive decoding the keys and values of past tokens are cached so each new token costs O(n) instead of recomputing everything. Size = 2 · layers · kv_heads · head_dim · seq_len · batch · bytes per element. It dominates serving memory, which is why GQA, MQA, PagedAttention and KV quantization exist.

**Q:** MHA vs MQA vs GQA.
**A:** Multi-head attention (MHA) gives every head its own K and V. Multi-query attention (MQA) shares one K/V across all query heads, giving the smallest cache at a slight quality cost. Grouped-query attention (GQA) shares K/V within groups of heads, a middle ground used by Llama 2/3 70B and Mistral.

**Q:** Encoder-only vs decoder-only vs encoder-decoder.
**A:** Encoder-only models (BERT, RoBERTa) use masked language modelling with bidirectional attention; they are best for classification, NER and embeddings. Decoder-only models (GPT, Llama) use next-token prediction with causal attention; they are best for generation and in-context learning, and are dominant today. Encoder-decoder models (T5, BART) use span corruption or denoising and suit translation and summarization.

**Q:** What do the Chinchilla scaling laws say?
**A:** For a fixed compute budget C ≈ 6·N·D, the model size N and training tokens D should scale roughly equally: about 20 tokens per parameter is compute-optimal. In practice models are now "over-trained" (Llama 3 8B saw 15T tokens) because inference cost favours smaller models trained longer.

**Q:** Describe the LLM training pipeline.
**A:** 1) Pretraining with next-token prediction on trillions of filtered, deduplicated tokens. 2) Supervised fine-tuning on instruction→response pairs. 3) Preference alignment: RLHF (train a reward model, then PPO with a KL penalty to the SFT policy) or DPO/IPO/KTO directly on preference pairs, or GRPO / RL from verifiable rewards for reasoning. Optionally, safety tuning and distillation.

**Q:** RLHF with PPO vs DPO.
**A:** RLHF trains a reward model on human preference pairs, then optimizes the policy with PPO to maximize reward minus β·KL to the reference model. It is complex, unstable and needs 4 models in memory. DPO derives a closed-form loss on (chosen, rejected) pairs that implicitly optimizes the same objective, with no reward model or RL loop. It is simpler, more stable and cheaper, but offline only.

**Q:** Name the decoding strategies and when you'd use each.
**A:** Greedy is deterministic and repetitive. Beam search maximizes likelihood and suits translation, but is bland for open-ended text. Temperature scales the logits (T < 1 is sharper). Top-k sampling keeps the k most likely tokens; top-p (nucleus) keeps the smallest set with cumulative probability ≥ p. Add repetition and frequency penalties as needed. Use T ≈ 0 for extraction, code and tool calls; use T ≈ 0.7–1.0 with top-p 0.9 for creative text.

**Q:** In-context learning vs fine-tuning — how do you decide?
**A:** Prefer prompting plus few-shot examples, then RAG, before fine-tuning. Fine-tune when you need a consistent format or style, domain-specific behaviour, lower latency or cost (a smaller model), or a task too complex to fit in the prompt. Fine-tuning is not a good way to inject frequently changing facts; use RAG for that.

**Q:** Name prompting techniques that improve reasoning or reliability.
**A:** Clear instructions, a role, delimiters and an output schema; few-shot exemplars; chain-of-thought ("think step by step" or reasoning models); self-consistency (sample several answers and take a majority vote); decomposition (least-to-most, plan-and-solve); ReAct (interleaved reasoning and tool calls); self-critique and reflection; and structured output via JSON schema or constrained decoding.

**Q:** What are hallucinations and how do you mitigate them?
**A:** Fluent but unsupported or false outputs. Mitigate with RAG grounding plus citations, instructions to answer only from the provided context or say "I don't know", lower temperature, verification passes (self-check, an NLI groundedness model), tool use for facts and calculations, fine-tuning on refusals, and evaluating faithfulness explicitly.

**Q:** Draw a production RAG pipeline.
**A:** Ingestion: parse (PDF, HTML, tables) → clean → chunk (semantic or recursive, ~200–800 tokens with overlap, plus metadata) → embed → index (vector DB + BM25). Query: rewrite or expand (HyDE, multi-query) → hybrid retrieval (dense + sparse, fused with RRF) → re-rank with a cross-encoder → assemble context (dedup, order, respect the token budget) → LLM with a citation prompt → guardrails → logging and evaluation.

**Q:** How do you choose chunk size and strategy?
**A:** Small chunks give precise retrieval but lose context; large chunks keep context but dilute the embedding and waste tokens. Use structure-aware splitting (headings, sections), overlap of 10–20%, parent-document or "small-to-big" retrieval (retrieve small chunks, return the larger parent), and enrich chunks with titles or summaries. Tune empirically on a retrieval eval set.

**Q:** Why use hybrid search and re-ranking?
**A:** Dense embeddings capture semantics but miss exact terms (IDs, part numbers, acronyms). BM25 catches those. Combine them with Reciprocal Rank Fusion. A cross-encoder re-ranker jointly encodes (query, doc) and is far more accurate than bi-encoder similarity but slower, so apply it to the top 50–100 candidates only.

**Q:** Name ANN index types and their trade-offs.
**A:** Flat: exact, O(n). IVF: clusters, searches only nprobe lists, fast with a recall trade-off. HNSW: a hierarchical graph with high recall and speed but more memory, and a common default. PQ: compresses vectors into codes, saving memory at some accuracy cost. IVF-PQ is used at billion scale. Tune recall@k against latency.

**Q:** How do you evaluate a RAG system?
**A:** Evaluate retrieval separately: recall@k, MRR and nDCG on a labelled query→relevant-chunk set. Evaluate generation for faithfulness/groundedness (is every claim supported by the context?), answer relevance and correctness against references, and citation accuracy. Tools include RAGAS, TruLens, DeepEval, LLM-as-judge with a rubric (calibrated against human labels) and online thumbs/feedback. Keep a regression test set.

**Q:** What are the pitfalls of LLM-as-a-judge?
**A:** Position bias (prefers the first answer, so swap order), verbosity bias, self-preference (favours its own model family), weak at math and fact-checking, and prompt sensitivity. Mitigate with clear rubrics, pairwise comparisons with order swapping, reference answers, a different judge model, and validating agreement with humans.

**Q:** LoRA and QLoRA — how do they work?
**A:** LoRA freezes W and learns a low-rank update ΔW = BA (r ≪ d, B initialized to 0), scaled by α/r, usually on attention and MLP projections. That is <1% of parameters trainable, and many adapters can be swapped on one base model. QLoRA also quantizes the frozen base to 4-bit NF4 with double quantization and paged optimizers, so a 65B model can be fine-tuned on a single 48 GB GPU.

**Q:** Quantization for LLM inference: what are GPTQ, AWQ and GGUF?
**A:** All are post-training weight quantization to 4–8 bit. GPTQ minimizes layer reconstruction error using second-order information. AWQ protects salient weight channels identified from activation magnitudes. GGUF is the llama.cpp file format for CPU and Apple-silicon inference with k-quants. Also FP8 (H100) and SmoothQuant for W8A8. Expect a small quality drop and big memory and speed gains.

**Q:** What makes LLM serving fast (vLLM/TGI)?
**A:** Continuous (in-flight) batching, PagedAttention (the KV cache in pages, avoiding fragmentation), prefix caching, speculative decoding (a small draft model proposes tokens, the big model verifies them in one pass), quantization, tensor parallelism, FlashAttention kernels and streaming. Watch time-to-first-token (prefill, compute-bound), inter-token latency (decode, memory-bandwidth-bound) and throughput in tokens per second.

**Q:** What is an LLM agent? Explain the ReAct loop.
**A:** An LLM in a loop that decides on actions: Thought → Action (tool call with arguments) → Observation (tool result) → ... → Final Answer. Components: tools with clear schemas, memory (short-term context plus long-term store), planning (plan-and-execute, reflection), and stopping criteria. Frameworks include LangGraph, the OpenAI Agents SDK, AutoGen, CrewAI and Semantic Kernel. MCP standardizes how tools and context are exposed to models.

**Q:** What are common agent failure modes and their mitigations?
**A:** Infinite loops, wrong tool or argument hallucination, error cascades, context overflow, prompt injection via tool outputs, and runaway cost. Mitigate with max-step and budget limits, schema validation and retries, a deterministic workflow where possible (agents only where needed), sandboxing and least privilege, human-in-the-loop for risky actions, tracing (LangSmith, OpenTelemetry) and per-step evaluations.

**Q:** What are prompt injection and jailbreaks, and what are the defences?
**A:** Direct injection is the user overriding instructions; indirect injection is malicious instructions hidden in retrieved documents or tool outputs. Defences: treat model output as untrusted, separate system and user/data channels, allow-list tools, apply least privilege, require human approval for side effects, add input/output classifiers (Llama Guard and similar), never put secrets in prompts, and red-team.

**Q:** How do multimodal LLMs (VLMs) work?
**A:** A vision encoder (CLIP/SigLIP ViT) produces image patch embeddings. A projector (MLP or Q-Former) maps them into the LLM's token space, and the LLM attends over image and text tokens together. Training: align the projector on caption pairs, then visual instruction tuning (LLaVA recipe). Higher-resolution tiling improves OCR and detail. Examples: GPT-4o, Gemini, Qwen-VL, LLaVA.

**Q:** How do you reduce LLM application cost and latency?
**A:** Route easy queries to small models (cascades), cache answers (exact and semantic), cache prompts and prefixes, shorten prompts and retrieved context, stream output, batch offline jobs, distil or fine-tune a small model for narrow tasks, quantize, use structured output to avoid retries, and track tokens per request.
