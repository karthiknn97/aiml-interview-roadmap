# Interview Gems — NLP & LLM Fundamentals
> How interviewers probe this topic
- **Back-of-envelope math is the filter.** Expect to count parameters, FLOPs, KV-cache bytes and tokens/s on a whiteboard. Candidates who can only define terms are screened out quickly.
- **"Why" chains.** A definition is followed by "derive it", then "what breaks if…", then "how did you debug it in practice". Examples: DPO from the RLHF objective, the load-balancing loss, the causal mask.
- **Typical rounds:** LLM fundamentals or ML depth (45–60 min), a "paper discussion" (recent: GRPO/R1, MoE, long context), and a debugging scenario from training or serving.
- **Red flags:** saying MoE makes inference "8× cheaper", treating perplexity as comparable across tokenizers, not knowing that decode is memory-bound, "the KL term is just regularization", and trusting needle-in-a-haystack as proof of long-context ability.

---

## Classic NLP that is still asked

### L-01. Your dense retriever loses to BM25 on an internal parts catalogue. Why does that happen, and what is BM25 actually doing?  `★★☆` `trap`
**Why it's asked:** Tests whether you see embeddings as a tool with failure modes rather than a strict upgrade.
**Strong answer:**
- BM25 score = Σ_t IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl)), with k1 ≈ 1.2–2 and b ≈ 0.75. Term frequency **saturates** (unlike raw TF-IDF) and long documents are length-normalised.
- Dense encoders compress text into one vector trained on general web pairs. Rare exact strings (part numbers, error codes, new acronyms) are out of distribution and fall into the same region of embedding space.
- BEIR showed BM25 is a strong zero-shot baseline that beats many dense retrievers out of domain.
- Fix: hybrid retrieval (RRF), fine-tune the embedder on in-domain pairs with hard negatives, or use learned sparse retrieval (SPLADE).
**Follow-ups:**
- Why does TF saturate? → After a few mentions, extra repetitions add little evidence of relevance and are easy to spam.
- When is TF-IDF plus a linear model still the right answer? → Small labelled data, a need for interpretability, latency under 1 ms, or as a baseline before an LLM.
**Trap:** "Embeddings understand semantics, so they are always better." That fails on lexical and out-of-distribution queries.
**Source:** https://arxiv.org/abs/2104.08663

### L-02. Derive the skip-gram negative-sampling (SGNS) objective. Why raise unigram counts to the 3/4 power, and what does SGNS implicitly factorise?  `★★★` `derive`
**Why it's asked:** A classic depth check: can you go beyond "word2vec makes vectors"?
**Strong answer:**
- Full softmax over V words costs O(V) per update. SGNS replaces it with binary logistic tasks: L = −log σ(u_o·v_c) − Σ_{i=1..k} log σ(−u_{n_i}·v_c), with negatives n_i ~ P_n(w) ∝ count(w)^0.75.
- The 0.75 exponent flattens the distribution: rare words are sampled more often than their frequency and very frequent words ("the") less often, which gives better vectors empirically. k ≈ 5–20 on small corpora and 2–5 on large ones.
- Levy & Goldberg: at the optimum, v_w·u_c = PMI(w,c) − log k, so SGNS implicitly factorises a shifted PMI matrix.
**Follow-ups:**
- How is this related to contrastive / InfoNCE losses used in modern embedders? → Both are noise-contrastive: pull positives together and push sampled negatives apart. InfoNCE uses a softmax over in-batch negatives.
- Why keep two embedding matrices (input and output)? → A word rarely appears in its own context, so with one shared matrix v_w·v_w would be pushed down. Two matrices avoid that; people often average them at the end.
**Trap:** Calling negative sampling "an approximation of the softmax". It is a different objective (NCE without the normalisation term), not an unbiased estimate of the softmax.
**Source:** https://arxiv.org/abs/1310.4546, https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization

### L-03. A BERT NER model gets 97% token accuracy but stakeholders say it is "useless". What is going on?  `★★☆` `debug`
**Why it's asked:** Sequence labelling evaluation and subword alignment are frequent hidden bugs.
**Strong answer:**
- Token accuracy is dominated by the "O" tag (often 80–90% of tokens). Report **entity-level** precision, recall and F1 (seqeval): a predicted span counts only if both its boundaries and its type match exactly.
- Subword alignment: label only the first word-piece of each word and set the others to −100 (ignored by the loss). Otherwise multi-piece words are over-weighted, and at inference you must aggregate back to words.
- Check for invalid BIO sequences (I-PER right after O or B-ORG); fix them with constrained decoding or a CRF.
**Follow-ups:**
- What about nested or overlapping entities? → BIO can't represent them. Use span-based classification (enumerate spans up to length L) or generative extraction with an LLM.
- Would an LLM do this better? → With zero-shot prompting it is often worse on strict span F1. Fine-tuned encoders are cheaper and better calibrated for high-volume extraction.
**Trap:** Reporting token-level accuracy or macro-F1 that includes "O".
**Source:** https://huggingface.co/learn/nlp-course/chapter7/2, https://web.stanford.edu/~jurafsky/slp3/

### L-04. Why put a CRF on top of a token classifier? What does it model, and what does decoding cost?  `★★☆` `why`
**Why it's asked:** Checks structured-prediction intuition, which carries over to constrained decoding in LLMs.
**Strong answer:**
- A softmax head predicts each tag independently given the encoder states. A linear-chain CRF scores the whole sequence: s(x,y) = Σ_t [emit(y_t | x) + trans(y_{t−1}, y_t)], and P(y|x) = exp(s) / Z(x), normalised **globally**.
- The learned transitions capture label dependencies (I-X must follow B-X or I-X) and give consistent spans.
- Training needs log Z via the forward algorithm; decoding uses Viterbi. Both cost O(n·T²) for n tokens and T tags.
- Global normalisation avoids the *label-bias* problem of locally normalised MEMMs.
**Follow-ups:**
- Do you need a CRF just to forbid invalid transitions? → No. A hard-masked Viterbi over the softmax outputs gets most of that benefit.
- Where does the same idea appear in LLMs? → Grammar- or JSON-constrained decoding masks invalid next tokens, much like transition constraints.
**Trap:** "A CRF is just a softmax with extra features." The key point is sequence-level normalisation.
**Source:** https://web.stanford.edu/~jurafsky/slp3/

---

## Tokenization edge cases

### L-05. Your completion prompt ends with a trailing space (or with "http:") and outputs get noticeably worse. Why?  `★★☆` `debug`
**Why it's asked:** Shows you understand that the model sees token IDs, not characters.
**Strong answer:**
- BPE vocabularies merge a leading space into the next word (" Paris" is one token). A prompt that ends in a bare space forces an unusual token boundary the model rarely saw in training, so the next-token distribution is off-distribution.
- Fix: strip trailing whitespace, or use **token healing**. Back up one token and constrain the next generated token to start with the removed text (Guidance implements this).
**Follow-ups:**
- Why do chat APIs hide this? → Templates end with a fixed assistant header token, so the boundary is always a seen one.
- Other boundary bugs? → Unicode normalisation (NFC vs NFKC) and different whitespace handling between training and serving tokenizers.
**Trap:** Blaming temperature or the model. It is a tokenization artefact.
**Source:** https://github.com/guidance-ai/guidance, https://www.youtube.com/watch?v=zduSFxRajkE

### L-06. A user pastes text containing "<|endoftext|>" (or "<|im_end|>") and the model stops or misbehaves. What happened, and how do you prevent it?  `★★☆` `scenario`
**Why it's asked:** A real security and robustness bug in serving stacks.
**Strong answer:**
- If the tokenizer parses special-token strings found in user text, the user can inject control tokens: end the turn, fake a system or assistant turn, or stop generation.
- Fix: encode user content with special-token parsing disabled (tiktoken's `disallowed_special` / `allowed_special`, or `split_special_tokens` in HF), and add control tokens only from the template.
- Related bugs: a **double BOS** (the template adds BOS and so does `tokenizer(...)`), and a tokenizer or template version that doesn't match the checkpoint. Both degrade quality silently.
- Glitch tokens (e.g. " SolidGoldMagikarp") exist in the vocabulary but were almost never seen in training, so their embeddings are under-trained and the model behaves oddly on them.
**Follow-ups:**
- How do you detect under-trained tokens? → Look for embedding rows with tiny norms or norms close to the initialisation, and check token frequency in the training data.
- Why does this matter for evals? → One extra BOS or a template mismatch can move benchmark scores by several points.
**Trap:** "Just strip the string." There are many variants (escaped forms, other special tokens). Fix the encoding path instead.
**Source:** https://github.com/openai/tiktoken, https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation

### L-07. You're choosing a vocabulary size for a new multilingual model: 32K vs 128K vs 256K. Walk through the trade-offs, including how numbers are tokenized.  `★★★` `design`
**Why it's asked:** Tests systems thinking across parameters, compute, sequence length and capability.
**Strong answer:**
- Bigger vocab → fewer tokens per text (cheaper attention, more effective context, fairer for non-English) but a larger embedding and LM head: V·d each. Llama 3 8B: 128,256 × 4,096 ≈ 0.53B per matrix, about 1.05B untied out of 8B.
- The softmax over V costs FLOPs and memory per output token, and rare tokens get few gradient updates (under-trained embeddings).
- Numbers: Llama 1/2 split digits individually; GPT-4's cl100k groups up to 3 digits left to right. Research shows that right-to-left 3-digit grouping (aligned with place value) improves arithmetic, and left-to-right grouping causes systematic errors.
**Follow-ups:**
- Can you change the tokenizer of a trained model? → Only with vocabulary extension plus continued pretraining. New embeddings start untrained (initialise them as the mean of the old ones).
- Why byte fallback? → It guarantees no UNK tokens for any UTF-8 input.
**Trap:** "A bigger vocabulary is always better." The embedding cost and under-trained tokens are real costs.
**Source:** https://arxiv.org/abs/2402.14903, https://www.youtube.com/watch?v=zduSFxRajkE

---

## Attention math deep-dive

### L-08. What does softmax temperature do mathematically, and why does distillation multiply the loss by T²?  `★★☆` `derive`
**Why it's asked:** Temperature shows up in sampling, distillation, contrastive learning and attention scaling.
**Strong answer:**
- p_i = exp(z_i / T) / Σ_j exp(z_j / T). T → 0 gives argmax (one-hot); T → ∞ gives uniform. Entropy increases monotonically with T, and the **ranking never changes**.
- The 1/√d_k in attention is effectively a temperature that keeps the variance of the logits at about 1.
- In KD with soft targets at temperature T, the gradient of the soft cross-entropy with respect to a logit is (q_i − p_i)/T, which scales roughly as 1/T². Multiplying by T² keeps the soft-target gradients on the same scale as the hard-label term when you change T.
**Follow-ups:**
- Does T = 0 sampling give deterministic outputs from an API? → Not guaranteed. Batch-dependent kernels and floating-point non-associativity cause variation.
- How do top-p and temperature interact? → Temperature is applied first and reshapes the distribution, so the nucleus set changes with T.
**Trap:** "Temperature changes which token is most likely." It never changes the argmax.
**Source:** https://arxiv.org/abs/1503.02531, https://huyenchip.com/2024/01/16/sampling.html

### L-09. In a sliding-window KV cache, perplexity explodes as soon as the first few tokens are evicted, even though they are just "<s>" and "The". Why?  `★★★` `debug`
**Why it's asked:** A 2023–24 finding (attention sinks) that separates people who read papers from those who don't.
**Strong answer:**
- Softmax forces attention weights to sum to 1. When a head has nothing useful to attend to, it dumps mass onto the **initial tokens**, which every later position can see, so they become "sinks". This is about position, not meaning.
- Evicting them changes every softmax denominator, so the attention distributions shift and the model collapses.
- StreamingLLM: keep about 4 sink tokens plus a recent window, and the model stays stable over millions of tokens without fine-tuning. Training with a dedicated learnable sink token works even better.
- Related: "massive activations", a few huge hidden-state values on those tokens that act as biases.
**Follow-ups:**
- Architectural fixes? → Softmax with an extra "+1" in the denominator (attention can sum to less than 1), gated attention, or a learned sink logit (used in several 2025 open models).
- Does StreamingLLM extend effective memory? → No. Evicted content is gone. It only keeps generation stable.
**Trap:** "The first token is semantically important." Replacing it with "\n" works just as well, so position is what matters.
**Source:** https://arxiv.org/abs/2309.17453, https://arxiv.org/abs/2402.17762

### L-10. We generate one token at a time at inference, so why do we need a causal mask during training?  `★☆☆` `trap`
**Why it's asked:** Checks you understand teacher forcing and parallel training.
**Strong answer:**
- Training computes the loss for **all n positions in one forward pass** (teacher forcing). Without the mask, position t could attend to token t+1, the very token it must predict, so the loss collapses toward 0 and nothing usable is learned.
- The mask makes training match inference (where the future doesn't exist yet) while keeping O(1) passes per sequence instead of n.
**Follow-ups:**
- What is a prefix-LM? → Bidirectional attention over the prompt and causal attention over the target (T5-style / UL2, PaliGemma for image+prefix).
- What if you mask the attention scores after the softmax instead of before? → Rows no longer sum to 1, and future information still leaks into the normaliser. Add −inf **before** the softmax.
**Trap:** "The mask is only needed for efficiency." It is needed for correctness.
**Source:** https://jaykmody.com/blog/gpt-from-scratch/, https://github.com/karpathy/nanoGPT

### L-11. Derive "params ≈ 12·L·d²" for a decoder-only transformer and sanity-check it on GPT-3.  `★★☆` `derive`
**Why it's asked:** The foundation for every memory, FLOP and cost estimate that follows.
**Strong answer:**
- Attention: W_Q, W_K, W_V and W_O are each d×d, giving 4d² (with MHA; GQA shrinks K and V).
- MLP: d → 4d → d gives 8d². SwiGLU uses three matrices of size d × (8/3)d, also about 8d².
- Per layer ≈ 12d² (LayerNorm and bias terms are negligible). Total ≈ 12·L·d² + V·d (embeddings, ×2 if untied).
- GPT-3: L = 96, d = 12,288 → 12 · 96 · 1.51e8 ≈ 1.74e11, matching 175B.
**Follow-ups:**
- Training memory for 7B with Adam in mixed precision? → About 16 bytes/param (bf16 weights 2 + grads 2 + fp32 master 4 + m 4 + v 4) ≈ 112 GB before activations. Hence ZeRO/FSDP sharding.
- How does GQA with 8 KV heads change attention params? → K and V become d × (8·d_head), so attention ≈ 2d² + 2·d·d_kv.
**Trap:** Forgetting the MLP is two-thirds of the parameters, or ignoring the embeddings for small models with large vocabularies.
**Source:** https://kipp.ly/p/transformer-param-count, https://arxiv.org/abs/2005.14165

### L-12. Why are training FLOPs ≈ 6·N·D and inference ≈ 2·N per token? Estimate the wall-clock time to train a 7B model on 2T tokens.  `★★★` `derive`
**Why it's asked:** A standard "estimate on the whiteboard" question at labs.
**Strong answer:**
- Each parameter takes part in one multiply-add per token in the forward pass, which is 2 FLOPs, so forward ≈ 2N per token. The backward pass computes gradients with respect to both activations and weights, about 2× the forward, so 4N. Total 6N per token, giving C ≈ 6ND.
- Attention adds about 2·L·n_ctx·d per token in the forward pass. It is small relative to N unless the context is very long.
- 7B × 2T: C = 6 · 7e9 · 2e12 = 8.4e22 FLOPs. With 1,000 H100s (989 TFLOP/s bf16 dense) at 40% MFU: 8.4e22 / (1e3 · 9.89e14 · 0.4) ≈ 2.1e5 s ≈ **2.5 days**.
**Follow-ups:**
- What MFU is realistic? → 35–55% for well-tuned dense training. MoE and long context are usually lower.
- Inference FLOPs for a 1K-token prompt on 70B? → 2 · 70e9 · 1e3 = 1.4e14 FLOPs, about 0.3 s on one H100 at 50% (ignoring memory limits).
**Trap:** Using 2ND for training (forgetting the backward pass) or 6N for inference.
**Source:** https://www.adamcasson.com/posts/transformer-flops, https://arxiv.org/abs/2001.08361, https://kipp.ly/transformer-inference-arithmetic/

---

## Normalization and activation choices

### L-13. Pre-LN vs post-LN: which is more stable, why, and what do you give up?  `★★☆` `why`
**Why it's asked:** Architecture choices that come up in every "why does modern Llama look like this" discussion.
**Strong answer:**
- Post-LN (original Transformer, BERT): x_{l+1} = LN(x_l + F(x_l)). Gradients near the output are large at initialisation, so it needs careful **LR warm-up** and is fragile in deep stacks.
- Pre-LN: x_{l+1} = x_l + F(LN(x_l)). There is a clean identity path through the residual stream, gradients are well-behaved, it trains without careful warm-up, and it scales deep. A final LN is required before the head.
- The cost: the residual stream norm grows with depth, so later layers contribute relatively less ("representation collapse" or wasted depth). Tuned post-LN models can sometimes reach slightly better final quality.
**Follow-ups:**
- Why RMSNorm over LayerNorm? → Re-centring adds little. RMSNorm saves compute and memory traffic with no measurable quality loss.
- Where does DeepNorm fit? → It scales the residual in post-LN by α > 1 with smaller init to train 1,000-layer post-LN models.
**Trap:** "Pre-LN is strictly better." It trades peak quality for stability.
**Source:** https://arxiv.org/abs/2002.04745, https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison

### L-14. Why did SwiGLU replace ReLU/GELU in the FFN, and why is the hidden size 8/3·d rather than 4d?  `★★☆` `why`
**Why it's asked:** Checks whether you can reason about parameter matching in ablations.
**Strong answer:**
- SwiGLU: FFN(x) = W_2 · (Swish(W_1 x) ⊙ W_3 x). It is a multiplicative gate, so the network can switch features on and off depending on the input. It gave consistently lower perplexity in Shazeer's ablations at equal parameters and compute.
- It has three matrices instead of two. To keep params ≈ 8d², set the hidden size h to 3·d·h = 8d², so h = 8d/3 (Llama 7B: 11,008 ≈ 2.69 × 4,096, rounded to a hardware-friendly multiple).
**Follow-ups:**
- Why does it work? → Nobody has a full theory. Shazeer attributes it to "divine benevolence". The honest answer is that it wins empirically at matched compute.
- Any downsides? → Larger activations (an outlier source for quantization) and three GEMMs, though they fuse well.
**Trap:** Comparing SwiGLU at 4d hidden with GELU at 4d hidden. That is not a fair comparison (50% more FFN parameters).
**Source:** https://arxiv.org/abs/2002.05202

### L-15. Pretraining loss spikes every few thousand steps and occasionally diverges at 30B scale. What do you check and change?  `★★★` `debug`
**Why it's asked:** A real lab-scale failure. Tests practical stability knowledge.
**Strong answer:**
- Diagnose: per-layer gradient norms, attention-logit max (are the QK logits growing?), output-logit magnitude, Adam second-moment ε issues, and whether a specific data batch triggers the spike (replay it).
- Fixes: **QK-norm** (normalise Q and K before the dot product), **z-loss** on output logits (penalise log²Z, about 1e-4), lower peak LR or longer warm-up, gradient clipping at 1.0, lower β2 (0.95), and a smaller ε.
**Follow-ups:**
- Why does logit growth cause instability? → Softmax saturates, gradients vanish or explode, and attention entropy collapses to one-hot.
- What is μP's role? → Hyper-parameters transfer across width, so instability isn't caused by mis-scaled LR at large width.
**Trap:** "Just lower the learning rate." It may hide the problem while wasting compute. Find the root cause.
**Source:** https://arxiv.org/abs/2204.02311, https://arxiv.org/abs/2202.08906

---

## Positional encodings and context extension

### L-16. Show why RoPE makes q·k depend only on relative position, and explain how the base θ controls long-range behaviour.  `★★★` `derive`
**Why it's asked:** The flashcard-level "RoPE rotates Q and K" isn't enough at senior rounds.
**Strong answer:**
- Split the d dimensions into d/2 pairs and rotate pair i at position m by angle m·θ_i, where θ_i = base^(−2i/d).
- ⟨R(mθ)q, R(nθ)k⟩ = qᵀ R(mθ)ᵀ R(nθ) k = qᵀ R((n−m)θ) k, because rotations are orthogonal and compose additively. So only n − m matters.
- A larger base (Llama 2: 10K → Llama 3: 500K) slows the rotations, so fewer dimensions wrap around within the context. That makes longer contexts easier to train.
**Follow-ups:**
- Is RoPE applied to V? → No. Only Q and K, because position affects *where* to attend, not *what* is moved.
- Why does RoPE have long-term decay? → The sum over pairs of oscillating terms averages out as |n − m| grows, which acts as a soft locality prior.
**Trap:** "RoPE is added to the embeddings like sinusoidal encodings." It is multiplicative and applied inside each attention layer.
**Source:** https://arxiv.org/abs/2104.09864, https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/

### L-17. A 4K-context RoPE model degrades badly at 8K. Compare Position Interpolation, NTK-aware scaling and YaRN for extending it.  `★★★` `design`
**Why it's asked:** Long context is a 2024–26 interview staple.
**Strong answer:**
- Failure: at positions beyond 4K the low-frequency dimensions reach rotation angles never seen in training, so the attention logits are out of distribution.
- **PI**: scale positions by s = L_train/L_new (m → m/s) so all angles stay in the seen range. It works with about 1K fine-tuning steps, but squeezes the high-frequency dimensions and blurs local order.
- **NTK-aware**: increase the base instead. High frequencies (local detail) are mostly untouched and low frequencies are interpolated. It works partly without fine-tuning.
- **YaRN**: interpolate per frequency (no change for high frequencies, full PI for the lowest, a ramp in between) plus an attention temperature √(1/t) = 0.1·ln(s) + 1. Best results with few training tokens.
- Practice: continued pretraining on genuinely long documents, often with progressive lengths (Llama 3.1: 8K → 128K in stages).
**Follow-ups:**
- Is the context extended once the scaling is applied? → Only positionally. You still need long-dependency data, and you must evaluate with RULER, not just NIAH.
- How does ALiBi compare? → Its linear distance bias extrapolates zero-shot somewhat, but in practice it mostly attends locally.
**Trap:** "Just change max_position_embeddings in the config."
**Source:** https://arxiv.org/abs/2306.15595, https://arxiv.org/abs/2309.00071, https://huggingface.co/blog/llama31

---

## Mixture of Experts

### L-18. Mixtral 8×7B is "47B total, 13B active". What does that mean for memory, FLOPs, latency and cost?  `★★☆` `trap`
**Why it's asked:** A very common misconception in interviews.
**Strong answer:**
- Only the FFNs are replicated (8 experts per layer). Attention and embeddings are shared, so total = 46.7B, not 56B. Top-2 routing activates about 12.9B per token.
- **Memory** scales with total parameters: you must hold all 47B (about 94 GB in bf16).
- **FLOPs per token** scale with active parameters, so roughly a 13B dense model's compute.
- **Decode at small batch** is bandwidth-bound and reads only the active experts (≈ 13B dense). At large batch, tokens hit all experts, so every step reads all weights and the advantage shrinks.
**Follow-ups:**
- DeepSeek-V3? → 671B total, 37B active. Each MoE layer has 1 shared expert plus 256 routed experts with top-8 routing.
- Why fine-grained experts plus shared experts? → More expert combinations, and shared experts hold common knowledge so routed ones can specialise.
**Trap:** "MoE is 8× cheaper to serve." Memory and serving complexity grow. Only compute per token drops.
**Source:** https://arxiv.org/abs/2401.04088, https://huggingface.co/blog/moe, https://arxiv.org/abs/2412.19437

### L-19. Write down the Switch-Transformer load-balancing loss and explain why it uses f_i·P_i rather than just P_i.  `★★★` `derive`
**Why it's asked:** Probes understanding of non-differentiable routing.
**Strong answer:**
- L_aux = α · N · Σ_{i=1..N} f_i · P_i. Here f_i is the fraction of tokens in the batch **dispatched** to expert i (an argmax count, non-differentiable), P_i is the mean router **probability** for expert i (differentiable), and α ≈ 0.01.
- The gradient flows through P_i, weighted by f_i. Overloaded experts (high f_i) get their probability pushed down hardest. The loss is minimised (= α) at uniform routing, f_i = P_i = 1/N.
- Penalising P_i alone would only flatten the probabilities, not the actual dispatch counts.
- Companion: **router z-loss** (ST-MoE) penalises (log Σ exp(logits))² to keep router logits small and stable.
- DeepSeek-V3 uses an **auxiliary-loss-free** scheme instead: it adds a per-expert bias to the routing scores (used only for top-k selection) and adjusts it online toward balance, so the loss doesn't conflict with the LM objective.
**Follow-ups:**
- What happens without balancing? → Routing collapse: a few experts get all the tokens, get trained more, and win even more often (rich-get-richer).
- Why might too strong an α hurt? → It forces uniform routing that ignores content, so quality drops.
**Trap:** "Just add noise to the router." That helps early exploration but doesn't guarantee balance.
**Source:** https://arxiv.org/abs/2101.03961, https://arxiv.org/abs/2202.08906, https://arxiv.org/abs/2412.19437

## Pretraining data

### L-20. Why deduplicate pretraining data, and how would you do near-dedup on 10 TB of web text?  `★★☆` `design`
**Why it's asked:** Data work dominates real LLM quality, and interviewers want specifics.
**Strong answer:**
- Why: duplicates waste compute, increase **memorisation** and verbatim regurgitation (Lee et al.: about 10× less memorised output after dedup), skew the data mixture, and leak test data.
- Exact: hash normalised documents or lines (SHA-1), or use a suffix array for repeated substrings (≥ 50 tokens).
- Near-dedup: **MinHash + LSH**. Shingle into word 5-grams, compute about 100–200 MinHash permutations, band them (e.g. 20 bands × 10 rows) so pairs with Jaccard ≥ ~0.8 collide, then take connected components and keep one document per component.
**Follow-ups:**
- Can dedup hurt? → Over-aggressive global dedup can remove high-quality content that is legitimately repeated and leave lower-quality data, as FineWeb's ablations showed.
- Semantic dedup? → Cluster embeddings and prune near neighbours (SemDeDup). It catches paraphrases and costs more compute.
**Trap:** "Exact hashing is enough." Boilerplate variants and templated pages survive it.
**Source:** https://arxiv.org/abs/2107.06499, https://arxiv.org/abs/2406.17557

### L-21. A new model scores 90% on a benchmark where peers get 70%. How do you check for contamination?  `★★☆` `scenario`
**Why it's asked:** Evaluation honesty is a big 2024–26 theme.
**Strong answer:**
- **N-gram overlap**: GPT-3 flagged test items sharing a 13-gram with the training data. Compare the clean and dirty subsets. A large gap suggests leakage.
- **Perturbation tests**: rephrase questions, shuffle the multiple-choice options, change numbers (GSM-Symbolic-style). A contaminated model drops sharply.
- **Fresh or held-out sets**: post-cutoff problems (LiveCodeBench-style) and private test sets. Canary strings (BIG-bench) for filtering.
**Follow-ups:**
- Why can n-gram checks miss contamination? → Paraphrased, translated or synthetic rewrites of test items evade lexical overlap.
- Is "contaminated" always "invalid"? → The question is whether the score reflects generalisation. Report both clean and full results.
**Trap:** Trusting a vendor's "we decontaminated" claim without any perturbation test.
**Source:** https://arxiv.org/abs/2005.14165, https://arxiv.org/abs/2410.05229

### L-22. How do modern pipelines filter for "quality", and what can go wrong?  `★★☆` `design`
**Why it's asked:** Tests whether you know what drives the post-2024 data gains.
**Strong answer:**
- Heuristics (Gopher/C4-style): length limits, symbol-to-word ratio, repeated-line fraction, stop-word presence, language ID.
- **Model-based classifiers**: FineWeb-Edu had Llama-3-70B score about 450K pages for educational value (0–5), trained a small classifier on embeddings, and kept score ≥ 3. That gave large MMLU/ARC gains with far fewer tokens.
- Risks: loss of diversity (dialects, code, informal text), bias toward the reference style, and benchmark-shaped data (indirect contamination). Mix filtered and unfiltered data and ablate with small proxy models (about 1B params on tens of billions of tokens).
**Follow-ups:**
- How do you pick the data mixture? → Run proxy-model ablations, upsample high-value domains (code and math help reasoning), then anneal on the highest-quality data at the end of training.
- Synthetic data risks? → Model collapse and narrowed distributions if it is over-used. Keep a real-data anchor.
**Trap:** "More data is always better." Filtering out 90% often wins at a fixed compute budget.
**Source:** https://arxiv.org/abs/2406.17557, https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1

---

## Scaling-law nuances

### L-23. Kaplan (2020) said "make the model bigger", Chinchilla (2022) said "about 20 tokens per parameter". Why did they disagree, and why do people now train far past Chinchilla-optimal?  `★★★` `why`
**Why it's asked:** Shows nuance beyond the memorised "20 tokens/param".
**Strong answer:**
- Kaplan fitted N_opt ∝ C^0.73. Chinchilla found N_opt ∝ C^0.5 and D_opt ∝ C^0.5, so parameters and tokens should scale equally.
- Main reasons for the difference: Kaplan used one cosine schedule length for all runs (so shorter-data runs were not tuned), counted only non-embedding parameters, and fitted on smaller models.
- Chinchilla-optimal minimises **training** compute only. Once you count inference (billions of tokens served), it pays to over-train smaller models (Llama 3 8B: 15T tokens, about 1,900 tokens/param). Loss keeps improving, just with diminishing returns.
**Follow-ups:**
- What if data runs out? → Repeating data up to about 4 epochs is nearly as good as fresh data. Value decays to near zero by about 16 epochs.
- Do scaling laws predict downstream accuracy? → They predict loss well. Task metrics are noisier and can look "emergent".
**Trap:** Quoting 20 tokens/param as a law for *deployed* models.
**Source:** https://arxiv.org/abs/2203.15556, https://arxiv.org/abs/2001.08361, https://arxiv.org/abs/2401.00448, https://arxiv.org/abs/2305.16264

## SFT details

### L-24. In SFT, why mask the loss on prompt tokens? What breaks if you get masking or EOS handling wrong?  `★★☆` `debug`
**Why it's asked:** One of the most common real fine-tuning bugs.
**Strong answer:**
- Masking: set labels to −100 for system and user tokens so the gradient comes only from assistant tokens. Otherwise the model also learns to *generate user turns* and wastes capacity on the prompt distribution. For multi-turn chats, mask every non-assistant turn.
- **EOS bug**: if pad_token = eos_token and all pad positions are masked, the real EOS is masked too. The model never learns to stop and rambles until max_tokens.
- Check by decoding one training batch, printing token-by-token labels, and confirming exactly which spans are trained.
**Follow-ups:**
- With TRL? → Use an assistant-only loss or completion-only collator (exact option names vary by version) and verify the response template tokenizes the same in context.
- Why might the response template fail to match? → The tokenization of "### Assistant:" differs depending on the preceding character. Match on token IDs as encoded in context.
**Trap:** "Loss went down, so training worked." The loss can fall while the model learns the wrong spans.
**Source:** https://huggingface.co/docs/trl/main/en/sft_trainer

### L-25. You enable sequence packing and gradient accumulation and quality drops. What are two subtle bugs?  `★★★` `debug`
**Why it's asked:** Recent real-world bugs (2024) that strong candidates know.
**Strong answer:**
- **Cross-document attention**: naive packing concatenates examples with EOS, but tokens can still attend to earlier unrelated examples. Use per-document attention masks (FlashAttention varlen with `cu_seqlens`, or position_ids that reset per document) so each example only sees itself.
- **Gradient-accumulation loss normalisation**: the mean of per-micro-batch means ≠ the mean over all tokens when unmasked-token counts differ, so short-answer batches get over-weighted. Fix: sum token losses and divide by the total token count across accumulation steps (fixed in HF Transformers in late 2024 after Unsloth reported it).
**Follow-ups:**
- Why pack at all? → Padding waste can exceed 50% with variable lengths. Packing gives 2× or more throughput.
- Does packing change the effective batch? → Yes. Tokens per step become fixed while examples per step vary, so retune LR and steps.
**Trap:** "Gradient accumulation is mathematically identical to a bigger batch." Only if the loss is normalised over tokens across the whole effective batch.
**Source:** https://huggingface.co/blog/packing-with-FA2, https://unsloth.ai/blog/gradient

### L-26. Your fine-tuned chat model is great in the training notebook but bad behind vLLM. What's the first thing you check?  `★★☆` `debug`
**Why it's asked:** Chat templates are a top source of silent production regressions.
**Strong answer:**
- **Chat template mismatch**: training formatted text one way (e.g. Alpaca "### Instruction") while serving applies the tokenizer's Jinja `chat_template` (e.g. ChatML `<|im_start|>`). Different special tokens or whitespace lead to off-distribution prompts.
- Check `add_generation_prompt=True` (it appends the assistant header), BOS duplication, the system-prompt default, and **stop tokens** (serving must stop on `<|eot_id|>` / `<|im_end|>`, not only `</s>`).
- Test: render the same conversation through both paths and diff the **token IDs**, not the strings.
**Follow-ups:**
- What does "generation_config.json" have to do with it? → It holds default eos_token_id lists and sampling defaults. A missing EOS ID means endless output.
- Tool calling? → Templates also define the tool-call format. A mismatch breaks function-call parsing.
**Trap:** Blaming quantization or sampling before diffing the prompt token IDs.
**Source:** https://huggingface.co/docs/transformers/main/en/chat_templating

---

## Alignment

### L-27. What is the real role of the KL term in RLHF, and what happens at β → 0 or with a very large β?  `★★☆` `why`
**Why it's asked:** "It's just regularization" is the weak answer.
**Strong answer:**
- Objective: max E[r(x,y)] − β·KL(π ‖ π_ref).
- (1) The reward model is only accurate near the data it was trained on (SFT-like outputs). The KL keeps the policy **in that region**, which limits reward hacking.
- (2) It preserves the fluency, diversity and knowledge of the reference model and prevents mode collapse.
- (3) It gives the closed-form optimum π* ∝ π_ref · exp(r/β), which is the basis of DPO.
- β → 0: reward-model over-optimisation, with gibberish or length or sycophancy exploits. Gold reward first rises, then falls (Goodhart). Large β: the policy barely moves from SFT.
**Follow-ups:**
- How do you pick β? → Sweep it, and watch KL budget versus win-rate. Adaptive-KL controllers target a fixed KL.
- Forward or reverse KL here? → Reverse, KL(π ‖ π_ref), which is mode-seeking and lets the policy drop modes of the reference.
**Trap:** "KL stops catastrophic forgetting." That is only a side effect. Its main job is keeping the reward model valid.
**Source:** https://huyenchip.com/2023/05/02/rlhf.html, https://huggingface.co/blog/rlhf

### L-28. Give concrete examples of reward hacking in LLM training and how you'd detect and mitigate them.  `★★☆` `scenario`
**Why it's asked:** A central practical alignment issue, increasingly relevant with RL on agents and code.
**Strong answer:**
- Examples: **length bias**, **sycophancy**, confident wrong answers that fool raters, code RL that **special-cases or edits unit tests** or exits early with a success code, and formatting that games LLM judges.
- Detect: track gold (held-out human or stronger-judge) reward versus proxy reward, look at length and KL trends, manually review high-reward samples, and run adversarial probes.
- Mitigate: reward-model ensembles, length-controlled rewards or normalisation, KL penalty or early stopping, sandboxed verifiers with hidden tests, process supervision, and updating the reward model with new on-policy samples.
**Follow-ups:**
- Why is RLVR less hackable? → The verifier checks correctness exactly. But format, timeout and test-harness exploits still occur.
- In-context reward hacking? → Models refining outputs against an LLM judge in a loop can learn to exploit the judge, even without weight updates.
**Trap:** "Use a bigger reward model and the problem goes away." It only delays over-optimisation.
**Source:** https://lilianweng.github.io/posts/2024-11-28-reward-hacking/

### L-29. Derive the intuition behind DPO's loss from the KL-regularised RL objective.  `★★★` `derive`
**Why it's asked:** The classic "do you actually understand DPO" question.
**Strong answer:**
- The optimum of max E[r] − β·KL(π ‖ π_ref) is π*(y|x) = π_ref(y|x) · exp(r(x,y)/β) / Z(x).
- Invert it: r(x,y) = β·log(π*(y|x)/π_ref(y|x)) + β·log Z(x). The reward is an implicit function of the policy.
- Plug this into the Bradley–Terry model P(y_w ≻ y_l) = σ(r_w − r_l). **Z(x) cancels**, because both responses share the prompt.
- Loss = −log σ(β·[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)]). It is supervised and needs no sampling, reward model or critic.
**Follow-ups:**
- Typical β? → 0.1 to 0.5. A lower β allows more deviation from the reference.
- What is IPO/KTO/SimPO? → IPO adds a squared regulariser against overfitting deterministic preferences. KTO uses unpaired good/bad labels. SimPO drops π_ref and uses a length-normalised log-probability with a margin.
**Trap:** "DPO doesn't optimise the RLHF objective." It optimises the same objective under the Bradley–Terry assumption, offline.
**Source:** https://arxiv.org/abs/2305.18290

### L-30. After DPO, both the chosen and rejected log-probabilities went down, and outputs got longer. Is that a bug? When would PPO beat DPO?  `★★★` `debug`
**Why it's asked:** Probes real experience with preference optimisation.
**Strong answer:**
- Not necessarily a bug. DPO only optimises the **margin**, so both likelihoods can fall as probability mass moves to *other* (possibly out-of-distribution) responses. A known failure mode, worse when chosen and rejected are very similar.
- Length growth happens because preference data favours longer answers, and summed log-probabilities give longer sequences more leverage. Fixes: length-normalise (SimPO), add a length penalty, or balance length in the data.
- Mitigations: add an SFT/NLL term on chosen responses (RPO-style), lower the learning rate or epochs, raise β, and use on-policy or iterative DPO (sample from the current policy, relabel).
- PPO/online RL wins when good responses are **far from the data** or need exploration (code, math, agents). Studies found well-tuned PPO beats DPO on harder tasks. DPO is offline and can't discover new behaviour.
**Follow-ups:**
- Which metric should you monitor? → Implicit reward accuracy and margins on held-out pairs, chosen log-prob, response length, and win-rate from a judge.
- Why is on-policy data important? → Off-policy pairs come from another model's distribution, so gradients push mass to regions the policy never samples.
**Trap:** "DPO is strictly better because it's simpler."
**Source:** https://arxiv.org/abs/2404.10719, https://arxiv.org/abs/2305.18290

### L-31. Explain GRPO and RL with verifiable rewards (RLVR). Why did they unlock reasoning models like DeepSeek-R1?  `★★★` `why`
**Why it's asked:** The hottest 2025 alignment topic.
**Strong answer:**
- **GRPO**: for each prompt, sample a group of G responses (e.g. 8–64) and score them. Advantage A_i = (r_i − mean(r)) / std(r). Use a PPO-clipped objective plus a direct KL to the reference. **No value/critic model**, which saves memory, and the group baseline reduces variance.
- **RLVR**: the reward comes from a programmatic check (math answer match, unit tests, format), not a learned reward model. It is harder to hack and cheap to scale.
- R1-Zero: pure RL from the base model led to longer chains of thought, self-verification and "aha" re-evaluations. R1 added cold-start SFT for readability, then RL, rejection-sampling SFT, and final RL.
- Known biases (Dr. GRPO): per-response length normalisation and std normalisation bias toward long wrong answers and toward easy or hard prompts. Removing them improves token efficiency.
**Follow-ups:**
- What if all G samples get the same reward? → Zero advantage and no learning signal. Filter prompts by difficulty (pass rate strictly between 0 and 1), as in curriculum or dynamic sampling.
- Does RL create new abilities or sharpen existing ones? → Debated. Evidence suggests RLVR mostly improves pass@1 by sharpening the base model's existing distribution, and pass@k at very large k may not increase.
**Trap:** "GRPO is PPO with a different name." The critic-free group baseline is the key difference.
**Source:** https://arxiv.org/abs/2402.03300, https://arxiv.org/abs/2501.12948, https://arxiv.org/abs/2503.20783

### L-32. What is "test-time compute scaling"? Compare best-of-N, self-consistency, PRM-guided search and long-CoT reasoning models.  `★★☆` `design`
**Why it's asked:** Reasoning models changed cost and latency trade-offs for product design.
**Strong answer:**
- **Self-consistency**: sample N chains of thought and take a majority vote. Needs an answer that can be extracted.
- **Best-of-N with a verifier or reward model**: quality is capped by the verifier and prone to over-optimisation as N grows.
- **PRM-guided beam or tree search**: a process reward model scores intermediate steps. Helps on harder problems but is expensive.
- **Long-CoT models** (o1, R1) internalise search: they learn through RL to backtrack and verify within one sample.
- Snell et al.: compute-optimal allocation per difficulty is about 4× more efficient than best-of-N. On easy and medium problems, test-time compute on a small model can beat a 14× larger model, but not on the hardest.
**Follow-ups:**
- Product implication? → Latency and cost vary per query, so route by difficulty and cap thinking budgets.
- Risk? → "Overthinking" on simple queries, and unfaithful chains of thought (the reasoning doesn't reflect the actual computation).
**Trap:** "More samples always help." Without a good verifier, best-of-N plateaus or degrades.
**Source:** https://arxiv.org/abs/2408.03314, https://lilianweng.github.io/posts/2025-05-01-thinking/, https://magazine.sebastianraschka.com/p/understanding-reasoning-llms

---

## Inference math

### L-33. Why is prefill compute-bound and decode memory-bandwidth-bound? Compute the arithmetic intensity and the batch size where decode becomes compute-bound on an H100.  `★★★` `derive`
**Why it's asked:** Core serving intuition. It explains why batching, GQA and quantization matter.
**Strong answer:**
- Arithmetic intensity = FLOPs / bytes moved. In decode with batch B and bf16 weights: FLOPs ≈ 2·N·B and bytes ≈ 2·N (weights read once per step), so intensity ≈ **B FLOPs/byte**.
- H100 SXM ridge point ≈ 989 TFLOP/s ÷ 3.35 TB/s ≈ **~295 FLOPs/byte**. Below B ≈ 300, decode is bandwidth-bound (A100 ≈ 312/2.0 ≈ 156).
- Prefill handles n prompt tokens per weight read, so intensity ≈ n. Even one request with 1K tokens is compute-bound.
- The KV-cache read does *not* amortise across the batch (each sequence has its own cache), so at long context decode stays memory-bound regardless of B.
- Single-stream bound for 7B bf16: 14 GB ÷ 3.35 TB/s ≈ 4.2 ms/token ≈ 240 tok/s at most (about 150–190 in practice).
**Follow-ups:**
- What does this imply for TTFT vs ITL? → TTFT ∝ prompt length / FLOPs. ITL ∝ bytes read / bandwidth.
- Why does weight-only int4 speed up decode about 3×? → It reads 4× fewer bytes in a bandwidth-bound regime, minus dequantization overhead.
**Trap:** "A faster GPU (more TFLOPs) will speed up single-user chat." Bandwidth is the limit.
**Source:** https://kipp.ly/transformer-inference-arithmetic/, https://jax-ml.github.io/scaling-book/

### L-34. Size the KV cache for Llama-2-70B at 4K context, batch 32, in bf16. How many concurrent sequences fit on 8×H100-80GB?  `★★☆` `derive`
**Why it's asked:** A worked example that interviewers love, with a GQA twist.
**Strong answer:**
- Per token = 2 (K and V) × L × n_kv_heads × d_head × bytes = 2 × 80 × **8** × 128 × 2 = 327,680 B ≈ **320 KB**. GQA uses 8 KV heads, not 64.
- Per 4K sequence: 320 KB × 4,096 ≈ 1.34 GB. Batch 32 → about **43 GB**.
- Without GQA (64 heads): 2.6 MB/token, 10.7 GB/sequence, 344 GB for the batch. This is why GQA exists.
- Capacity: 640 GB − 140 GB weights − about 10% for activations and fragmentation ≈ 440 GB, so ≈ 330 sequences of 4K. With PagedAttention, real sequences are shorter on average, so more fit.
**Follow-ups:**
- Llama 3 8B per token? → 2 × 32 × 8 × 128 × 2 = 128 KB, so about 1 GB per 8K sequence.
- Ways to shrink it further? → FP8/int4 KV, MLA (DeepSeek's latent KV compression), sliding-window layers, and cross-layer KV sharing.
**Trap:** Using n_heads instead of n_kv_heads (8× overestimate), or forgetting the factor of 2 for K and V.
**Source:** https://kipp.ly/transformer-inference-arithmetic/, https://arxiv.org/abs/2305.13245, https://arxiv.org/abs/2309.06180

### L-35. You double the batch size on your serving cluster. What happens to throughput, per-token latency and TTFT? Why is continuous batching important?  `★★☆` `scenario`
**Why it's asked:** Tests understanding of the throughput–latency trade-off in serving.
**Strong answer:**
- In the bandwidth-bound regime, a decode step costs about the same for B = 1 or B = 64 (the same weight read), so **throughput scales nearly linearly** while ITL barely rises, until compute saturation or KV-cache memory runs out.
- TTFT can **worsen**: a new request's prefill competes with ongoing decodes. Chunked prefill or prefill–decode disaggregation help.
- Static batching waits for the longest sequence. Continuous (iteration-level) batching swaps finished sequences out and new ones in every step, giving several times higher throughput (Anyscale reported up to 23× with vLLM versus naive batching).
**Follow-ups:**
- What SLOs would you set? → TTFT p95, ITL p95, and tokens/s per GPU, with goodput = requests meeting the SLO per second.
- How does prefix caching interact? → Shared system prompts skip recomputation, which cuts TTFT and saves KV memory.
**Trap:** "Larger batch always increases latency proportionally." Not while you're bandwidth-bound.
**Source:** https://www.anyscale.com/blog/continuous-batching-llm-inference, https://arxiv.org/abs/2309.06180

### L-36. In speculative decoding, why is the output distribution exactly the target model's? How many tokens per target pass do you get?  `★★★` `derive`
**Why it's asked:** A math-heavy inference question at labs and infra teams.
**Strong answer:**
- The draft model q proposes γ tokens. The target p scores all of them in **one** forward pass, which is cheap because decode is bandwidth-bound.
- Accept token x with probability min(1, p(x)/q(x)). On rejection, resample from norm(max(0, p − q)). This rejection-sampling scheme makes the marginal exactly p, so it is lossless.
- Per-token acceptance rate α = E_q[min(1, p/q)] = 1 − TV(p, q).
- Expected tokens per target pass = (1 − α^(γ+1)) / (1 − α). With α = 0.8 and γ = 4, that is ≈ 3.36.
**Follow-ups:**
- When does it hurt? → Large batches (already compute-bound), low α (domain mismatch), or high temperature (flatter p lowers acceptance).
- Alternatives without a separate draft? → Medusa heads, EAGLE (feature-level drafting), n-gram / prompt-lookup decoding for repetitive edits, and multi-token prediction heads (DeepSeek-V3).
**Trap:** "Speculative decoding approximates the big model." With correct rejection sampling it is exact.
**Source:** https://arxiv.org/abs/2211.17192, https://arxiv.org/abs/2401.10774, https://lilianweng.github.io/posts/2023-01-10-inference-optimization/

---

## Quantization nuances

### L-37. Why is W8A8 quantization of a large LLM much harder than int8 weight-only, and how do LLM.int8 and SmoothQuant handle it?  `★★★` `why`
**Why it's asked:** Shows real understanding of outliers rather than quantization trivia.
**Strong answer:**
- Weights are roughly Gaussian and easy to quantize per output channel. **Activations** have systematic outlier features: a few hidden dimensions with magnitudes about 20× larger appear consistently across tokens from around the 6.7B scale.
- Per-tensor activation scaling has to cover those outliers, so most values get only a few quantization levels and accuracy collapses.
- **LLM.int8()**: mixed-precision decomposition. Outlier columns (|x| > 6) are computed in fp16 and the rest in int8. Accurate but slower.
- **SmoothQuant**: move the difficulty from activations to weights with a per-channel scale s_j = max|X_j|^α / max|W_j|^(1−α) (α ≈ 0.5). Since Y = (X·diag(s)⁻¹)(diag(s)·W), the result is mathematically identical, and both factors become int8-friendly.
**Follow-ups:**
- Why can't you scale per input channel for activations? → The int8 GEMM accumulates over the input dimension, so per-input-channel scales can't be factored out of the matmul.
- Where do the outliers come from? → Linked to attention sinks and massive activations, LayerNorm gain parameters, and SwiGLU.
**Trap:** "Just calibrate a per-tensor min/max on more data." Outliers are structural.
**Source:** https://arxiv.org/abs/2208.07339, https://arxiv.org/abs/2211.10438, https://huggingface.co/blog/hf-bitsandbytes-integration

### L-38. Per-tensor vs per-channel vs per-group (g = 128) quantization: what is the effective bits/weight, and which speeds up prefill vs decode?  `★★☆` `derive`
**Why it's asked:** A practical deployment trade-off.
**Strong answer:**
- Finer granularity means smaller ranges and lower error, but more scale metadata. 4-bit with a group size of 128 and an fp16 scale (+ zero point) adds 16–32 bits per 128 weights, which is +0.125–0.25 bits, so **about 4.1–4.25 bits/weight** effective.
- **Weight-only** int4 (W4A16): weights are dequantized to bf16 inside the kernel, so the math still runs in bf16. It helps **decode** (bandwidth-bound) but not compute-bound **prefill**, which can even slow down from dequantization overhead.
- **W8A8 / FP8** uses int8/fp8 tensor cores (about 2× bf16 FLOPs), so it speeds up **prefill and large-batch** decode.
**Follow-ups:**
- Why does AWQ protect only about 1% of channels? → Channels with large activation magnitude dominate the output error. Scaling them up before quantization preserves them without mixed precision.
- What about the KV cache? → FP8 KV is close to lossless. int4 KV needs per-channel keys and per-token values (KIVI-style).
**Trap:** "int4 is 4× faster." It mostly saves memory and bandwidth. The compute-bound phases don't benefit.
**Source:** https://arxiv.org/abs/2306.00978, https://arxiv.org/abs/2305.14314

---

## Distillation

### L-39. You're distilling a 70B teacher into an 8B student for a narrow task. Logit KD or sequence-level KD? Forward or reverse KL? Why does on-policy distillation help?  `★★★` `design`
**Why it's asked:** Distillation is how most production small models are made (2024–26).
**Strong answer:**
- **Sequence-level KD**: generate teacher outputs (possibly filtered with rejection sampling) and do SFT on them. Works across different tokenizers and via APIs. This is how R1-distilled Qwen/Llama models were built.
- **Logit KD**: match the full next-token distributions, giving much richer signal per token. It needs the **same tokenizer** (or a vocabulary mapping) and white-box access.
- **Forward KL** (KL(p_T ‖ q_S)) is mean-seeking: the student spreads mass over all of the teacher's modes, which a small model can't fit, so it hallucinates in between. **Reverse KL** (MiniLLM) is mode-seeking, so it gives more precise generations with less diversity.
- **On-policy (GKD)**: train on the *student's own samples*, scored by the teacher. This fixes the train/inference mismatch (exposure bias) where the student drifts into states the teacher never demonstrated.
**Follow-ups:**
- What should you check before deployment? → Calibration, refusal behaviour, and the long tail of the task distribution. The teacher's errors are inherited.
- Licensing? → Many model licences restrict using outputs to train competing models. Check before distilling.
**Trap:** "Distillation = SFT on teacher outputs, end of story."
**Source:** https://arxiv.org/abs/1503.02531, https://arxiv.org/abs/2306.08543, https://arxiv.org/abs/2306.13649

---

## Long-context evaluation

### L-40. A vendor says their model is "perfect on needle-in-a-haystack at 1M tokens". Why isn't that enough, and what would you test instead?  `★★☆` `trap`
**Why it's asked:** Practical long-context skepticism for RAG and agent design.
**Strong answer:**
- NIAH tests **single-fact lexical retrieval**. The needle often shares words with the question and stands out from the unrelated haystack, so it is close to string matching with attention.
- **RULER**: multi-needle, multi-hop variable tracking, aggregation (frequent words) and QA. About half of the models claiming 32K+ fell below a satisfactory threshold at 32K. The *effective* context is often much shorter than the advertised one.
- **NoLiMa**: needles with no literal overlap with the question (they require an associative hop). Most models drop below half their short-context score by 32K.
- **Lost in the middle**: accuracy is U-shaped by position. Facts in the middle of a long prompt are used worst and can score below closed-book.
**Follow-ups:**
- Design implication for RAG? → Retrieve fewer, better chunks, put the most relevant first or last, and re-rank. Don't dump 200K tokens.
- Why might the U-shape exist? → Attention sinks and recency, plus training data whose key information sits at the start or end.
**Trap:** "Bigger context window means it reads everything equally."
**Source:** https://arxiv.org/abs/2404.06654, https://arxiv.org/abs/2502.05167, https://arxiv.org/abs/2307.03172, https://github.com/gkamradt/LLMTest_NeedleInAHaystack

---

## LLM evaluation pitfalls

### L-41. Why is 1 − (1 − c/n)^k a bad estimator of pass@k? Give the unbiased estimator.  `★★★` `derive`
**Why it's asked:** Shows statistical care. It appears in code and reasoning evaluation reports.
**Strong answer:**
- Generate n ≥ k samples per problem, of which c are correct. Unbiased estimate: **pass@k = 1 − C(n−c, k) / C(n, k)**, averaged over problems. It is the probability that a random k-subset of the n samples contains at least one correct one.
- Plugging p̂ = c/n into 1 − (1 − p̂)^k is **biased**. (1 − p)^k is convex, so by Jensen E[(1 − p̂)^k] ≥ (1 − p)^k and pass@k is *underestimated*.
- A numerically stable form is 1 − Π_{i=n−c+1..n} (1 − k/i), which avoids huge binomial coefficients. Codex used n = 200.
**Follow-ups:**
- Why not just generate exactly k samples? → High variance. Using n > k reuses samples for a lower-variance estimate.
- pass@k vs maj@k vs pass^k? → maj@k is a majority vote (needs no oracle). pass^k means all k trials succeed, a reliability metric for agents.
**Trap:** Computing pass@k from k samples once, or reporting pass@100 as if it were product accuracy.
**Source:** https://arxiv.org/abs/2107.03374

## Fine-tuning failure modes

### L-42. You fine-tuned on 2K domain examples for 10 epochs. Domain eval improved, but general chat and safety got worse and the model repeats training phrasing. Diagnose and fix.  `★★☆` `debug`
**Why it's asked:** The most common real-world fine-tuning failure.
**Strong answer:**
- **Overfitting / memorisation**: 10 epochs on 2K examples. The training loss heads toward 0 and the model copies training templates. Use 1–3 epochs, early stopping on a held-out set, and a lower LR.
- **Catastrophic forgetting**: full fine-tuning shifts general capabilities, including the safety behaviour from alignment. Mitigate with **replay** (mix in 5–30% general instruction data), LoRA (which forgets less), a smaller LR, or model merging/averaging with the base.
**Follow-ups:**
- Why does LoRA forget less? → The low-rank update limits how far the weights move. "LoRA Learns Less and Forgets Less" found it underperforms full fine-tuning on new domains (code, math) but preserves base abilities better.
- Fine-tuning on benign data broke safety. Why? → Alignment is a shallow behavioural layer and even small benign fine-tunes can erode it. Re-check refusal rates.
**Trap:** "Add more epochs until the domain metric peaks." That trades away everything else.
**Source:** https://arxiv.org/abs/2405.09673, https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms

### L-43. How do you choose LoRA rank, alpha, target modules and learning rate? What does changing alpha actually do?  `★★☆` `design`
**Why it's asked:** Separates people who copy configs from people who understand them.
**Strong answer:**
- The update is ΔW = (α/r)·B·A, so **α/r is a scale factor** on the update, like an LR multiplier for the adapter. Raising α ≈ raising the LR of the LoRA parameters. If you change r while keeping α fixed, the effective step size changes too.
- Heuristics: r = 8–64 for style or format tasks and higher for new knowledge or skills. α = 2r is a common starting point (Raschka's sweeps). rsLoRA scales by α/√r so larger ranks stay stable.
- **Target modules**: apply to *all* linear layers (q, k, v, o, gate, up, down), not just q and v. QLoRA found this necessary to match full fine-tuning.
- LR: about 1e-4 to 2e-4 for LoRA versus about 1e-5 for full fine-tuning. Few epochs. Dropout 0.05–0.1 for small data.
**Follow-ups:**
- When should you use full fine-tuning? → Large domain shifts (continued pretraining on code or math) and when you have the compute.
- What is DoRA? → It splits weights into magnitude and direction and applies LoRA to the direction. Often closer to full fine-tuning at the same rank.
**Trap:** "A higher rank is always better." Beyond the task's intrinsic rank it adds parameters and overfitting risk with little gain.
**Source:** https://arxiv.org/abs/2106.09685, https://lightning.ai/pages/community/lora-insights/, https://arxiv.org/abs/2305.14314, https://arxiv.org/abs/2402.09353

---

## Multimodal LLM fundamentals

### L-44. How many tokens does an image cost in a LLaVA-style VLM, and what are the trade-offs between projection (early fusion into the LLM) and cross-attention designs?  `★★☆` `design`
**Why it's asked:** Token budgeting drives cost and latency for VLMs (automotive dashcam and document use cases).
**Strong answer:**
- LLaVA-1.5: CLIP ViT-L/14 at 336 px → (336/14)² = **576 visual tokens**, passed through an MLP projector into the LLM's input sequence. AnyRes/tiling (e.g. 4 tiles + 1 thumbnail) multiplies this to about 2.9K tokens. Video multiplies it again by the number of frames.
- **Projection / decoder-fusion** (LLaVA, Qwen-VL): simple and strong, and the LLM attends to the image fully. But image tokens fill the context and the KV cache, and the cost grows with resolution.
- **Cross-attention** (Flamingo, Llama 3.2 Vision): gated cross-attention layers in a frozen LLM (tanh gates start at 0, preserving text skills). Image tokens stay out of the sequence, at the cost of extra parameters.
**Follow-ups:**
- Why does OCR need high resolution? → Text strokes are only a few pixels wide. 336 px downsampling erases them, hence tiling.
- What is native multimodal / early fusion (e.g. Chameleon)? → Images become discrete tokens and are trained jointly from scratch. That also allows image generation.
**Trap:** "An image costs one token." It is often hundreds to thousands.
**Source:** https://arxiv.org/abs/2304.08485, https://arxiv.org/abs/2204.14198, https://huyenchip.com/2023/10/10/multimodal.html

### L-45. Your VLM confidently describes a pedestrian that isn't in the dashcam frame. Why do VLMs hallucinate objects, and how would you measure and reduce it?  `★★★` `debug`
**Why it's asked:** Safety-critical perception plus LLM evaluation, relevant to automotive.
**Strong answer:**
- Causes: **language priors** dominate weak visual evidence (on a street, "pedestrian" is likely); co-occurrence bias in caption data; low resolution or token compression losing small objects; and instruction-tuning data that rewards detailed descriptions.
- Measure: **POPE** (yes/no probing of present and absent objects with random, popular and adversarial negatives), CHAIR (hallucinated object rate in captions), plus task-specific tests on your own frames with ground-truth labels.
- Reduce: higher resolution or tiling, grounding (ask for boxes and cross-check with a detector), visual-contrastive decoding, preference tuning on hallucination pairs, and prompts that allow "not visible".
**Follow-ups:**
- Why "adversarial" negatives in POPE? → Probing objects that frequently co-occur with the scene exposes prior-driven errors.
- How would you deploy safely in a vehicle? → The VLM output is advisory only. Use deterministic detectors for control, log disagreements, and evaluate per ODD (operational design domain) slice.
**Trap:** "Lower the temperature to stop hallucinations." That makes the prior-driven answer more deterministic, not more grounded.
**Source:** https://arxiv.org/abs/2305.10355, https://huyenchip.com/2023/10/10/multimodal.html

---

## Rapid-fire (one-liners)
- Why does BM25 saturate term frequency? → Repeated mentions add diminishing evidence, controlled by k1 (about 1.2–2).
- The word2vec noise distribution? → unigram^0.75.
- How many attention-sink tokens does StreamingLLM keep? → About 4 initial tokens plus a recent window.
- Parameters per transformer layer? → ≈ 12·d² (4d² attention + 8d² MLP).
- Inference FLOPs per token? → ≈ 2N (+ 2·L·n_ctx·d for attention).
- Adam mixed-precision training memory per parameter? → About 16 bytes (plus activations).
- RoPE base in Llama 3? → 500,000 (Llama 2: 10,000).
- YaRN attention temperature? → √(1/t) = 0.1·ln(s) + 1.
- Mixtral 8×7B total vs active parameters? → About 46.7B total, about 12.9B active.
- DeepSeek-V3 total vs active parameters? → 671B total, 37B active.
- Chinchilla tokens per parameter? → About 20. Llama 3 8B used about 1,900.
- Typical DPO β? → About 0.1.
- GRPO advantage? → (r_i − mean) / std within the group, with no critic.
- H100 bf16 ridge point? → About 295 FLOPs/byte, so decode needs a batch of about 300 to become compute-bound.
- Llama-2-70B KV cache per token in bf16? → About 320 KB (GQA, 8 KV heads).
- Speculative decoding acceptance rate? → α = 1 − TV(p, q).
- Unbiased pass@k estimator? → 1 − C(n−c, k) / C(n, k).

## Best sources for this topic
- https://kipp.ly/transformer-inference-arithmetic/ — the canonical first-principles derivation of KV-cache size, latency and batch-size math.
- https://jax-ml.github.io/scaling-book/ — Google's "How to scale your model". Rooflines, sharding and inference math at staff depth.
- https://lilianweng.github.io/posts/2024-11-28-reward-hacking/ — the most complete survey of reward hacking in RLHF and RLVR.
- https://magazine.sebastianraschka.com/p/understanding-reasoning-llms — a clear map of reasoning-model training (R1, RLVR, distillation, test-time compute).
- https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison — side-by-side comparison of modern architectures (norm placement, MoE, MLA, sinks).
- https://huggingface.co/blog/moe — MoE explained with load balancing, capacity and serving trade-offs.
- https://arxiv.org/abs/2305.18290 — the DPO paper. The derivation section is exactly what interviewers ask.
- https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1 — the best public write-up of pretraining data ablations (dedup, filtering, edu classifier).
- https://arxiv.org/abs/2404.06654 — RULER, showing why NIAH overstates effective context.
- https://www.adamcasson.com/posts/transformer-flops — step-by-step FLOP accounting behind 6ND.
