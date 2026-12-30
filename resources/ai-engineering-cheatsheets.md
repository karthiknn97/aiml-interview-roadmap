# AI Engineering cheat sheets (index)

157 one-topic poster cheat sheets from [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) (MIT License, (c) 2026 Rohit Ghumare - see [LICENSE](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/LICENSE)). Every link opens the sheet in the upstream repository.

**★ = core for Applied AI/ML interviews - read these first.** Treat numeric defaults/speed-ups as heuristics; the distributed-training sheet was flagged for memory-arithmetic inconsistencies - cross-check with the gems.

## Math & statistics

| | Sheet | What it covers |
|---|---|---|
| ★ | [Calculus, Gradients and Convex Optimization](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/calculus-optimization.md) | Derivatives, autodiff, GD, momentum, Adam, Newton and convexity tests. From-scratch Python and PyTorch. |
| ★ | [Information Theory and Numerical Stability](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/information-numerics.md) | Entropy, cross-entropy and KL, stable softmax and log-sum-exp, float formats, PCA and distance choice. |
| ★ | [Linear Algebra for ML](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/linear-algebra.md) | Vectors, transforms, eigenvalues, SVD and Ax = b solvers. From-scratch Python and NumPy from the lessons. |
| ★ | [Probability and Statistics for ML](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/probability-statistics.md) | Distributions, Bayes, tests, bootstrap, sampling from logits and Markov chains. From-scratch Python and SciPy. |
|  | [Math for Machine Learning](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/math-for-ml.md) | Gradients, probability, information, optimizers, decompositions and float safety. NumPy, SciPy and PyTorch. |
|  | [Complex Numbers, Fourier and Signals](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/signals-fourier.md) | Complex rotations, DFT and FFT, windows, sampling, spectrograms, mel filterbanks and MFCCs. Python from the lessons. |

## Classical ML & data

| | Sheet | What it covers |
|---|---|---|
| ★ | [Classical Machine Learning](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/classical-ml.md) | Fit, validate, tune and fix regression, classification and clustering models with scikit-learn. |
| ★ | [Feature Engineering and Pipelines](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/feature-engineering.md) | Impute, scale, encode, select and ensemble inside one leak-free pipeline. Python from the lessons. |
| ★ | [Model Evaluation, Bias-Variance and Tuning](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ml-evaluation-metrics.md) | Splits and cross-validation, metric formulas, bias-variance diagnosis, search strategies and imbalanced classes. |
| ★ | [Classical Models Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ml-model-comparison.md) | Linear and logistic regression, trees and forests, SVM, KNN and Naive Bayes side by side, with when to use each. |
|  | [Data Quality and Dataset Gates](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/data-quality-workbenches.md) | Load and split data with a seed, repair CSV cells, gate rows on a contract, audit leaks and rehearse migrations. |
|  | [Bias, Fairness and Differential Privacy](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/fairness-privacy.md) | Measure bias, pick a fairness criterion, train with DP-SGD and audit the privacy claim. Stdlib Python toys. |
|  | [Graphs and Knowledge Graphs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/graphs-knowledge-graphs.md) | Graph matrices, Laplacian and message passing, entity linking, relation extraction and hybrid graph memory. |
|  | [Notebooks, Data Files and Profiling](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/notebooks-data-profiling.md) | Run notebooks safely, load and split datasets, keep big files out of git, profile time and memory, catch silent AI bugs. |
|  | [Time Series Fundamentals](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/time-series.md) | Check stationarity, build lag features, validate walk-forward, beat naive baselines. Random walks and Markov chains. |
|  | [Clustering, Dimensionality Reduction and Anomalies](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/unsupervised-anomaly.md) | Cluster, reduce and flag outliers without labels. K-Means, DBSCAN, GMM, PCA, Isolation Forest, LOF. |

## Deep learning & training

| | Sheet | What it covers |
|---|---|---|
| ★ | [CNN Architectures and Transfer Learning](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/cnn-architectures.md) | Size convolutions, build LeNet to ResNet, train a classifier and fine-tune a pretrained backbone. PyTorch and NumPy. |
| ★ | [Training Neural Networks](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/deep-learning-training.md) | Pick the optimizer, init, normalization, regularization and schedule. Then debug the run when the loss misbehaves. |
| ★ | [DDP, FSDP, ZeRO and Pipeline Parallel](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/distributed-training.md) | Pick a parallelism, size the memory, wire the collectives and fix the hangs. PyTorch gloo on CPU. |
| ★ | [Debugging Neural Network Training](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/nn-debugging.md) | Find silent training bugs from the symptom. Checks, thresholds, init rules, clipping and AMP order, profilers. |
| ★ | [Optimizers and Learning Rate Schedules](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/optimizers-schedules.md) | Pick SGD, Adam or AdamW, shape the learning rate, then clip, scale and accumulate gradients safely. |
| ★ | [PyTorch Essentials](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/pytorch-essentials.md) | Tensors, autograd, nn.Module, the training loop, DataLoader and devices, from the lessons. |
| ★ | [Training Memory, Accumulation and Checkpoints](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/training-memory-checkpoints.md) | Fix NaN steps, memory limits, accumulation scale and broken resumes. Clip, AMP, recompute, atomic checkpoints. |
|  | [GANs from DCGAN to StyleGAN](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/gans.md) | Losses, DCGAN code, Pix2Pix, CycleGAN and StyleGAN. Defaults, failure signatures and fixes. |
|  | [Train and Load a GPT from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/gpt-from-scratch-training.md) | Build the 124M GPT, train it with AdamW and cosine warmup, load GPT-2 weights, gate the pipeline. |
|  | [JAX against PyTorch](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/jax-vs-pytorch.md) | Eager tape autograd against traced, compiled pure functions. The same MNIST MLP in both, with APIs and gotchas. |
|  | [Neural Network Basics](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/neural-net-basics.md) | Perceptron, forward pass, backprop, loss choice and a mini framework. Formulas, shapes, defaults and fixes. |
|  | [RNNs, Seq2Seq and N-gram Models](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/rnns-seq2seq.md) | TextCNN, LSTM and GRU, encoder-decoder with teacher forcing, beam search, BLEU, Kneser-Ney and why attention won. |

## Computer vision

| | Sheet | What it covers |
|---|---|---|
| ★ | [Computer Vision](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/computer-vision.md) | Preprocess, convolve, classify, fine-tune, detect, segment and patchify images. PyTorch and NumPy from the lessons. |
| ★ | [Detection and Segmentation Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/detection-segmentation.md) | Boxes, pixel masks, instance masks, keypoints and text-prompted masks. Outputs, losses, metrics and fixes side by side. |
| ★ | [Self-Supervised Vision, CLIP and Retrieval](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/self-supervised-clip.md) | Pretrain without labels, align images and text, classify zero-shot, shape embeddings and search them. PyTorch. |
| ★ | [Video, Depth and 3D Vision](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/video-3d-vision.md) | Sample frames, model time, render NeRFs and Gaussian splats, predict depth and track objects across frames. |
| ★ | [Vision Pipelines and Edge Deployment](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/vision-edge-deployment.md) | Measure, quantise, export and serve a vision pipeline. Size LLM decode on edge targets by memory bandwidth. |
| ★ | [Vision Transformers and Patch Tokens](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/vision-transformers.md) | Patchify, embed, add CLS and position, run pre-LN blocks. Token counts, parameter math and any-resolution packing. |
|  | [ControlNet, Inpainting and Image Editing](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/image-editing-control.md) | Diffusers calls for text to image, img2img, inpainting, LoRA and ControlNet. Knobs, defaults and fixes. |
|  | [GANs, Diffusion and Flow Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/image-generation-compared.md) | GAN, DDPM, latent diffusion, DiT with rectified flow, flow matching and VAR. Targets, steps, code and fixes. |
|  | [OCR and Document Understanding](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ocr-documents.md) | Train CTC OCR, pick a document stack, retrieve pages with MaxSim and approve fields against exact source spans. |

## NLP & transformer / LLM internals

| | Sheet | What it covers |
|---|---|---|
| ★ | [Attention Variants Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/attention-variants.md) | Full, sliding window, strided, BigBird, differential and native sparse attention. Cost, KV cache, code, fixes. |
| ★ | [BERT, GPT and T5 Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/bert-gpt-t5.md) | Encoder-only, decoder-only and encoder-decoder side by side. Objectives, masks, blocks, decoding and when to pick each. |
| ★ | [Mixture of Experts and Hybrid Architectures](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/moe-hybrid-architectures.md) | Routers, experts, aux-loss-free balance, MLA, DeepSeek-V3 counts and Jamba SSM hybrids. Formulas and stdlib calculators. |
| ★ | [Positional Encoding: Sinusoidal, RoPE, ALiBi](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/positional-encoding.md) | Pick, build and check a position scheme. Sinusoidal, learned, RoPE, YaRN and ALiBi side by side, in Python. |
| ★ | [Scaling Laws and Pre-Training](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/scaling-laws-pretraining.md) | Chinchilla math, over-training, the data pipeline from raw text to packed batches, and a mini GPT training loop. |
| ★ | [Tokenization and BPE](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/tokenization.md) | Train, encode and decode a byte-level BPE tokenizer, then slice the id stream into training windows. |
| ★ | [Transformers and Attention](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/transformers-attention.md) | Compute attention, mask it, split heads, add positions and stack the block. PyTorch and NumPy from the lessons. |
|  | [Pre-Training Data Pipelines](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/pretraining-data.md) | Clean, dedup, download, tokenize, shard and window a pretraining corpus. Python from the lessons. |
|  | [NER, POS Tagging and Coreference](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/sequence-labeling.md) | BIO tags, CRF and HMM taggers, Viterbi, dependency parses, coreference clusters and entity linking to a KB. |
|  | [Summarization, QA, NLI and Multilingual NLP](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/summarization-qa-nli.md) | Summarize, answer, check entailment and transfer across languages. Models, metrics, defaults and failures. |
|  | [Classic Text Processing and TF-IDF](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/text-processing-classic.md) | Tokenize, stem, lemmatize, count, weight with TF-IDF, classify sentiment and find topics with LDA or BERTopic. |
|  | [Word2Vec, GloVe and FastText](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/word-embeddings.md) | Count words, weight them with TF-IDF, train dense vectors and split rare words into subwords. Python from the lessons. |

## Fine-tuning & alignment

| | Sheet | What it covers |
|---|---|---|
| ★ | [Fine-Tuning with LoRA](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/lora-fine-tuning.md) | Add LoRA adapters, load a 4-bit base for QLoRA, mask SFT labels, train, merge and debug. PyTorch, PEFT and bitsandbytes. |
| ★ | [RLHF, DPO and Preference Tuning](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/rlhf-dpo.md) | Reward model plus PPO against DPO and its family. Losses, beta and KL settings, failure modes and fixes. |
|  | [Alignment Training: Instructions, DPO Family, RLAIF](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/alignment-training.md) | Pick and tune RLHF, DPO, IPO, KTO, SimPO, ORPO, BPO and Constitutional AI. Losses, defaults and failures. |
|  | [Constitutional AI and Input/Output Classifiers](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/constitutional-classifiers.md) | Critique-and-revise training, tier resolution, input and output rails, their bypasses, and a YAML rules engine. |
|  | [Self-Taught Reasoning and Self-Improvement](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/self-improving-reasoning.md) | Generate, grade, keep, retrain. STaR, GRPO, AlphaEvolve and DGM loops, their numbers, and the evaluator traps. |

## Inference & serving

| | Sheet | What it covers |
|---|---|---|
| ★ | [Edge Inference Targets](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/edge-inference.md) | Pick an edge target and a quantization format. Bandwidth ceilings, formats, export steps and on-device measurement. |
| ★ | [Inference Optimization: KV Cache, Quantization, Batching](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/inference-optimization.md) | KV cache, quantization, batching and speculation. Formulas, scheduler numbers and the mistakes that cost latency. |
| ★ | [LLM Cost, Caching and Batch APIs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/llm-cost-caching.md) | Price each call, cache prefixes and meanings, batch offline work and cap spend. Python and Rust from the lessons. |
| ★ | [Quantization Formats Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/quantization.md) | Pick a weight format by hardware, engine and workload. Bits, memory, commands and the traps that cost accuracy. |
| ★ | [Speculative Decoding: Draft, EAGLE, MTP](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/speculative-decoding.md) | Draft and verify with no quality loss. Vanilla, Medusa, EAGLE-3 and MTP drafts, speedup math, vLLM config, gates. |
| ★ | [LLM Serving with vLLM](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/vllm-serving.md) | Install, start, size, tune and debug a vLLM 0.31.0 server. Flags, defaults, metrics and known failures. |
|  | [Async, Hogwild and Disaggregated Inference](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/async-disaggregated-inference.md) | Share, split, route and offload the KV cache. Formulas, crossover numbers and the cases where each method loses. |
|  | [Inference Metrics and Load Testing](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/inference-load-testing.md) | Find why a load test lies. TTFT, TPOT, goodput, P99, realistic prompts, retry storms and hedged reads. |
|  | [LLM Routing and AI Gateways Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/llm-routing-gateways.md) | Pick a gateway, set aliases and fallback chains, route cheap or frontier, and hedge slow safe reads. |
|  | [Managed Platforms and Self-Hosting Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/managed-llm-platforms.md) | Pick a hyperscaler, an inference platform or a self-hosted engine. Price it, size it, cut cold starts. |
|  | [Serving Engines Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/serving-engines-compared.md) | vLLM, SGLang, TRT-LLM and llama.cpp side by side. Schedulers, KV reuse, precision, offload and the pick. |
|  | [LLM Serving with SGLang](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/sglang-serving.md) | Start, size, measure and fix an SGLang server. SGLang 1.0. |

## RAG, prompting & context

| | Sheet | What it covers |
|---|---|---|
| ★ | [Context Engineering and Agent Memory](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/context-engineering.md) | Budget the window, order the context, page memory in and out, fuse memory stores and persist agent state. |
| ★ | [Embeddings and Vector Search](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/embeddings-vector-search.md) | Encode text, pick a metric, size the vectors, choose an index and fix bad recall. Python, NumPy and FAISS. |
| ★ | [Prompt Engineering](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/prompt-engineering.md) | Write the prompt, add examples and reasoning, vote, and budget the context window. Python from the lessons. |
| ★ | [Retrieval-Augmented Generation (RAG)](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/rag.md) | Chunk, index, retrieve, fuse, rerank, generate with citations and grade each stage. Python from the lessons. |
| ★ | [Production RAG Chatbots and Freshness](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/rag-production.md) | Filter, fuse, cache, guard and cite. Keep the index fresh and grade every ranking change. |
| ★ | [Structured Outputs and Constrained Decoding](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/structured-outputs.md) | Get valid JSON every time. Schemas, strict mode, logit masks, validators, retries and the output guard project. |
|  | [Multimodal and Vision-Native RAG](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/multimodal-rag.md) | Embed page images, score with MaxSim, fuse modalities, cite evidence regions. Python and TypeScript from the lessons. |

## Agents, tools & MCP

| | Sheet | What it covers |
|---|---|---|
| ★ | [Why Agents Fail](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-failure-modes.md) | Find missed violations, measure failure rates and trace which calls depended on a bad result. |
| ★ | [ReAct, ReWOO, Reflexion and Tree of Thoughts](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-reasoning-patterns.md) | Pick, build and stop an agent reasoning loop. ReAct, ReWOO, Reflexion, ToT, LATS, Self-Refine, CRITIC and CoT. |
| ★ | [Model Context Protocol (MCP)](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/mcp.md) | Build, call and serve stateless MCP 2026-07-28 servers over stdio and Streamable HTTP. |
| ★ | [Multi-Agent Systems](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/multi-agent.md) | Agents, handoffs, shared state and orchestrators. Pick a pattern, vote, checkpoint and fix the known failures. |
| ★ | [Tool Calling and Structured Outputs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/tool-calling.md) | Declare tools, read calls, return results, run calls in parallel, stream arguments, and force JSON that validates. |
|  | [A2A Protocol](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/a2a.md) | Cards, messages, tasks, states, the three bindings, errors and the 0.3 layer of A2A 1.0.1. Facts from the manual. |
|  | [A2A and Agent Communication Protocols](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/a2a-and-agent-messaging.md) | MCP, A2A, ACP, ANP and FIPA-ACL side by side. Agent Cards, tasks, wire names and failures. A2A 1.0.1. |
|  | [Agent Benchmarks: SWE-bench to OSWorld](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-benchmarks.md) | Pick the benchmark, gate on the right tests, check contamination and compare runs on equal denominators. |
|  | [Agent Frameworks Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-frameworks-compared.md) | Pick LangGraph, CrewAI, AutoGen, Agno, Mastra, an agent SDK or plain Python by problem shape, state and routing cost. |
|  | [Agent Harness Engineering](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-harness.md) | The code around the model. Loop contract, hooks, budgets, tools, gates, sandbox, traces and workbench files. |
|  | [Agent Planning: Workflows, HTN, Plan-Execute](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-planning.md) | Pick a workflow, an HTN or evolutionary planner, or a replanning executor. Stdlib Python from the lessons. |
|  | [Agent Skills: Discovery, Invocation, Routing](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-skills.md) | Write, install, discover, invoke and route SKILL.md packages. Validators, catalogs, router and installer projects. |
|  | [Agent State Machines and Durable Graphs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-state-graphs.md) | State, nodes, edges, reducers, checkpoints, interrupts and leased job recovery. LangGraph and a Go job queue. |
|  | [Agent Tool Use and Skill Libraries](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-tool-use-skills.md) | Define, validate, dispatch and secure tool calls. Store skills as code, retrieve, compose and refine them. |
|  | [Repo Memory, Init Scripts and Handoffs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/agent-workbench-ops.md) | Frame the task, keep state in schema-checked files, probe before start, and end each session with a handoff packet. |
|  | [Autonomous Agents and Permissions](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/autonomous-agents.md) | Run an agent unattended with limits. Permission modes, budgets, kill switches, durable execution, approvals, rollback. |
|  | [Self-Improving and Research Agents](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/autonomous-research.md) | Generator plus evaluator loops, self-editing agents, research loops, RSI gaps and the controls for each. |
|  | [Coding Agents: Landscape and Capstones](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/coding-agents.md) | Pick a scaffold, set the budgets and gates, run the capstone agents and the three coding-agent projects. |
|  | [Debate, Roles and Review Panels](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/debate-and-roles.md) | Run N agents for R rounds, split work into planner, executor, critic and verifier, and gate reviews with a quorum. |
|  | [Delegation, Isolation and Feedback Ratchets](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/delegation-feedback.md) | Plan from evidence, split work by exclusive ownership, and promote each correction to the earliest owning layer. |
|  | [Embodied VLAs and Computer-Use Agents](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/embodied-computer-use.md) | Action formats for robots, GUI action schemas, safety gates and bounded agent loops for browsers and desktops. |
|  | [Negotiation, Simulation and Agent Economies](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/emergent-agent-societies.md) | Contract Net, OG-Narrator bargaining, Smallville memory, Theory of Mind tests, Shapley credit and second-price auctions. |
|  | [Eval-Driven Agent Development](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/eval-driven-agents.md) | Compare cases by ID, check required outcomes and test the judge against human decisions. |
|  | [MCP Clients and Transports](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/mcp-client-transports.md) | Probe, merge and route MCP 2026-07-28 peers over stdio and Streamable HTTP. Retry MRTR rounds. Frame JSON-RPC. |
|  | [MCP Gateways, Registries and Conformance](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/mcp-gateways-operations.md) | Route through a stateless gateway, admit registry versions, catch drift, test the wire and gate releases. |
|  | [MCP Security and Authorization](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/mcp-security-auth.md) | Find and fix token refusals, poisoned tool metadata and injected content. CIMD, PKCE, iss, audience and PVE checks. |
|  | [Building an MCP Server](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/mcp-server-build.md) | Validate, dispatch, wrap and cache a stateless MCP 2026-07-28 server. Tools, resources, prompts, policy. |
|  | [MCP Tasks, Elicitation and Apps](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/mcp-tasks-elicitation-apps.md) | Explicit scope, MRTR elicitation, durable Tasks, Apps UI resources and safe cancellation on MCP 2026-07-28. |
|  | [Multi-Agent Case Studies and Eval Farms](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/multi-agent-case-studies.md) | Three 2026 reference systems, the software team capstone, and a fenced, resumable eval farm in Go. |
|  | [Orchestration Patterns Compared](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/orchestration-patterns.md) | Pick supervisor, swarm, hierarchical, debate or a plain workflow. Stdlib Python from the lessons. |
|  | [Production Agent Runtimes and Queues](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/production-agent-runtimes.md) | Pick a runtime shape, checkpoint and replay, lease and fence jobs, retry scoped reads. Python and Go. |
|  | [Research Agent Pipeline from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/research-agent-pipeline.md) | Generate hypotheses, retrieve papers, run sandboxed experiments, judge results, and publish a cited report. |
|  | [Paper Writer, Critic and Iteration](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/research-agent-writing.md) | Schedule experiments with UCB, iterate a draft with a five-score critic, and emit LaTeX, BibTeX and a manifest. |
|  | [Sandbox Policy Ladder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/sandbox-policy.md) | Pick the least costly isolation profile, refuse bad calls in a runner, and set sbx network, secret and safety policy. |
|  | [Skill Permissions, Evals and Supply Chain](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/skill-trust-evals.md) | Review skill actions before they run, isolate them, gate each release by eval layer and scan bundles. |
|  | [Swarm Optimization and MARL for Agents](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/swarm-optimization.md) | PSO and ACO for prompts and routing, queue swarms, and MADDPG, QMIX, MAPPO and self-play set side by side. |

## Evaluation, safety & security

| | Sheet | What it covers |
|---|---|---|
| ★ | [Guardrails, Moderation and Redaction](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/guardrails-moderation.md) | Check input and output, route classifier verdicts, redact spans and gate tool calls. Python and Rust from the lessons. |
| ★ | [Evaluating LLMs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/llm-evaluation.md) | Specify tasks, score them, judge with a rubric, calibrate, rank with intervals and test long context. |
|  | [Cards, Provenance, Regulation and Welfare](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ai-governance.md) | EU AI Act dates, four regimes, three cards, AB 2013 fields, welfare EV and the external evaluators. |
|  | [AI Safety and Red Teaming](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ai-safety.md) | Name the attack, detect it, measure refusals, gate the output and audit alignment. Phase 18 and 19 lessons. |
|  | [Prompt Injection Incidents and AI CVEs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ai-security-incidents.md) | Find, trace and block indirect prompt injection. EchoLeak chain, PVE validator, rule detector, tool call firewall. |
|  | [Mesa-Optimizers, Scheming and AI Control](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/deceptive-alignment.md) | Terms, evidence, numbers, toy code and control protocols for deceptive alignment. Phase 18 lessons 6 to 10. |
|  | [Frontier Safety Frameworks and External Evals](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/frontier-safety-frameworks.md) | RSP v3.0, PF v2 and FSF v3 side by side, plus METR horizons, WMDP, CAIS, CAISSI and the 2025 dual-use evidence. |
|  | [Evaluating Generative Models](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/generative-evaluation.md) | FID, CLIP score, CMMD, Elo, WER, MOS, SECS, EER and FAD. Code, sample sizes and the ways each number fails. |
|  | [Secrets, Audit Logs and Compliance](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/security-compliance.md) | Vault-backed keys, PII scrubbing, audit logs, signed webhooks, framework controls and AI law dates. |
|  | [Speaker Verification, Spoofing and Watermarks](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/voice-security.md) | Enroll, score and threshold speakers, detect spoofed audio, and mark every generation with a watermark and C2PA. |

## MLOps, infra & system design

| | Sheet | What it covers |
|---|---|---|
| ★ | [OpenTelemetry GenAI and Agent Observability](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/genai-observability.md) | Emit gen_ai.* spans, sample traces, export metrics, pick a platform and debug a trace. Stdlib code from the lessons. |
| ★ | [GPU Autoscaling on Kubernetes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/gpu-kubernetes.md) | Nodes with Karpenter, gangs with KAI Scheduler, replicas on queue depth, cache-aware routing, event storyboards. |
| ★ | [ML System Design, Drift and Feature Stores](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ml-system-design.md) | Frame the task, price serving, beat baselines, roll out safely, catch drift and training-serving skew. |
| ★ | [Shipping a Production LLM App](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/production-llm-app.md) | Request pipeline, retries, fallback chains, SSE streams, resume, demo limits and a fallback gateway. |
|  | [Docker Sandboxes for Agents](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/docker-sandboxes.md) | Run an agent in a microVM, control its network and keys, get its commits back. sbx 0.47.0, docker-agent 1.149.0. |
|  | [Git, Shell and Linux for AI Work](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/git-shell-linux.md) | Commit and branch, pipe and filter logs, keep runs alive in tmux, move files to a GPU box and fix Linux errors. |
|  | [GPUs, Cloud, Docker and API Keys](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/gpu-cloud-docker-keys.md) | Check the GPU, size a model for VRAM, run CUDA in Docker, store API keys and fix API errors. |
|  | [End-to-End LLM and Fine-Tuning Pipeline](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/llm-pipeline-capstone.md) | Plan, run and gate a hashed stage DAG. Head swap, SFT loss mask and DPO loss from the capstones, with defaults. |
|  | [Shadow, Canary and A/B Tests for LLMs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/progressive-delivery.md) | Shadow runs, canary gates, fast rollback, sequential A/B tests, chaos guards and config drift reports. |
|  | [Python Dev Environment for AI](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/python-dev-environment.md) | Install uv, make one venv per project, pin with lockfiles, check the route, set up VS Code and avoid silent Python bugs. |
|  | [SRE, Incidents and Postmortems for AI](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/sre-for-ai.md) | Triage LLM incidents with agents, gate every fix, write evidence-bound postmortems and compact logs for an assistant. |

## Reinforcement learning

| | Sheet | What it covers |
|---|---|---|
| ★ | [Reinforcement Learning](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/reinforcement-learning.md) | MDPs, value methods, policy gradients, PPO, RLHF and GRPO. Formulas, update lines and diagnostics from Phase 9. |
| ★ | [Value Methods against Policy Methods](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/value-vs-policy-rl.md) | Q-learning, SARSA, DQN, REINFORCE, A2C and PPO side by side. Targets, defaults, diagnostics and fixes. |
|  | [Multi-Agent RL and Sim-to-Real](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/marl-sim-to-real.md) | CTDE, value decomposition, self-play, domain randomization and VLA action formats. Formulas, numbers and fixes. |
|  | [RL Post-Training with Miles](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/miles-rl.md) | Run GRPO on one GPU, watch the run, stop a dead engine and fix the common failures. |

## Multimodal, vision-language, audio & generation

| | Sheet | What it covers |
|---|---|---|
| ★ | [Diffusion and Generative Models](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/diffusion-models.md) | Train and sample a VAE, a GAN, DDPM, latent diffusion and flow matching, then measure them. Toy Python from the lessons. |
| ★ | [Vision-Language Model Architectures](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/vlm-architectures.md) | ViT, bridge, LLM. Projector, Q-Former, Perceiver, gated cross-attention, training stages and recipe numbers. |
|  | [Speech Recognition and Whisper](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/asr-whisper.md) | Decode CTC, run and tune Whisper, gate with VAD, and ship a WAV to captions pipeline. |
|  | [Audio Features, Classification and Metrics](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/audio-features.md) | Sample, frame, window, mel, MFCC, classify and score audio. Stdlib Python from the lessons. |
|  | [Music Generation and Audio-Language Models](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/audio-generation-alms.md) | Codec tokens, MusicGen, audio encoders and projectors, Thinker and Talker, TTFAB budgets and audio pitfalls. |
|  | [Text-to-Speech, Voice Cloning and Codecs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/tts-voice-cloning.md) | Text to phonemes to mel to waveform, clone with consent and a watermark, and tokenize audio with RVQ codecs. |
|  | [Unified Multimodal Models](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/unified-multimodal.md) | Pick a unified design. Discrete NTP, two-loss diffusion, masked diffusion, decoupled encoders, next-scale, any-to-any. |
|  | [Video and 3D Generation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/video-3d-generation.md) | Video DiT patches and divided attention, world models, Gaussian splats, NeRF and multi-view 3D. Formulas and fixes. |
|  | [Video-Language Models and Long Video](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/video-language.md) | Sample frames, budget tokens, encode time, ground events and index long video with timestamped answers. |
|  | [Build a VLM from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/vlm-from-scratch.md) | Patch embed, ViT encoder, MLP projector, cross-attention decoder, InfoNCE plus LM pretraining, R@K, EM and BLEU-4. |
|  | [Open VLM Families: LLaVA, Qwen-VL, InternVL](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/vlm-model-families.md) | LLaVA, LLaVA-OneVision, Qwen-VL and InternVL3 side by side: connector, resolution, video, tokens and training. |
|  | [Real-Time Voice Assistants](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/voice-assistants-realtime.md) | VAD, turn detection, barge-in, latency budgets and full-duplex speech for a voice agent that answers in time. |

## Other / niche

| | Sheet | What it covers |
|---|---|---|
|  | [AI Tutors and Learning Tools](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/ai-tutor-learning-tools.md) | Trace mastery, ground every card in a source, plan paths and materials, and suggest words from your own corpus. |
|  | [Decision, Change and Tutorial Tools](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/decision-briefing-tools.md) | Four evidence tools. Score options, brief page changes, check API tutorials and compare local model runs. |
|  | [Chatbots and Dialogue State Tracking](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/dialogue-systems.md) | Route turns, run the agent loop, track slots across turns and budget the context window. Python from the lessons. |
|  | [Localization and Glossary Tools](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/localization-workbenches.md) | Run, feed and check three review-first localization projects. Pick a multilingual model and a source language. |
|  | [Personal Organizer Agents](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/personal-organizer-agents.md) | Five local organizer projects. What each builds, how to run it, its inputs, outputs, review files and checks. |
|  | [Outcomes, Workflows, Risks and Specs](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/product-discovery.md) | Frame the outcome, ground the workflow, rank assumptions, pick a slice, write the spec, set metrics, choose a stage. |
|  | [Binary Analysis Tools from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/re-from-scratch-tools.md) | Read ELF and Mach-O, decode x86-64, build the CFG, lift to C and prove it. Python stdlib only. |
|  | [Reverse Engineering with rea](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/reverse-engineering.md) | rea 6.7.0 with Ghidra 12.1.4: inspect binaries, read Evidence records and compare bundles. |
|  | [Text Workflow Desks](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/text-workflow-desks.md) | Triage email, extract actions, rewrite prose, group feedback and write changelogs. Every output waits for review. |
|  | [Diagram, Chart and Infrastructure Explainers](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/cheatsheets/visual-explainers.md) | Four local explainer projects. Run them, feed them, read their outputs and fix their errors. |
