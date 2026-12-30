# Flashcards — 03 Deep Learning
Answer out loud first, then check. Mark the ones you hesitate on in your gap log ([template](../templates/gap-log.md)).

**Q:** Explain backpropagation in one minute.
**A:** It is reverse-mode automatic differentiation on the computation graph. The forward pass caches activations. The backward pass applies the chain rule from the loss to the parameters, multiplying each node's local Jacobian by the upstream gradient. The cost is about 2–3× a forward pass, and activation memory dominates. Gradient checkpointing trades extra compute for lower memory.

**Q:** Why do gradients vanish or explode, and what are the fixes?
**A:** Repeated multiplication by Jacobians with norm < 1 or > 1 across many layers or time steps, made worse by saturating activations. Fixes: ReLU-family activations, careful initialization (Xavier/He), normalization layers, residual connections, gated RNNs (LSTM/GRU), and gradient clipping for explosions.

**Q:** Xavier/Glorot vs He initialization.
**A:** Both keep activation variance constant across layers. Xavier: Var(W) = 2/(fan_in + fan_out), suited to tanh and sigmoid. He: Var(W) = 2/fan_in, which compensates for ReLU zeroing half of its inputs.

**Q:** BatchNorm vs LayerNorm (vs GroupNorm/RMSNorm).
**A:** BatchNorm normalizes each channel over the batch (and spatial) dimensions, uses running statistics at inference, and depends on batch size — common in CNNs. LayerNorm normalizes over the features of each sample, so it is independent of batch size — standard in transformers and RNNs. GroupNorm normalizes over channel groups and suits small-batch detection and segmentation. RMSNorm drops mean-centring and is used in Llama.

**Q:** How does dropout work at training vs inference time?
**A:** During training it zeroes activations with probability p and scales the survivors by 1/(1−p) (inverted dropout). At inference it is a no-op. It acts like an ensemble of thinned networks. Watch for the interaction with BatchNorm (variance shift), and note that modern LLMs often use little or no dropout during pretraining.

**Q:** Compare ReLU, LeakyReLU, GELU, SiLU/Swish and the sigmoid/tanh family.
**A:** ReLU is cheap and sparse but can "die" (stay at 0). LeakyReLU fixes dying units. GELU (x·Φ(x)) is a smooth gate used in BERT and GPT. SiLU (x·σ(x)), and SwiGLU built on it, appear in Llama, PaLM and EfficientNet. Sigmoid and tanh saturate, so they are kept for gates and output layers.

**Q:** Cross-entropy vs MSE for classification.
**A:** CE with softmax gives the gradient p − y, which stays strong even when predictions are confidently wrong. MSE with sigmoid or softmax has gradients that vanish under saturation and is non-convex in the logits. CE is also the maximum-likelihood objective for a categorical distribution.

**Q:** How do you debug a network that won't train?
**A:** Overfit a single batch first; if you can't, there's a bug. Check data and labels visually, normalization, that the loss is correct for the output (logits vs probabilities), the learning-rate range (LR finder), gradient norms per layer, NaNs (fp16 overflow, log(0)), and that train/eval mode is set correctly. Start with a simple baseline and add complexity one step at a time.

**Q:** Loss curve diagnostics: what do a spiky loss, a plateau from the start, and validation rising while training falls each mean?
**A:** A spiky or diverging loss means the LR is too high, there is no warmup, or there are bad batches; clip gradients. A plateau from step 0 means the LR is too low, there is a bug, dead ReLUs, or the data isn't shuffled. Validation loss rising while training loss falls is overfitting: add regularization, augmentation and early stopping.

**Q:** Batch size vs learning rate — what is the relationship?
**A:** Larger batches give lower-variance gradients, and you can scale the LR roughly linearly with batch size (with warmup). Very large batches can hurt generalization (sharp minima) and give diminishing returns. Use gradient accumulation to simulate large batches when memory is limited.

**Q:** What is mixed-precision training and why use bf16 over fp16?
**A:** Matmuls run in 16-bit while fp32 master weights are kept, giving roughly 2× throughput and half the memory. fp16 has a narrow exponent range and needs loss scaling to avoid gradient underflow. bf16 has the same exponent range as fp32, so no loss scaling is needed; it is the preferred choice on A100/H100.

**Q:** How do you fit a model that doesn't fit in GPU memory?
**A:** Gradient checkpointing, mixed precision, gradient accumulation and 8-bit optimizers. Data parallelism with sharding (ZeRO/FSDP shards optimizer state, gradients and parameters), tensor parallelism (split matmuls), pipeline parallelism (split layers), and CPU or NVMe offload.

**Q:** Rule of thumb for the training memory of a model with N parameters (mixed precision + Adam)?
**A:** About 16 bytes per parameter: 2 (bf16 weights) + 2 (gradients) + 12 (fp32 master weights + Adam m and v), plus activations. A 7B model therefore needs about 112 GB before activations, which is why you shard with FSDP/ZeRO or use LoRA.

**Q:** RNN vs LSTM vs GRU.
**A:** A vanilla RNN suffers vanishing gradients over long sequences. An LSTM adds a cell state with input, forget and output gates, giving an additive memory path. A GRU merges these into update and reset gates and has fewer parameters. All are sequential (no parallelism over time), which transformers fix.

**Q:** What is attention, mathematically?
**A:** softmax(QKᵀ/√d_k)·V. Each query takes a weighted average of the values, with weights given by query–key similarity. Scaling by √d_k keeps dot-product variance around 1 so the softmax doesn't saturate. Multi-head attention runs h such operations in parallel subspaces and concatenates them.

**Q:** Residual connections — why do they help?
**A:** y = x + F(x) provides an identity path for gradients, mitigating vanishing gradients and letting each block learn a refinement. This made 100+ layer networks (ResNet) and deep transformers trainable, and it smooths the loss landscape.

**Q:** Early stopping, weight decay and label smoothing — what does each do?
**A:** Early stopping halts when the validation metric stops improving (implicit regularization). Weight decay is an L2-like penalty; AdamW applies it decoupled from the adaptive update. Label smoothing replaces one-hot targets with (1−ε, ε/K), reducing over-confidence and improving calibration.

**Q:** Autoencoder vs VAE.
**A:** An autoencoder compresses to a bottleneck and reconstructs; its latent space is unstructured. A VAE encodes to a distribution q(z|x) and is trained with the ELBO (reconstruction − KL(q‖prior)) using the reparameterization trick z = μ + σ·ε. Its smooth latent space lets you sample and generate new data.

**Q:** GAN training, and its common failure modes.
**A:** A generator and a discriminator play a minimax game. Failure modes: mode collapse, non-convergence or oscillation, and a discriminator that becomes too strong. Mitigations include Wasserstein loss, spectral normalization and the two-timescale update rule. GANs have largely been replaced by diffusion models for image quality and diversity.

**Q:** Diffusion models in one minute.
**A:** The forward process gradually adds Gaussian noise. A network (U-Net or DiT) learns to predict the noise ε, trained with simple MSE (DDPM), and sampling iteratively denoises from pure noise. Latent diffusion runs in VAE latent space for efficiency. Classifier-free guidance trades diversity for prompt adherence. Faster samplers include DDIM, flow matching and distillation.

**Q:** What is knowledge distillation?
**A:** A small student model is trained to match a large teacher's softened outputs (temperature T) plus the true labels: L = α·CE(y, s) + (1−α)·T²·KL(softmax(t/T) ‖ softmax(s/T)). The soft targets carry "dark knowledge" about class similarity. It is used for edge deployment and for LLM compression.

**Q:** Name the main model compression techniques for deployment.
**A:** Quantization: post-training (PTQ) or quantization-aware training (QAT) to INT8/INT4. Pruning: unstructured, or structured (channels/heads), which is what actually yields speed-ups. Knowledge distillation. Efficient architectures (MobileNet depthwise-separable convolutions). Operator fusion and graph compilers (TensorRT, ONNX Runtime, TVM).
