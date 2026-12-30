# Interview Gems — Computer Vision & Automotive Perception
> How interviewers probe this topic:
> - **AV/ADAS loops (Waymo, Tesla, Mobileye, NVIDIA, Mercedes, Zoox, Aurora, tier-1s)** go from "how does X work" to "*your* detector fails at night / at 80 m / after retraining — what do you do?". Expect 1–2 debugging scenarios per onsite.
> - **Geometry is non-negotiable:** projection, depth error vs distance, stereo, epipolar constraints, BEV lifting. They want error budgets you can compute, e.g. "how many metres is a 1-pixel error at 60 m?".
> - **Evaluation literacy:** mAP pitfalls, per-distance and per-class slicing, tracking metrics, and the difference between leaderboard metrics and safety-relevant ones.
> - **Deployment realism:** latency budgets, INT8/TensorRT, which ops the accelerator supports, determinism, and an awareness of ISO 26262 / SOTIF.
> - **Red flags:** "just add more data", quoting global mAP only, ignoring time sync and calibration, believing FLOPs = latency, treating foundation models as drop-in onboard models.

## CNN design

### V-01. Compute the theoretical receptive field of a stack of layers. Why do VGG-style 3×3 stacks beat a single 7×7, and how does dilation change things?  `★★☆` `derive`
**Why it's asked:** It checks whether you can reason about context quantitatively instead of just saying "deeper = bigger".
**Strong answer:**
- Recurrence: r_l = r_{l−1} + (k_l − 1)·j_{l−1}, where j_l = j_{l−1}·s_l is the cumulative stride (j_0 = 1, r_0 = 1).
- Three 3×3 stride-1 convs give r = 7, the same as one 7×7, but use 27C² vs 49C² weights (−45%) and have 3 non-linearities.
- Dilation d: k_eff = d(k−1) + 1, so the receptive field grows exponentially with stacked dilations (1, 2, 4, 8…) at the same parameter count and resolution (Yu & Koltun).
- Stride and pooling multiply j, so every later layer adds context faster. This is why stride-32 backbones have receptive fields of hundreds of pixels.
**Follow-ups:**
- Receptive field after conv3×3 s2 → conv3×3 s2 → conv3×3 s1? → 1+2·1 = 3, 3+2·2 = 7, 7+2·4 = 15.
- What does a big theoretical receptive field not guarantee? → That the network actually uses it (see V-02).
**Trap:** Adding kernel sizes and ignoring the cumulative stride.
**Source:** https://arxiv.org/abs/1511.07122, https://arxiv.org/abs/1701.04128

### V-02. What is the *effective* receptive field and why does it matter for detecting large trucks up close or reasoning about far context?  `★★★` `why`
**Why it's asked:** It is a classic "senior" CNN insight with practical consequences.
**Strong answer:**
- Luo et al. show the gradient influence of input pixels on an output unit is roughly **Gaussian**, concentrated at the centre. The effective RF grows only about **√n** with depth n, while the theoretical RF grows linearly, so it occupies a small fraction of the theoretical one.
- Training enlarges it, and skip connections and dilations change its shape. Still, a unit "sees" much less context than the receptive-field formula suggests.
- Consequences:
  - A truck filling 60% of a 1920-px image can exceed the useful context of a P5 cell. You need higher FPN levels, global context (attention/ASPP) or explicit large-object handling.
  - Segmenting road vs sidewalk needs scene context, not only local texture.
**Follow-ups:**
- How do you measure it? → Backprop a one-hot gradient from a centre output unit to the input and plot the magnitude.
- Why do transformers help here? → Global attention gives every token full-image reach from layer 1.
**Trap:** Saying "the RF of ResNet-50 is huge, so context isn't an issue".
**Source:** https://arxiv.org/abs/1701.04128

### V-03. MobileNet-style depthwise-separable convs cut FLOPs ~8×, yet on your GPU/NPU the model is barely faster. Why?  `★★☆` `trap`
**Why it's asked:** FLOPs ≠ latency is a must-know for edge deployment.
**Strong answer:**
- **Low arithmetic intensity:** a depthwise conv does K² MACs per loaded activation, so it is **memory-bandwidth bound** and leaves tensor cores and systolic arrays idle. Dense 3×3 convs map well to GEMM.
- **Kernel launch / layer overhead:** more, thinner layers mean more launches and more activation reads and writes (the 1×1 expand plus depthwise plus 1×1 project path of inverted residuals).
- **Accelerator support:** some NPUs/DLAs run depthwise convs poorly, or fall back to the GPU or CPU.
- **Quantization:** depthwise layers with per-tensor INT8 lose accuracy, because ranges vary a lot across channels. Use per-channel scales.
- Measure **latency on the target device** (trtexec, the vendor profiler), not FLOPs. RepVGG / EfficientNet-EdgeTPU-style designs use dense convs deliberately.
**Follow-ups:**
- Which metric should drive architecture search for an ECU? → Measured latency (or a lookup-table latency model) on the target hardware at the target batch size and precision.
- Batch size 1 vs 32? → Onboard is batch 1 per camera (or a small batch across cameras), where launch overhead dominates more.
**Trap:** Quoting the 1/C_out + 1/K² ratio as a speed-up.
**Source:** https://arxiv.org/abs/2106.08295, https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html

## Detection internals

### V-04. Your anchor-based detector has terrible recall on long trailers, poles and lying pedestrians. What's the mechanism?  `★★☆` `debug`
**Why it's asked:** It tests whether you know how label assignment actually works.
**Strong answer:**
- Positives are anchors with IoU ≥ 0.5 (RetinaNet) or 0.7 (RPN) to a ground-truth box. For extreme aspect ratios (1:8 trailer, 1:10 pole) **no anchor of the standard set (1:2, 1:1, 2:1) reaches the threshold**. Only the "best-anchor" fallback gives a single weak positive, so the class is effectively under-trained.
- Fixes:
  - Re-cluster anchors (k-means on the box shapes, YOLOv2-style).
  - Add aspect ratios.
  - Use **adaptive assignment (ATSS:** an IoU threshold = mean + std of the candidates' IoUs per GT) or **anchor-free** heads (FCOS: points inside the box, scale range per FPN level).
- Verify by logging the **number of positive samples per GT, per class**.
**Follow-ups:**
- ATSS's main finding? → The anchor-based vs anchor-free performance gap is mostly due to *how positives are defined*, not anchors per se.
- FCOS ambiguity? → A point inside overlapping boxes is assigned to the smallest box, and FPN scale ranges reduce the overlaps. Centre-ness down-weights off-centre low-quality boxes.
**Trap:** "Add more training data for trucks." The assignment never creates positives.
**Source:** https://arxiv.org/abs/1912.02424, https://arxiv.org/abs/1904.01355

### V-05. Derive why focal loss with γ = 2 reduces the easy-negative problem, and explain the counter-intuitive α = 0.25 and the prior-bias init.  `★★★` `derive`
**Why it's asked:** The flashcard gives the formula; this asks *why the numbers*.
**Strong answer:**
- With about 100k anchors per image and ~10 positives, the sum of tiny CE losses from easy negatives dominates. FL = −α_t(1−p_t)^γ·log p_t multiplies CE by (1−p_t)^γ:
  - At p_t = 0.9 and γ = 2, the factor is **0.01 (100× less)**.
  - At p_t = 0.968 the factor is ≈ 0.001 (1000× less).
- **α = 0.25 for positives** (less than 0.5) looks backwards. Because γ already suppresses the easy negatives, the remaining hard negatives are numerous, and the paper found down-weighting positives worked best with γ = 2. α and γ interact; they are not independent knobs.
- **Prior init:** set the classifier bias b = −log((1−π)/π) with π = 0.01, so b ≈ −4.6. Otherwise, at init every anchor predicts p = 0.5, and the enormous background loss destabilizes the first iterations.
- Normalize the loss by the **number of positive anchors**, not the total.
**Follow-ups:**
- Why not just sample 1:3 like SSD's hard-negative mining? → Focal loss uses all samples with a smooth weighting and no sampling heuristics.
- Variants? → Quality Focal Loss / varifocal loss use an IoU-aware soft target to align score with localization quality.
**Trap:** Saying α handles the imbalance "by up-weighting the rare positives".
**Source:** https://arxiv.org/abs/1708.02002

### V-06. How does FPN assign RoIs/GTs to pyramid levels, and what is the cost of adding P2 for small objects?  `★★☆` `design`
**Why it's asked:** Practical small-object questions are common for traffic lights, signs and far pedestrians.
**Strong answer:**
- Two-stage (FPN paper): k = ⌊k₀ + log₂(√(wh)/224)⌋ with k₀ = 4, clamped to [2, 5]. A 112-px RoI goes to P3, a 448-px one to P5.
- Anchor-free (FCOS): assign by the regression range per level (e.g. P3: max edge distance ≤ 64, P4: 64–128, …).
- **Adding P2 (stride 4)** has 4× the positions of P3. P2 alone costs about 3× the head FLOPs and memory of all other levels combined (16 vs 4 + 1 + ¼ + … ≈ 5.3 for P3–P7), so the head cost roughly quadruples, and the extra post-processing slows NMS.
- Cheaper alternatives: a higher-resolution crop of the horizon band, SAHI-style tiling offline, or a dedicated long-range camera.
**Follow-ups:**
- Why is P6/P7 cheap? → Few positions. They exist for very large objects.
- BiFPN or PANet? → They add bottom-up paths and weighted fusion, improving localization signal flow.
**Trap:** "Just add P2" without accounting for latency.
**Source:** https://arxiv.org/abs/1904.01355, https://arxiv.org/abs/2202.06934

### V-07. In crowded scenes (pedestrian groups at a crosswalk), NMS deletes true positives. Why, and what are your options under an edge latency budget?  `★★☆` `design`
**Why it's asked:** NMS failure in crowds is a well-known AV pain point.
**Strong answer:**
- Two heavily overlapping pedestrians can have IoU > 0.5 (CrowdHuman has many pairs above 0.5). Greedy NMS keeps one and **suppresses the other true person**. Raising the threshold instead leaves duplicates (false positives).
- Options:
  - **Soft-NMS:** decays scores by IoU (linear or Gaussian) instead of deleting. It's a one-line change, but it's sequential and still on the CPU or a plugin.
  - **Adaptive NMS** (density-aware threshold).
  - **Visible-box + full-box** pairs.
  - **Set prediction with no NMS:** DETR, RT-DETR, YOLOv10 with one-to-one matching. Latency is deterministic, which helps WCET analysis.
  - **Class-aware vs class-agnostic NMS:** agnostic NMS removes a "car" box that overlaps a "truck" box, which can be good (duplicates) or bad (a person on a bike).
- On TensorRT, use the EfficientNMS plugin; NMS time grows with the number of candidates, so cap pre-NMS top-k.
**Follow-ups:**
- Why does variable NMS time matter in safety systems? → Worst-case execution time must be bounded and budgeted; set-based outputs give a fixed cost.
- How do you evaluate the crowd case specifically? → Slice by occlusion level and pairwise IoU (CrowdHuman-style MR⁻²).
**Trap:** "Lower the NMS IoU threshold." That suppresses more neighbours, the opposite of what crowds need.
**Source:** https://arxiv.org/abs/1704.04503, https://arxiv.org/abs/1805.00123, https://arxiv.org/abs/2405.14458

### V-08. You filter detections at score > 0.5 before running COCO eval and mAP drops 6 points. Also, your dense parking-lot scenes underperform. List the mAP@[.5:.95] computation pitfalls.  `★★☆` `trap`
**Why it's asked:** Many candidates compute mAP wrong in production pipelines.
**Strong answer:**
- **AP integrates over all score thresholds.** Pre-filtering truncates the PR curve (recall stops early), so AP falls. Evaluate the *raw* outputs and pick the operating threshold separately.
- **maxDets = 100** per image: in crowded scenes (more than 100 objects), the extra detections are discarded and recall is capped. Raise the limit for parking lots and crowds.
- **101-point interpolated precision** (COCO) vs all-points or 11-point (VOC 2007): numbers aren't comparable across toolkits.
- **Area buckets use mask/box area** (< 32², 32²–96², > 96² px), not distance. A "small" COCO object isn't a "far" AV object.
- **iscrowd / ignore regions:** detections matched to them are neither TP nor FP. Forgetting them inflates FPs.
- **Duplicates count as FPs.** Class-mapping or ID mismatches silently zero a class.
- AP@[.5:.95] heavily rewards tight boxes. For far objects, the box tightness at 3 px offsets is limited by the labels, so consider distance-aware metrics (V-33).
**Follow-ups:**
- Why might mAP improve but the product get worse? → Gains on easy large objects at high IoU, losses in recall at the operating point for the safety-critical class.
- What does nuScenes use instead of IoU? → Centre-distance matching (0.5, 1, 2, 4 m), averaged into mAP, plus TP errors in NDS.
**Trap:** Treating mAP as a precision at your threshold.
**Source:** https://cocodataset.org/#detection-eval, https://arxiv.org/abs/1903.11027

### V-09. Explain DETR's Hungarian matching loss. Why no NMS, why did DETR train for 500 epochs, and how did later work fix it?  `★★★` `why`
**Why it's asked:** Set prediction is the basis of modern BEV detectors (DETR3D, PETR, BEVFormer heads).
**Strong answer:**
- N queries (e.g. 100) predict N (class, box) pairs. Hungarian matching finds the one-to-one assignment minimizing C = −p̂(c) + λ₁‖b − b̂‖₁ + λ_g·(1 − GIoU). Unmatched queries get the "no object" class.
- The one-to-one target means **duplicates are penalized by the loss itself**; self-attention among queries lets them coordinate, so no NMS is needed.
- **Slow convergence:** global attention starts nearly uniform and must learn sparse locality; and **unstable matching** (a query's target flips across epochs) gives noisy supervision.
- Fixes:
  - **Deformable DETR:** sparse sampling around reference points, multi-scale; about 10× fewer epochs.
  - **DN-DETR / DINO:** denoising queries from noised GT boxes stabilize matching.
  - **Hybrid one-to-many** auxiliary branches (more positives).
  - **RT-DETR:** an efficient hybrid encoder for real-time use.
**Follow-ups:**
- Why does one-to-many assignment converge faster but need NMS? → More positives per GT give a stronger gradient, but duplicates are rewarded.
- Hungarian complexity? → O(N³), negligible for N ≈ 100–900 queries.
**Trap:** "DETR uses Hungarian matching at inference." Matching happens only in training.
**Source:** https://arxiv.org/abs/2005.12872, https://arxiv.org/abs/2010.04159, https://arxiv.org/abs/2304.08069

### V-10. Walk through YOLO's evolution as a series of *problems solved*, not version numbers. Which changes matter for deployment?  `★★☆` `design`
**Why it's asked:** It is common in startup and automotive rounds; it tests synthesis.
**Strong answer:**
- **v1:** an S×S grid with 2 boxes per cell. It had poor recall for small or clustered objects.
- **v2/v3:** k-means anchors and multi-scale (FPN-like) heads with 3 scales, fixing the small-object recall.
- **v4/v5:** CSP backbones, PAN neck, mosaic augmentation, CIoU loss; training recipes matter as much as architecture.
- **YOLOX:** anchor-free, a **decoupled head** (classification and regression conflict when sharing features) and SimOTA dynamic assignment.
- **v8:** anchor-free, DFL (box edges as distributions) and a task-aligned assigner.
- **v10:** **NMS-free** via consistent dual assignment (one-to-many for training signal, one-to-one for inference).
- Deployment-relevant changes:
  - Anchor-free decode is simpler to export.
  - The NMS-free head makes latency deterministic.
  - Re-parameterizable blocks fold multi-branch layers into a single conv at export.
  - SiLU vs ReLU support affects INT8 accuracy on some NPUs.
**Follow-ups:**
- Why does mosaic help small objects? → More objects per image at reduced scale, plus context diversity. Turn it off for the last epochs to match the real distribution.
- What is DFL? → It predicts a discrete distribution over edge offsets, and the expectation gives the box. This handles ambiguous boundaries such as occluded edges.
**Trap:** Listing versions and benchmarks without the *why*.
**Source:** https://arxiv.org/abs/2107.08430, https://arxiv.org/abs/2405.14458

## Segmentation

### V-11. Dice loss vs cross-entropy for lane-marking or drivable-area segmentation. When does Dice blow up, and what do you actually ship?  `★★☆` `trap`
**Why it's asked:** It tests loss design for imbalance.
**Strong answer:**
- **CE** is per-pixel and dominated by the majority class (road and sky). Lane pixels are about 1–3% of the image, so the model under-predicts them. Use class weights or OHEM; it is well calibrated and has stable gradients.
- **Soft Dice** = 1 − 2Σpg/(Σp + Σg): a global overlap ratio that is insensitive to class frequency and directly matches the F1 metric.
- Problems with Dice:
  - **Empty-mask images** (no lane present): the ratio is undefined or noisy. A smoothing term ε is needed, and the gradient becomes huge for tiny predicted masks.
  - Gradient is unstable early in training.
  - Probabilities are poorly calibrated, often pushed to 0 or 1.
- Ship **CE + Dice** (or CE + Lovász-softmax for a direct mIoU surrogate), with per-class Dice averaged only over classes present in the batch.
**Follow-ups:**
- Thin-structure metrics? → Boundary IoU, or lane F1 at a pixel-tolerance distance. mIoU barely moves when a 2-px line shifts.
- Focal loss in segmentation? → It helps the hard pixels at object boundaries; tune γ lower (≈ 1).
**Trap:** "Dice solves imbalance, always use it."
**Source:** https://arxiv.org/abs/1705.08790

## ViT vs CNN

### V-12. You want a ViT backbone for a 1920×1080 front camera. Do the token math and choose a patch size/architecture.  `★★★` `design`
**Why it's asked:** It tests whether you can connect patch size, compute and small-object detection.
**Strong answer:**
- p = 16 gives 120 × 68 ≈ **8,160 tokens**. Global attention costs N² ≈ 6.7e7 pairs per head per layer, which is infeasible at frame rate on an ECU. p = 32 gives about 2,000 tokens, but a 20-px pedestrian at 80 m is smaller than one patch, so it is spatially lost.
- Options:
  - **Hierarchical windowed attention (Swin):** M×M windows (M = 7) give **linear** cost O(N·M²·C), shifted windows connect neighbours, and stride 4→32 feature pyramids plug into FPN or BEV necks.
  - **Hybrid conv stem plus attention at low resolution** (LeViT, EfficientViT-style).
  - **ViTDet:** plain ViT with window attention and a few global blocks plus a simple pyramid.
- Changing resolution requires **interpolating the absolute position embeddings** (bicubic), or using relative bias, which Swin does.
- On automotive NPUs, LN, softmax and GELU are less INT8-friendly than conv + BN + ReLU. Measure before committing.
**Follow-ups:**
- Why do ViTs need more data than CNNs? → Weaker inductive bias (no built-in locality or translation equivariance). Mitigate with pretraining (DINOv2/CLIP), DeiT distillation and heavy augmentation.
- Is a CNN obsolete? → No. ConvNeXt matches Swin with a modernized conv design, and convs remain deployment-friendly.
**Trap:** Proposing a vanilla ViT-B/16 at full resolution, or ignoring the small-object cost of large patches.
**Source:** https://arxiv.org/abs/2010.11929, https://arxiv.org/abs/2103.14030, https://arxiv.org/abs/2201.03545, https://arxiv.org/abs/2104.01136

### V-13. Your DINOv2/ViT features show high-norm "artifact" tokens in background regions, and the attention maps look noisy. What's happening?  `★★★` `why`
**Why it's asked:** It is recent (2023–24) research awareness with practical impact for dense features.
**Strong answer:**
- Large, well-trained ViTs repurpose some **low-information background patch tokens as global "scratch" storage**. These tokens have very high norms, carry little local information and corrupt dense maps (attention, segmentation, depth probes).
- Fix (Darcet et al., "Vision Transformers Need Registers"): add a few learnable **register tokens** that are discarded at the output. The model uses them for global computation instead, and the feature and attention maps become clean. DINOv2 checkpoints "with registers" exist.
- Practical: if you use ViT patch features for auto-labeling or dense probing, prefer the register variants, or mask the outlier tokens by norm.
**Follow-ups:**
- DINOv2 vs CLIP features for dense tasks? → DINOv2 (self-distillation + masked image modelling, curated LVD-142M) gives much stronger frozen dense features (depth, segmentation). CLIP is text-aligned but spatially weaker.
- Why does that matter in AV? → Frozen DINOv2 features power label-efficient segmentation, depth and retrieval for data mining.
**Trap:** Assuming the artifacts are a visualization bug or something specific to one training run.
**Source:** https://arxiv.org/abs/2309.16588, https://arxiv.org/abs/2304.07193

## Foundation models

### V-14. Use CLIP to search 10 PB of fleet video for "a mattress on the highway". What breaks, and how do you make it work?  `★★★` `scenario`
**Why it's asked:** Text-to-image retrieval for data mining is a standard AV data-engine use case.
**Strong answer:**
- **Pipeline:** sample frames (e.g. 1–2 Hz, or keyframes on triggers), compute CLIP image embeddings (optionally per crop or region for small objects), store them in an ANN index (IVF-PQ / HNSW), query with text embeddings and prompt ensembles, then human-verify the top-k and feed confirmed hits back as positives.
- What breaks:
  - **Small objects:** the global embedding is dominated by road and sky, so a debris object at 50 m is invisible. Use crops, tiling or region embeddings.
  - **Domain shift:** dashcam images (wide FOV, night, motion blur) are unlike web photos.
  - **Compositionality:** "on the highway" vs "mattress store"; CLIP is bag-of-concepts-ish.
  - **Counting and spatial relations** are weak.
  - **Near-duplicates** from consecutive frames flood the top-k, so dedupe by drive and time.
- Improve: fine-tune on in-domain image-caption pairs, use image-to-image queries (query by example), active-learning loops, and measure precision@k per query.
**Follow-ups:**
- Storage math? → 1 B frames × 512-d × fp16 = 1 TB. PQ to 64 bytes per vector gives about 64 GB.
- When should you use a VLM instead? → Re-rank the top-1000 with a VLM caption or yes/no question. It is too slow for the full corpus but precise.
**Trap:** "Embed whole frames and cosine-search", ignoring small objects and duplicates.
**Source:** https://arxiv.org/abs/2103.00020, https://www.youtube.com/watch?v=j0z4FweCy4M

### V-15. Design an auto-labeling pipeline with SAM + an open-vocabulary detector. Where does SAM fail and how do you QA labels?  `★★☆` `design`
**Why it's asked:** Auto-labeling is a core cost lever; interviewers want realism.
**Strong answer:**
- **Pipeline:**
  1. An open-vocabulary detector (Grounding DINO / OWL-ViT) proposes boxes from text prompts.
  2. SAM converts boxes to masks.
  3. Temporal propagation (SAM 2 or a tracker) gives consistency.
  4. Multi-view or LiDAR consistency checks lift the labels to 3D.
  5. Confidence filtering, then human review of the uncertain items.
- SAM limits:
  - **No semantics:** it segments "a thing" and gives no class.
  - **Ambiguity:** one prompt yields three masks (whole / part / subpart), so choose by score or task.
  - Weaker on thin or transparent structures, low light, heavy motion blur and fisheye distortion.
  - The image encoder is a ViT-H (heavy), so it is offline only.
- **QA:**
  - Stratified sampled human audits per class, distance and condition, with error rates and confidence intervals.
  - Agreement between independent models.
  - Train-on-auto, test-on-gold experiments.
  - Track **label noise per slice**, not globally.
**Follow-ups:**
- Why can offline auto-labelers beat onboard models? → They are non-causal (use future frames), run bigger ensembles, and use multi-trip reconstruction with no latency limit.
- When are auto-labels harmful? → Systematic errors (e.g. missing occluded pedestrians) become baked-in blind spots; the model learns the labeler's bias.
**Trap:** "SAM labels everything, so no humans are needed."
**Source:** https://arxiv.org/abs/2304.02643, https://arxiv.org/abs/2303.05499

## 3D perception & geometry

### V-16. Mono camera, f = 1000 px. A car (height 1.5 m) at 50 m. Estimate its pixel height and the depth error from a 1-px box error. Generalize.  `★★☆` `derive`
**Why it's asked:** It is the core intuition for why camera-only range estimation degrades with distance.
**Strong answer:**
- Pinhole: h = f·H/Z = 1000·1.5/50 = **30 px**. Inverting, Z = f·H/h.
- dZ/dh = −f·H/h² = −Z²/(f·H), so |ΔZ| ≈ Z²/(f·H)·Δh = 2500/1500·1 ≈ **1.7 m per pixel** at 50 m. At 100 m it is about 6.7 m per pixel.
- **Depth error grows quadratically with distance.** It also assumes the true object height H is known; class-size priors (cars 1.4–1.9 m) add a ~10% relative error on their own.
- Implications: use longer focal lengths for long range (a telephoto camera), sub-pixel accurate keypoints, temporal filtering, or fusion with radar/LiDAR for range.
**Follow-ups:**
- Ground-plane method? → With known camera height h_c and pitch, the contact-point row gives Z ≈ f·h_c/(y − y_horizon). Sensitive to pitch: 0.1° of pitch ≈ 1.7 px at f = 1000, which is large at long range.
- Why do mono 3D detectors predict depth uncertainty? → The error is inherently heteroscedastic; downstream tracking needs a calibrated covariance.
**Trap:** Assuming the error grows linearly, or ignoring the dependence on the height prior and pitch.
**Source:** https://arxiv.org/abs/2107.14160

### V-17. Stereo rig: baseline 30 cm, f = 1000 px, sub-pixel disparity accuracy 0.25 px. What's the depth error at 10 m and 60 m? How do you extend useful range?  `★★☆` `derive`
**Why it's asked:** It is a classic quantitative stereo question (Mobileye, Subaru EyeSight, robotics).
**Strong answer:**
- Z = f·B/d, so d = 1000·0.3/Z. At 10 m d = 30 px; at 60 m d = 5 px.
- ΔZ = Z²/(f·B)·Δd:
  - At 10 m: 100/300·0.25 ≈ **0.08 m**.
  - At 60 m: 3600/300·0.25 = **3 m**.
- Extending range: increase the baseline (mechanical and calibration-stability limits), increase the focal length (narrower FOV), improve sub-pixel matching (learned cost volumes), or fuse with radar or temporal (multi-frame) parallax.
- Pipeline: **rectify** (so epipolar lines are horizontal and the search is 1-D), compute matching cost (census / learned), aggregate (SGM / 3D conv), apply sub-pixel refinement, then do a left-right consistency check.
**Follow-ups:**
- Why does calibration drift kill stereo? → A small relative rotation (0.01°) shifts the disparity by about 0.17 px at f = 1000, a large fraction of the 5 px at 60 m. You need online rectification checks.
- Where does stereo fail? → Textureless surfaces, repetitive patterns, reflections, and occlusion boundaries.
**Trap:** Thinking stereo gives "LiDAR-like" accuracy at all ranges.
**Source:** https://arxiv.org/abs/1806.01260

### V-18. Essential vs fundamental matrix: write the epipolar constraint, the relation between E and F, and explain why monocular visual odometry can't recover scale.  `★★☆` `derive`
**Why it's asked:** Multi-view geometry is a standard technical screen for perception and SLAM roles.
**Strong answer:**
- For corresponding points x, x' (pixels): **x'ᵀ F x = 0**. F is 3×3, rank 2, 7 DoF; solve with the 8-point algorithm (normalized) plus RANSAC.
- With calibrated coordinates x̂ = K⁻¹x: **x̂'ᵀ E x̂ = 0**, where **E = [t]ₓ R** (5 DoF, solved with the 5-point algorithm), and **F = K'⁻ᵀ E K⁻¹**.
- E is homogeneous: E and λE give the same constraint, so **t is recoverable only up to scale**. Monocular VO and self-supervised depth are metric-free unless a scale source is added: known camera height, wheel odometry or IMU, a known object size, or LiDAR.
- Decomposing E gives 4 (R, t) solutions; pick the one with points in front of both cameras (cheirality).
**Follow-ups:**
- What's a homography's role here? → For planar scenes or pure rotation, F is degenerate; use H. Detect this with model selection (GRIC).
- Rolling shutter effect? → Each row has a different pose, which breaks the global epipolar model at speed. Model per-row motion.
**Trap:** Saying "E has 8 DoF because the 8-point algorithm exists". E has 5 DoF.
**Source:** https://arxiv.org/abs/1806.01260

### V-19. Your monocular depth model (Depth Anything / Monodepth2-style) looks great qualitatively but distances are off by 20–30%, and vary by scene. Why?  `★★☆` `trap`
**Why it's asked:** It is a common misunderstanding of what "depth" these models output.
**Strong answer:**
- Many models predict **relative / affine-invariant** depth (or disparity) up to an unknown scale and shift. Depth Anything's base model is relative; Monodepth2's self-supervised training is scale-ambiguous and is evaluated with **per-image median scaling** against ground truth. Without that, the absolute scale is arbitrary and varies with scene content.
- To get metric depth:
  - Use metric-depth fine-tuned variants trained on metric data from a *specific camera*.
  - Align the scale with known camera height or the ground plane.
  - Use sparse LiDAR or radar anchors.
  - Use ego-motion from wheel odometry during self-supervised training (velocity supervision).
- Also check **intrinsics mismatch**: metric depth models implicitly learn the focal length of their training cameras (see V-20).
**Follow-ups:**
- Which metric is used for mono depth? → AbsRel = mean|d − d*|/d*, δ < 1.25 accuracy, RMSE log. Note whether median scaling was applied.
- Why does self-supervised mono depth fail on moving objects? → The static-scene assumption breaks: objects moving at ego speed look "infinitely far". Fixed with auto-masking (Monodepth2).
**Trap:** Treating published AbsRel numbers as metric accuracy when they used median scaling.
**Source:** https://arxiv.org/abs/2401.10891, https://arxiv.org/abs/1806.01260

### V-20. New vehicle program: same mono-3D model, but camera now has a different focal length and is mounted 20 cm higher with 2° more pitch. Depth estimates are biased. Why, and how do you make models camera-agnostic?  `★★★` `scenario`
**Why it's asked:** It is a very real automotive problem when porting across car lines.
**Strong answer:**
- The network learned **apparent size → depth** under the old f (Z ∝ f/h_pixels). With a new f' every depth is scaled by about f'/f.
- It also learned **image row → depth** under the old height and pitch (the horizon row). The new pitch moves the horizon by f·tan 2° ≈ 35 px at f = 1000, so the row-based depth cue is badly shifted.
- Fixes:
  - **Normalize targets by focal length** (predict a "virtual depth" Z·f_ref/f, and rescale at inference).
  - **Feed intrinsics and extrinsics** as inputs or embeddings (camera-aware networks, BEV methods use the projection explicitly).
  - **Augment** with random scaling and cropping and adjust the intrinsics accordingly.
  - Warp images to a canonical virtual camera.
  - Collect a calibration fine-tune set from the new rig.
- Validate with **per-distance depth-error curves** on the new platform before release.
**Follow-ups:**
- Why do BEV methods (LSS, BEVFormer) generalize better here? → Geometry enters explicitly through K and [R|t], so only the image appearance must transfer.
- What about a fisheye/surround camera? → Use a distortion-aware projection (or undistort to a virtual pinhole), with a different model for the ray geometry.
**Trap:** "Fine-tune on more data from the new car" as the only answer, without explaining the geometric cause.
**Source:** https://arxiv.org/abs/2107.14160, https://arxiv.org/abs/2008.05711

### V-21. PointNet → VoxelNet → PointPillars: what problem does each solve, and why did PointPillars dominate production LiDAR detection for years?  `★★☆` `why`
**Why it's asked:** It tests LiDAR architecture literacy and deployment awareness.
**Strong answer:**
- **PointNet:** the input is an unordered set, so it uses a **shared per-point MLP + symmetric max-pool**, which makes it permutation invariant. Weakness: no local neighbourhood structure. PointNet++ adds hierarchical grouping (ball query).
- **VoxelNet:** voxelize space, encode each voxel's points with mini-PointNets (VFE), then **3D convolutions**. It is accurate but 3D convs are expensive (most voxels are empty; sparse conv / SECOND fixes this).
- **PointPillars:** use **vertical pillars** (no z-split), encode them with a PointNet, scatter into a **2D pseudo-image** and run a standard **2D CNN + SSD-style head**. About 62 Hz in the paper. It uses only TensorRT-friendly 2D ops, which is why it became the production favourite.
- The modern alternative is **CenterPoint** (centre heatmaps on BEV plus a velocity head, using sparse-conv backbones).
**Follow-ups:**
- What do you lose with pillars? → Vertical structure (overhangs, stacked objects). Pillar size trades resolution against speed (0.16 m vs 0.32 m).
- Point density issue? → The point count falls off roughly with 1/r²: a car at 70 m may have only a handful of points. Use multi-sweep aggregation (with ego-motion compensation) to densify.
**Trap:** "PointNet is used directly for AV detection." It is an encoder building block.
**Source:** https://arxiv.org/abs/1612.00593, https://arxiv.org/abs/1711.06396, https://arxiv.org/abs/1812.05784

### V-22. Explain Lift-Splat-Shoot precisely: what is "lifted", the tensor sizes, and the main weakness.  `★★★` `derive`
**Why it's asked:** LSS is the canonical camera-to-BEV method; many AV stacks descend from it.
**Strong answer:**
- **Lift:** for each image feature pixel, predict a **categorical depth distribution** over D bins (e.g. 41 bins over 4–45 m) and a context vector c (C channels). Their **outer product** α_d·c places features along the ray, weighted by depth probability. The frustum has N_cam × D × H × W points (e.g. 6 × 41 × 16 × 44 ≈ 173k).
- **Splat:** transform the frustum points to ego coordinates with K⁻¹ and the extrinsics, then **sum-pool into BEV pillars** (cumsum trick or a custom kernel; BEVFusion's optimized BEV pooling cut latency by more than 40×).
- **Shoot:** a BEV CNN produces segmentation or detection, or trajectories for planning.
- **Weakness:** depth is learned only implicitly from downstream loss, so it is poorly supervised. **BEVDepth** adds explicit LiDAR depth supervision and camera-aware depth, with big gains. There are also smearing artifacts along rays at long range.
**Follow-ups:**
- Forward (LSS) vs backward (BEVFormer) projection? → Forward pushes pixels into BEV (sparse at range). Backward lets each BEV cell sample the image (dense queries, but no explicit depth, so there is ambiguity along the ray).
- Why is BEV pooling the bottleneck? → It is a scatter of about 1M+ points into a grid: irregular memory access, not GEMM.
**Trap:** Saying LSS "predicts a depth map and back-projects it". It uses a distribution, which keeps the ambiguity differentiable.
**Source:** https://arxiv.org/abs/2008.05711, https://arxiv.org/abs/2206.10092, https://arxiv.org/abs/2205.13542

### V-23. BEVFormer vs BEVFusion: what does each fuse, how, and what would you pick for a camera+LiDAR production car?  `★★★` `design`
**Why it's asked:** It is a top-level BEV architecture trade-off.
**Strong answer:**
- **BEVFormer (camera-only):** a grid of learnable **BEV queries**.
  - **Spatial cross-attention:** each query is lifted to several heights, projected into the cameras that see it, and sampled with **deformable attention**.
  - **Temporal self-attention:** attends to the ego-motion-aligned previous BEV, which helps velocity and occluded objects.
- **BEVFusion (camera + LiDAR):** a camera branch (LSS-style lift to BEV) plus a LiDAR branch (voxel/sparse conv to BEV). They are **concatenated or convolved in BEV**, with multi-task heads (detection and map segmentation). This keeps the **semantic density** of the camera features, whereas point-level painting throws it away.
- For production camera + LiDAR, a BEVFusion-style mid-level fusion is the natural choice. Concerns:
  - Deformable attention and BEV-pool kernels need TensorRT plugins.
  - Fusion must degrade gracefully if a sensor drops: train with **sensor dropout**.
  - Temporal fusion needs accurate ego-pose and time sync.
**Follow-ups:**
- How do you test robustness to LiDAR failure? → Evaluate with LiDAR zeroed, beams reduced, or points dropped per sector, and with camera blackout; report the degradation curves.
- What's after BEV? → Occupancy (V-24) and end-to-end planning-oriented stacks such as UniAD.
**Trap:** "Late fusion is always safer." It's modular, but it loses cross-modal cues; robustness must come from training and monitoring.
**Source:** https://arxiv.org/abs/2203.17270, https://arxiv.org/abs/2205.13542, https://arxiv.org/abs/2212.10156

### V-24. Why did Tesla and others move from 3D boxes to occupancy networks? How do you train and evaluate occupancy?  `★★☆` `design`
**Why it's asked:** It tests 2022–2025 AV trend literacy.
**Strong answer:**
- Boxes fail for **unknown or unclassifiable objects** (debris, overturned trucks, construction), **irregular shapes** (articulated buses, trailers, overhangs, open doors), and anything outside the taxonomy.
- **Occupancy** predicts a 3D voxel grid (e.g. 0.2–0.5 m voxels) of occupied or free space, optionally with semantics and **occupancy flow** (per-voxel motion). It is "class-agnostic safety".
- **Training labels:** accumulate LiDAR sweeps over time (static and dynamic separated by tracking), mesh or densify, and compute **visibility masks** from ray casting so unobserved voxels are ignored (Occ3D). Self-supervised variants use volume rendering.
- **Evaluation:** voxel mIoU over visible voxels, ray-based metrics (RayIoU), and flow error.
- Cost: 3D grids are memory heavy. Use BEV + height channels, sparse or tri-plane representations, and coarse-to-fine.
**Follow-ups:**
- Do occupancy networks replace detection? → No. Planning still needs object-level tracks (intent, class-specific behaviour). Both run together.
- Why are visibility masks essential? → Without them you penalize predictions behind occluders where the ground truth is unknown.
**Trap:** "Occupancy is just semantic segmentation in 3D." It's about geometry and unknown objects, with special label-generation challenges.
**Source:** https://www.youtube.com/watch?v=ODSJsviD_SU, https://arxiv.org/abs/2304.14365

## Sensor fusion

### V-25. Camera and LiDAR timestamps are 50 ms apart. Quantify the error for an oncoming car and describe proper time synchronization.  `★★☆` `derive`
**Why it's asked:** Time sync bugs are among the most common real-world fusion failures.
**Strong answer:**
- An oncoming car at 30 m/s with ego at 30 m/s gives a closing speed of 60 m/s, so a 50 ms offset is a **3 m** longitudinal error. A crossing cyclist at 5 m/s gives 0.25 m lateral, enough to break the association at range.
- Sources of offset:
  - Unsynced clocks.
  - **LiDAR sweep duration** (about 100 ms per 360° at 10 Hz, so points within one sweep span 100 ms).
  - **Rolling-shutter readout** (≈ 20–30 ms top to bottom).
  - Exposure time, and transport and processing latency.
- Fixes:
  - Hardware time sync (PTP/gPTP, PPS from GNSS).
  - **Hardware-triggered cameras** fired when the LiDAR beam sweeps past each camera's FOV (nuScenes does this).
  - Per-point timestamps with **ego-motion compensation** (de-skew).
  - Use *measurement* timestamps (not arrival time) and motion-compensate objects in the fusion state (predict to a common time).
**Follow-ups:**
- How do you detect a sync bug from data? → Project LiDAR onto the image for moving vs static objects: static points align and moving ones are offset along the motion direction.
- Out-of-sequence measurements (radar arrives late)? → Retrodiction, or buffer the state and re-filter.
**Trap:** Only fixing clocks, ignoring the sweep and rolling-shutter intra-frame time.
**Source:** https://arxiv.org/abs/1903.11027, https://arxiv.org/abs/1912.04838

### V-26. After a few months in the fleet, fusion association errors increase on far objects only. Hypothesis: calibration drift. Quantify and propose detection/mitigation.  `★★☆` `scenario`
**Why it's asked:** It tests whether you can connect geometry with operations.
**Strong answer:**
- A yaw error of 0.5° between camera and LiDAR gives a lateral offset of Z·tan(0.5°): **0.09 m at 10 m but 0.44 m at 50 m and 0.87 m at 100 m**. That is why only *far* objects break, enough to swap lanes at long range.
- Causes: mounting shifts (thermal cycles, vibration, windshield replacement, minor collisions), and changes in suspension load and pitch.
- **Detect online:**
  - Continuously score LiDAR-edge ↔ image-edge alignment, or the cross-sensor residuals of matched tracks.
  - Static road-feature (lane marking, pole) reprojection error.
  - Statistics of association distances per range bin.
- **Mitigate:**
  - Targetless online calibration refinement.
  - Fusion gating that widens with the estimated calibration uncertainty.
  - Health monitoring that raises a degraded mode and triggers a service recalibration.
**Follow-ups:**
- Why not recalibrate continuously by ML? → Possible, but you need guarantees on convergence and observability. Straight-road driving makes some parameters unobservable.
- Effect on BEV networks trained with fixed extrinsics? → Feature misalignment between cameras in overlap regions; train with extrinsic jitter augmentation.
**Trap:** "Retrain the model", when the model isn't what changed.
**Source:** https://arxiv.org/abs/2205.13542, https://arxiv.org/abs/1903.11027

### V-27. Early vs mid vs late fusion — answer specifically for sensor *failure* and *safety argumentation*, and include radar's role.  `★★★` `design`
**Why it's asked:** The flashcards cover the basics; this probes system-level judgement.
**Strong answer:**
- **Late (object-level) fusion:**
  - Independent per-sensor pipelines, which supports **redundancy / ASIL decomposition** and diverse failure modes.
  - Easy to reason about when one sensor degrades, but it loses complementary low-level cues.
  - Needs consistent uncertainty (calibrated covariances) to fuse well.
- **Mid (BEV feature) fusion:**
  - Best accuracy, but sensors are coupled inside one network, so a failure mode may be shared.
  - Must be trained with sensor dropout and validated per degraded mode.
- **Early (raw) fusion:**
  - The tightest coupling; the most sensitive to calibration and sync.
- **Radar:**
  - Direct **Doppler velocity**, robust in rain, fog and darkness, with long range.
  - But low angular resolution (several degrees, improving with 4D imaging radar), multipath ghosts (guardrails, tunnels), and stationary-target ambiguity (bridges, manhole covers). Its velocity complements camera semantics in fusion.
- A common production pattern is a BEV fusion network as the main channel plus independent geometric or legacy channels as **safety monitors**.
**Follow-ups:**
- Why was radar historically bad at stopped vehicles? → Stationary returns are filtered to avoid braking for bridges and signs, so a stopped car is indistinguishable without elevation and classification.
- How do you fuse a camera detection with a radar return? → Gate in range and angle, associate with Hungarian or JPDA, update a filter whose measurement model differs per sensor.
**Trap:** Picking "early fusion because it's most accurate" without discussing failure and validation.
**Source:** https://arxiv.org/abs/2205.13542, https://arxiv.org/abs/1708.06374

## Tracking

### V-28. Write the Kalman filter predict/update steps. When do you need an EKF or UKF for vehicle tracking, and how do you tune Q and R?  `★★☆` `derive`
**Why it's asked:** Every AV perception loop asks about filtering.
**Strong answer:**
- **Predict:** x⁻ = F x, P⁻ = F P Fᵀ + Q.
- **Update:**
  - Innovation y = z − H x⁻, with covariance S = H P⁻ Hᵀ + R.
  - Gain K = P⁻ Hᵀ S⁻¹.
  - x = x⁻ + K y, P = (I − K H) P⁻.
- **Non-linearity:**
  - **CTRV/CTRA** motion models (turning vehicles) and **radar polar measurements** (r, θ, ṙ) are non-linear.
  - The **EKF** linearizes with Jacobians at the estimate, which can diverge if the curvature is strong or the estimate is poor.
  - The **UKF** propagates 2n+1 sigma points through the true non-linearity, giving second-order accuracy without Jacobians at similar cost for small n.
- **Tuning:**
  - R from sensor specs and empirical residuals.
  - Q encodes unmodelled acceleration (e.g. σ_a ≈ 2–3 m/s² for cars).
  - Check consistency with **NIS** (yᵀS⁻¹y ~ χ² with dim(z) DoF): if the mean is above dim(z), the filter is over-confident.
**Follow-ups:**
- What's Mahalanobis gating? → Accept an association only if yᵀS⁻¹y < the χ² threshold (e.g. 9.21 for 2-D at 99%).
- IMM? → Run multiple motion models (constant velocity / turning / stopped) and mix them by mode probability; good for manoeuvring targets.
**Trap:** Setting Q tiny "for smoothness", which makes the filter lag manoeuvres and lose tracks at turns.
**Source:** https://arxiv.org/abs/1602.00763

### V-29. At a busy intersection your tracker produces many ID switches when pedestrians cross each other. Diagnose and fix.  `★★☆` `debug`
**Why it's asked:** It is a practical MOT debugging question.
**Strong answer:**
- **Check detection first:** a low-score detection dropped by the threshold during occlusion means the track dies and is reborn (an ID switch). **ByteTrack** associates high-score detections first, then matches **low-score detections** to the remaining tracks, recovering occluded people without adding false-positive tracks.
- **Association cost:** IoU alone fails when boxes overlap. Add **appearance embeddings** (DeepSORT/ReID), **motion gating** (Mahalanobis), and for 3D tracking use BEV centre distance instead of image IoU.
- **Track management:** tentative→confirmed hits (e.g. 3), max_age (keep coasting tracks alive for about 1 s with the prediction), and a re-identification window.
- **Camera motion:** in image space, ego-rotation shifts all boxes. Apply camera-motion compensation, or track in world/BEV coordinates.
- Measure with **IDF1 / AssA** (association-focused), not just MOTA.
**Follow-ups:**
- Why does tracking in 3D help? → Pedestrians crossing in the image are separated in depth and BEV, so there are fewer ambiguous overlaps.
- Joint detection and tracking (CenterTrack, MOTR)? → End-to-end association via offsets or queries; less hand tuning, harder to verify.
**Trap:** Only tuning the IoU threshold.
**Source:** https://arxiv.org/abs/2110.06864, https://arxiv.org/abs/1602.00763

### V-30. MOTA vs IDF1 vs HOTA: a tracker with perfect association but mediocre detection vs one with perfect detection but frequent ID swaps. Which metric ranks them how?  `★★★` `trap`
**Why it's asked:** It tests metric reasoning in tracking.
**Strong answer:**
- **MOTA** = 1 − (FN + FP + IDSW)/GT. It is dominated by **detection** (FN and FP outnumber ID switches), can be negative, and **barely penalizes association** errors. The perfect-detection, ID-swapping tracker scores high.
- **IDF1** = 2·IDTP/(2·IDTP + IDFP + IDFN), based on a global one-to-one identity matching. It is dominated by **association**, so it favours the perfect-association tracker.
- **HOTA** = √(DetA·AssA), averaged over localization thresholds α ∈ [0.05, 0.95]. It **balances** both and decomposes them into DetA, AssA and LocA for diagnosis. It is now standard for MOTChallenge/KITTI.
- For AV, pair HOTA with task metrics (track latency to confirm, ID persistence for key actors, velocity error).
**Follow-ups:**
- Why does MOTA undercount ID errors? → Each switch counts once, at the frame where it happens, while a missed detection counts every frame.
- nuScenes tracking metric? → AMOTA (recall-normalized MOTA, MOTAR, averaged over recall thresholds) plus AMOTP.
**Trap:** Reporting only MOTA for a tracker meant for prediction and planning, where identity continuity matters.
**Source:** https://arxiv.org/abs/2009.07736

## AV-specific: data, safety, deployment

### V-31. Design the trigger logic for mining a rare event ("debris on highway" or "child running from between parked cars") from a fleet of 1M cars with tight upload bandwidth.  `★★★` `design`
**Why it's asked:** Data-engine design is a signature Tesla/Waymo/Mobileye question; the flashcard covers the concept, not the design.
**Strong answer:**
- **Onboard triggers** (cheap, run in shadow mode):
  - **Model disagreement:** current vs candidate model, camera vs radar, detection flicker across frames, tracker births and deaths without motion.
  - **Driver behaviour mismatch:** hard braking or a swerve with no detected cause; takeovers.
  - **Low confidence / high-entropy** heads; OOD scores on embeddings.
  - **Specific classifiers** for the target concept, tuned for high recall.
- **Budget control:** rate-limit per car, prioritize by novelty (embedding distance to the existing dataset), dedupe by location and time, and upload snippets (e.g. ±5 s) rather than whole drives.
- **Offboard:**
  - Retrieval (CLIP-style) to expand positives.
  - Auto-label with large offline models plus human QA.
  - Add to **train and to per-scenario test sets** (a "unit test" per failure mode).
  - Measure the trigger's **precision** and iterate on it.
- Close the loop: deploy the trigger → collect → label → retrain → shadow-evaluate → ship. Track rare-class recall over releases.
**Follow-ups:**
- How do you estimate the recall of your triggers? → Seed with known positives (labelled drives) and measure how many fire; also run random uploads as an unbiased control sample.
- Privacy? → Blur faces and plates on upload, apply retention policies, and stay GDPR-compliant (very relevant for EU OEMs).
**Trap:** "Upload everything and label it." Bandwidth and labelling costs make that impossible; selectivity is the whole game.
**Source:** https://www.youtube.com/watch?v=g6bOwQdCJrc, https://www.youtube.com/watch?v=j0z4FweCy4M

### V-32. Active learning for perception: why does pure uncertainty sampling often fail, and what do you do instead?  `★★☆` `why`
**Why it's asked:** It tests practical ML judgement beyond textbook definitions.
**Strong answer:**
- Pure top-uncertainty selection picks **redundant** samples (many frames of the same confusing billboard), **outliers and noise** (corrupted frames, sensor faults) and **unlearnable ambiguity** (label-policy edge cases). The selection also follows the current model's blind spots, but miscalibrated confidence means "uncertain" ≠ "useful".
- Better:
  - **Hybrid diversity + uncertainty** (core-set / k-center on embeddings, cluster then sample).
  - **Ensemble or MC-dropout disagreement** instead of softmax entropy.
  - **Stratification** by scenario slices (night, rain, region).
  - Business priority weighting (safety-critical classes).
  - Always keep a **random slice** for unbiased evaluation.
- For detection: aggregate box-level uncertainty per image carefully (max vs mean), and include **missing-object** signals (temporal inconsistency) because uncertainty can't see false negatives.
**Follow-ups:**
- Why can't confidence find false negatives? → A missed object produces no box at all. Use temporal or other-sensor inconsistency instead.
- Cold start? → Begin with diversity sampling; uncertainty is unreliable when the model is weak.
**Trap:** "Label the lowest-confidence samples" as the full answer.
**Source:** https://www.youtube.com/watch?v=g6bOwQdCJrc

### V-33. Global 3D-detection mAP went up 1.5 points in the new release, but the safety team blocks it. What evaluation did they likely run that you didn't?  `★★★` `scenario`
**Why it's asked:** It is the core "evaluate what matters" question in AV.
**Strong answer:**
- **Per-distance bins** (0–30, 30–50, 50–80, 80 m+): gains near, regressions far (where braking decisions are made at highway speed).
- **Per class:** pedestrian/cyclist recall regressed while cars improved (cars dominate the counts).
- **At the operating point**, not area under the curve: recall at the deployed threshold for the safety-critical classes, and false-positive rate per km (phantom braking).
- **In-path / relevance-weighted** metrics: objects in the ego corridor matter more.
- **Localization quality:** longitudinal distance error (%) and velocity error. nuScenes **NDS** combines mAP with the translation, scale, orientation, velocity and attribute errors. Waymo uses **APH** (heading-weighted AP) and difficulty levels by point count.
- **Temporal:** time-to-first-detection, track stability, flicker.
- **Scenario regression suites:** curated failure cases from the fleet that must not regress.
**Follow-ups:**
- How do you avoid overfitting to the regression suite? → Hold out a fresh scenario set each release, and rotate in new fleet failures.
- How do you decide the release? → Non-inferiority tests per critical slice with confidence intervals, plus closed-loop simulation and shadow-mode metrics.
**Trap:** Arguing that "mAP improved so it's better".
**Source:** https://arxiv.org/abs/1903.11027, https://arxiv.org/abs/1912.04838

### V-34. ISO 26262 vs SOTIF (ISO 21448): where does an ML perception error fall, and what does each require of you as an ML engineer?  `★★☆` `why`
**Why it's asked:** Automotive employers expect safety-standard awareness even in ML roles.
**Strong answer:**
- **ISO 26262 (functional safety):** hazards from **malfunctions** of E/E systems, i.e. random hardware faults and systematic faults in development. It uses ASIL A–D from severity × exposure × controllability, plus V-model processes, traceability, and hardware metrics (bit-flips, so ECC, lock-step).
- **SOTIF (ISO 21448):** hazards from **functional insufficiencies with no fault**: the system works as designed but the specification or performance is inadequate (a NN misses a pedestrian in glare). It classifies scenarios as known/unknown × safe/unsafe and aims to shrink the unknown-unsafe region through analysis, testing and field monitoring.
- **ML misdetections mostly fall under SOTIF.** As an ML engineer you contribute:
  - The operational design domain (ODD) definition and data coverage of it.
  - Triggering-condition analysis (rain, low sun, unusual objects).
  - Per-slice performance evidence with confidence bounds.
  - Monitoring and OOD detection.
  - Traceable datasets and models.
- Newer guidance addresses AI specifically: **ISO/PAS 8800** (AI in road vehicles), and UL 4600 for autonomous safety cases. Mobileye's **RSS** formalizes safe-distance rules on top of perception.
**Follow-ups:**
- Why is "99.9% recall" not a safety argument? → It needs an ODD, exposure-weighted rates, a confidence interval and a coupling to hazard severity; per-frame recall ≠ per-event safety.
- How can hardware faults affect a NN? → Bit-flips in weights or activations; mitigate with ECC memory, lock-step cores and plausibility checks.
**Trap:** "ISO 26262 covers ML errors." It mostly addresses faults; ML performance limits are SOTIF.
**Source:** https://en.wikipedia.org/wiki/ISO_26262, https://arxiv.org/abs/1708.06374, https://waymo.com/safety/

### V-35. Build a latency budget for a camera-based ADAS perception stack at highway speed. Where does the time go and what would you cut first?  `★★☆` `design`
**Why it's asked:** It tests system-level thinking about real-time constraints.
**Strong answer:**
- At 36 m/s (130 km/h), every **100 ms = 3.6 m** travelled before reacting. Budget end-to-end from **photon to actuation**, not just model inference.
- Typical sketch at 30 fps (33 ms frame period):
  - Exposure + readout: about 10–30 ms.
  - ISP + transfer: about 5–10 ms.
  - Preprocessing (resize, normalize, undistort): about 2–5 ms (fuse it into the network or ISP).
  - Backbone + heads (shared multi-task "HydraNet" style): about 10–25 ms on GPU/DLA.
  - Post-processing (decode, NMS): about 1–5 ms, and it is variable.
  - Tracking/fusion: about 2–5 ms.
  - Transport to planning.
- What to cut first:
  - Share one backbone across tasks.
  - INT8.
  - Move pre/post-processing onto the accelerator.
  - Fixed input shapes.
  - NMS-free heads for bounded WCET.
  - Pipeline overlap (frame t+1 preprocessing during t's inference).
  - Region-of-interest high-resolution crops instead of full-resolution input.
- Report **p99/max latency and jitter**, not the mean. Safety reasoning uses worst-case latency.
**Follow-ups:**
- GPU vs DLA? → The DLA is power-efficient but has limited op support (unsupported layers fall back to the GPU, causing transfers). Profile the layer placement.
- Multiple cameras? → Batch the cameras of the same resolution and stagger the triggers to smooth the load.
**Trap:** Quoting only the model's inference time on a desktop GPU at batch 32.
**Source:** https://www.youtube.com/watch?v=j0z4FweCy4M, https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html

### V-36. After TensorRT INT8 PTQ, mAP drops 1 point overall but 6 points on night scenes. What happened and how do you fix it?  `★★★` `debug`
**Why it's asked:** It is a very common deployment failure, and it checks quantization depth.
**Strong answer:**
- **Calibration data was unrepresentative:** mostly daytime frames, so the activation ranges (scales) were fit to bright images. Night activations sit in a narrow low range and get crushed into few INT8 levels. Rebuild the calibration set **stratified by condition** (night, rain, tunnel, glare), with 500–1000+ images.
- **Calibrator choice:**
  - **Entropy (KL)** minimizes the information loss of the histogram, but can clip rare large activations.
  - **Percentile** (99.99%) and **MinMax** keep the outliers but waste resolution.
  - Try each per model.
- **Sensitive layers:** the first conv, the detection-head outputs (box regression), and attention or LayerNorm in ViTs. Keep them in **FP16 (mixed precision)**; find them with per-layer sensitivity analysis.
- **Per-channel weight quantization** (standard) and per-tensor activations; depthwise convs are notoriously sensitive.
- If PTQ still fails: **QAT** (fake-quant nodes, straight-through estimator for the rounding gradient, BN folded before quantization), fine-tuned for a few epochs at a low LR, starting from the PTQ scales.
- Validate **per slice**, not global mAP (see V-33).
**Follow-ups:**
- Symmetric vs asymmetric quantization? → TensorRT uses symmetric (zero-point 0). Post-ReLU activations then waste half the range unless they are unsigned.
- Calibration-cache gotcha? → The cache is tied to the network and input preprocessing; changing normalization silently invalidates it.
**Trap:** "INT8 always loses about 1%, so it's acceptable", ignoring the slice-specific collapse.
**Source:** https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html, https://arxiv.org/abs/2106.08295, https://arxiv.org/abs/1806.08342

### V-37. Expanding from Germany to Japan/UK (left-hand traffic, different signs and markings) — how do you detect, measure and mitigate domain shift?  `★★☆` `scenario`
**Why it's asked:** It is an ODD expansion question, highly relevant to OEMs.
**Strong answer:**
- **Expected shifts:**
  - Mirrored traffic flow (left-hand traffic).
  - New sign classes and shapes.
  - Lane-marking colours and styles (yellow vs white, Botts' dots).
  - Vehicle types (kei cars), road-side clutter, and climate and lighting.
- **Detect before labels exist:**
  - Embedding-distribution drift (MMD / FID-style distance to training data).
  - Shifts in the confidence histogram.
  - Rising disagreement across sensors and models.
  - Tracker flicker rates.
- **Measure:** collect and label a **held-out geography test set** first. Report per-class and per-slice metrics vs the home market.
- **Mitigate:**
  - Targeted data collection with active learning in the new region.
  - Taxonomy updates (new sign classes, so the label policy changes).
  - Careful augmentation: horizontal flip is **not** label-preserving for traffic rules (driving side, signs with text or arrows).
  - Fine-tune on mixed data to avoid forgetting the home market.
  - Test-time BN-statistics adaptation as a stop-gap only.
**Follow-ups:**
- Night/rain shift in the same region? → Condition-stratified data, photometric and weather augmentation, sensor fusion fallback, and condition-aware evaluation.
- Simulation and synthetic data? → Useful for rare configurations, but mind the sim-to-real gap. Validate on real data only.
**Trap:** "Use horizontal flip augmentation to simulate left-hand traffic." It mirrors text and signs and violates label semantics.
**Source:** https://arxiv.org/abs/1912.04838, https://www.youtube.com/watch?v=g6bOwQdCJrc

## Debugging scenarios

### V-38. Your detector misses small/far objects (pedestrians at > 60 m). Give a structured debugging plan.  `★★☆` `debug`
**Why it's asked:** It is the #1 AV perception debugging question.
**Strong answer:**
1. **Quantify:** recall vs distance and vs box height (px). Is it a sharp cliff at about 20 px?
2. **Data and labels:** are far objects labelled at all (a minimum-size label policy)? Are they filtered out by a training-time min-box filter, or ignored in eval? Is the class count per distance bin low?
3. **Resolution path:** input downscaled (1920 → 960 halves a 24-px pedestrian to 12 px). Stride 16/32 features put a 12-px object below one cell. Is there a P2/P3 head?
4. **Assignment:** do small GTs get positive samples (anchor sizes, FCOS range, IoU thresholds are harsh for tiny boxes)?
5. **Augmentation:** random scale-down or crops pushing far objects to 5 px, or mosaic distribution mismatch.
6. **Post-processing:** the score threshold or NMS removing low-score small boxes; check the PR curve per size.
- **Fixes:** higher-resolution input or a **horizon-band crop** at native resolution, P2 features, tiling (SAHI), copy-paste of small instances, loss weighting by size, a tele camera, and temporal aggregation.
**Follow-ups:**
- Cheapest compute-wise fix? → A native-resolution crop of the band around the horizon where far objects appear, plus the downscaled full frame.
- How do you know it's a model issue, not a sensor issue? → Check pixel-level visibility (blur, compression, exposure). A human labeler's recall at that size is an upper bound.
**Trap:** "Train longer / add more data" with no diagnosis by size bin.
**Source:** https://arxiv.org/abs/2202.06934, https://arxiv.org/abs/1708.02002

### V-39. The camera detector fires false positives on shadows, tar seams and road markings, causing phantom braking. How do you fix it?  `★★☆` `debug`
**Why it's asked:** It is about shortcut learning and safety impact (phantom braking is a known industry issue).
**Strong answer:**
- **Diagnose:**
  - Cluster the FPs (embedding clustering, or sampling by scene condition: low sun angle, bridges, overpass shadows).
  - Grad-CAM / attribution to check whether the model fires on dark high-contrast edges.
  - Check whether labels contain similar "background" ever: there may be no hard negatives in training.
- **Fix the data:**
  - **Hard-negative mining** (add the FP frames as background, with explicit "no object" verification).
  - Photometric augmentation (shadow and brightness patches).
  - Balance the sun-angle and time-of-day distribution.
- **Fix the system:**
  - **Temporal consistency** (require persistence over N frames, or a tracker confirmation, trading latency).
  - **Cross-sensor confirmation** before braking (radar or LiDAR must see something with height). Stereo or depth "has height" checks: shadows are flat.
  - Calibrated scores with per-class thresholds.
- Track the **FP rate per 1,000 km** and phantom-brake events in shadow mode before release.
**Follow-ups:**
- Why not just raise the threshold? → It cuts true-positive recall on dark-clothed pedestrians. Measure the trade-off per slice.
- How do you verify the fix generalizes? → Held-out geography and season with the same conditions; do not test on the mined frames themselves.
**Trap:** A purely model-centric answer without system-level confirmation logic.
**Source:** https://arxiv.org/abs/1610.02391, https://www.youtube.com/watch?v=g6bOwQdCJrc

### V-40. After retraining with 30% more data, the new model regresses on several slices. Walk through root-causing it.  `★★★` `debug`
**Why it's asked:** It tests MLOps-flavoured perception debugging; it happens in every data engine.
**Strong answer:**
1. **Is it real?** Re-run both models with multiple seeds and look at the eval variance; check that the eval set and code are identical (same version and filters).
2. **Label-policy drift:** new data labelled under a newer guideline (e.g. "occluded > 80% → ignore", or a changed box-tightness or class split such as van vs car). The model learns a mix, and the eval uses the old policy. Diff the class histograms and box statistics.
3. **Data mix shift:** the new 30% is dominated by one region, condition or camera. Under-represented slices get diluted; re-weight or stratify the sampling.
4. **Pipeline changes:** preprocessing (RGB vs BGR, resize interpolation, crop), intrinsics for a new camera, a corrupted shard, duplicates leaking into eval.
5. **Training dynamics:** more data with the same epochs means more steps, which changes the LR schedule. EMA or checkpoint selection may differ.
6. **Auto-label noise** in the new data: audit a sample per slice.
- Prevent it with **dataset versioning** (DVC / lakeFS-style), per-slice regression gates, a golden scenario set, and data unit tests (label stats, class map checksums).
**Follow-ups:**
- How do you attribute the regression to specific new data? → Ablate by subset (train without each new chunk) or use influence and data-attribution approximations; also inspect per-sample loss changes.
- Catastrophic forgetting in fine-tune vs full retrain? → If you only fine-tuned on the new data, rehearse the old data (replay) or retrain from scratch on the union.
**Trap:** "More data can't hurt, so it must be noise." It frequently hurts through policy drift and distribution shift.
**Source:** https://www.youtube.com/watch?v=g6bOwQdCJrc, http://karpathy.github.io/2019/04/25/recipe/

## Rapid-fire (one-liners)
- RF recurrence? → r_l = r_{l−1} + (k_l − 1)·Π_{i<l} s_i.
- Dilated kernel effective size? → d(k − 1) + 1.
- Focal-loss classifier bias init for π = 0.01? → b = −log(99) ≈ −4.6.
- COCO area buckets? → small < 32², medium 32²–96², large > 96² px.
- COCO maxDets default? → 100 per image (a problem in crowds).
- DETR matching cost terms? → Class probability + L1 box + GIoU.
- PQ? → SQ × RQ = (mean IoU of TPs) × TP/(TP + ½FP + ½FN).
- Tokens for 1920×1080 at p = 16? → About 8,160 (120 × 68).
- Swin attention cost? → Linear in tokens: O(N·M²·C) with window M.
- Pinhole depth error vs distance? → ΔZ ≈ Z²/(f·H)·Δh (quadratic).
- Stereo depth error? → ΔZ ≈ Z²/(f·B)·Δd.
- E vs F DoF? → E has 5, F has 7.
- F from E? → F = K'⁻ᵀ E K⁻¹.
- PointNet's key op for permutation invariance? → Shared MLP + max-pool.
- PointPillars speed in the paper? → About 62 Hz.
- LSS lift? → Outer product of the depth distribution (D bins) and the context features.
- BEVFusion BEV-pooling speed-up? → More than 40× lower view-transform latency.
- Lateral error from a 0.5° yaw miscalibration at 100 m? → ≈ 0.87 m.
- 50 ms time offset at 60 m/s closing speed? → 3 m.
- KF gain? → K = P⁻Hᵀ(HP⁻Hᵀ + R)⁻¹.
- χ² gate for 2-D at 99%? → 9.21.
- HOTA? → √(DetA × AssA), averaged over α thresholds.
- Distance at 130 km/h per 100 ms? → About 3.6 m.
- TensorRT INT8 scheme? → Symmetric quantization (zero-point 0), with per-channel weights.
- ISO 26262 vs SOTIF in one line? → Faults vs functional insufficiencies without faults.

## Best sources for this topic
- https://arxiv.org/abs/1708.02002 — focal loss: the derivations behind dense-detector imbalance, α/γ and prior init.
- https://arxiv.org/abs/2005.12872 — DETR: set prediction and Hungarian matching, the basis of BEV query detectors.
- https://arxiv.org/abs/2008.05711 — Lift-Splat-Shoot: the canonical camera-to-BEV lifting method; know its tensor shapes.
- https://arxiv.org/abs/2205.13542 — BEVFusion: mid-level camera+LiDAR fusion and the BEV-pooling efficiency story.
- https://arxiv.org/abs/2203.17270 — BEVFormer: spatial/temporal deformable attention for camera-only BEV.
- https://arxiv.org/abs/1903.11027 — nuScenes: sensor sync details, centre-distance mAP and the NDS metric definition.
- https://arxiv.org/abs/1912.04838 — Waymo Open Dataset: APH, difficulty levels and domain-generalization splits.
- https://arxiv.org/abs/2009.07736 — HOTA: why MOTA and IDF1 mislead, and how to decompose tracking errors.
- https://www.youtube.com/watch?v=g6bOwQdCJrc — Karpathy's CVPR'21 WAD keynote: data engine, triggers and vision-only depth.
- https://www.youtube.com/watch?v=ODSJsviD_SU — Tesla AI Day 2022: occupancy networks, auto-labeling and the planning stack.
- https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html — TensorRT quantization docs: INT8/FP8 schemes for edge deployment questions.
- https://arxiv.org/abs/2106.08295 — Qualcomm's quantization white paper: PTQ/QAT practice, per-channel scales, BN folding.
