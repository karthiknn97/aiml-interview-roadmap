# Modern computer vision cheatsheet

One dense page of the CV topics that come up in applied ML interviews: backbones, ViTs, detection (YOLO, DETR family, RTM family), segmentation (SAM), self-supervised learning (DINO, MAE, JEPA), vision-language models, 3D/driving perception and deployment.

Each section ends with the papers to read. Explainers for every topic are in the [online references](../resources/online-references.md#computer-vision-deep-dive); all CV links are in the [cheatsheet library](../resources/cheatsheet-library.md#05-computer-vision).

**Contents:** [Backbones](#1-backbones) · [Vision transformers](#2-vision-transformers) · [Detection](#3-detection) · [DETR family](#4-detr-family) · [RTM family](#5-openmmlab-rtm-family) · [Segmentation](#6-segmentation) · [Self-supervised](#7-self-supervised-learning) · [Vision-language](#8-vision-language) · [Generation](#9-generation-in-one-table) · [3D and driving](#10-3d-video-and-driving) · [Deployment](#11-deployment) · [Quick-fire Q&A](#12-quick-fire-interview-answers)

---

## 1. Backbones

| Idea | Formula / fact | Why it matters |
|---|---|---|
| Conv output size | `out = ⌊(in − k + 2p) / s⌋ + 1` | Shape questions are asked constantly |
| Conv params | `k·k·C_in·C_out (+ C_out bias)`; depthwise: `k·k·C` | Explains why MobileNet/ConvNeXt blocks are cheap |
| Receptive field | grows by `(k − 1)·∏(earlier strides)` per layer | Large objects need a large receptive field or a pyramid |
| ResNet | `y = F(x) + x` | Identity path keeps gradients flowing in very deep nets |
| ConvNeXt | ResNet "modernised": 7×7 depthwise conv, LayerNorm, GELU, inverted bottleneck, patchify stem | A pure CNN can match Swin when trained with ViT recipes |
| FPN | top-down upsampling + lateral 1×1 connections → features P2–P6 | Small objects use high-resolution levels, large objects use coarse ones |

**Inductive bias:** CNNs assume locality and translation equivariance, so they learn well from small data. ViTs assume little, so they need more data or stronger augmentation/distillation, but they scale better.

📄 [ResNet](https://arxiv.org/abs/1512.03385) · [FPN](https://arxiv.org/abs/1612.03144) · [ConvNeXt](https://arxiv.org/abs/2201.03545)

## 2. Vision transformers

```
image H×W×3 → split into P×P patches → N = HW/P² tokens → linear projection to D
→ prepend [CLS] → add position embeddings → L × (MHSA + MLP, pre-LayerNorm) → head on [CLS] (or mean-pool)
ViT-B/16 at 224²: N = 196 patches + 1 CLS = 197 tokens, D = 768, 12 layers, 12 heads, ~86 M params
```

| Model | Key change | Remember |
|---|---|---|
| **ViT** | Patches as tokens, global self-attention | Attention cost is `O(N²·D)`; changing resolution means interpolating position embeddings |
| **DeiT** | Distillation token learns from a CNN teacher; heavy augmentation | ViT trained on ImageNet-1k alone, no JFT |
| **Swin** | Attention inside local windows (7×7), shifted every other layer; patch merging builds a pyramid | Cost linear in image size; drop-in backbone for detection/segmentation |
| **Hierarchical / efficient** | MobileViT (conv + transformer), EfficientViT, Token Merging (ToMe) merges similar tokens | ToMe gives about 2× throughput with no retraining |

**Interview angles:** why patch size matters (smaller → more tokens → quadratic cost, finer detail); CLS vs mean-pooling; why ViTs need more data (weak inductive bias); attention maps as free saliency.

📄 [ViT](https://arxiv.org/abs/2010.11929) · [DeiT](https://arxiv.org/abs/2012.12877) · [Swin](https://arxiv.org/abs/2103.14030) · [ToMe](https://arxiv.org/abs/2210.09461)

## 3. Detection

| Family | Examples | How it works | Trade-off |
|---|---|---|---|
| Two-stage | Faster/Mask R-CNN | RPN proposes regions → RoIAlign → classify + refine | Accurate, slower |
| One-stage, anchor-based | SSD, RetinaNet, YOLOv3–v5 | Dense predictions on anchors at every location | Fast; anchors need tuning |
| One-stage, anchor-free | FCOS, CenterNet, YOLOX, YOLOv8–11, RTMDet | Predict distances to box sides / centre points | Simpler, fewer hyper-parameters |
| Set prediction | DETR family | Fixed set of object queries, Hungarian matching, no NMS | End-to-end; historically slow to train |

**Core formulas**

- IoU = `|A ∩ B| / |A ∪ B|`. GIoU, DIoU and CIoU add terms for non-overlapping boxes, centre distance and aspect ratio.
- **NMS:** sort by score, keep the top box, drop the others with IoU > threshold, repeat. Soft-NMS decays scores instead of dropping.
- **Focal loss:** `FL(p_t) = −α_t (1 − p_t)^γ log(p_t)`, usually γ = 2 and α = 0.25. It down-weights easy negatives (RetinaNet).
- **AP:** area under the precision-recall curve for one class at one IoU threshold. COCO **mAP** = mean over classes *and* IoU thresholds 0.50:0.05:0.95. "AP50" uses IoU 0.5 only.
- **Label assignment** (which prediction is responsible for which object) matters as much as architecture: IoU-based (anchors), centre sampling (FCOS), SimOTA (YOLOX), task-aligned (YOLOv8), dynamic soft labels (RTMDet), Hungarian (DETR).

📄 [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [RetinaNet](https://arxiv.org/abs/1708.02002) · [FCOS](https://arxiv.org/abs/1904.01355) · [YOLOX](https://arxiv.org/abs/2107.08430)

## 4. DETR family

```
backbone → transformer encoder → decoder with N learned object queries → N × (class, box)
loss: Hungarian matching between predictions and ground truth (class + L1 + GIoU cost),
      then CE + L1 + GIoU on matched pairs; unmatched queries predict "no object"
```

| Model | Year | Fix | Effect |
|---|---|---|---|
| **DETR** | 2020 | Set prediction, no anchors, no NMS | Elegant, but ~500 training epochs and weak on small objects |
| **Deformable DETR** | 2020 | Each query attends to a few sampled points across multi-scale features | ~10× fewer epochs, much better small-object AP |
| **DAB / DN-DETR** | 2022 | Queries are explicit anchor boxes; denoising of noised GT boxes | Stable matching, faster convergence |
| **DINO (detector)** | 2022 | Contrastive denoising, mixed query selection, "look forward twice" | First DETR to top COCO; not the same as self-supervised DINO |
| **Co-DETR** | 2022 | Extra one-to-many auxiliary heads (ATSS, Faster R-CNN) during training only | More positive supervision for the encoder; same inference cost |
| **RT-DETR** | 2023 | Efficient hybrid encoder (intra-scale attention + cross-scale CNN fusion) and IoU-aware query selection | Real-time, NMS-free; beats YOLOs at similar speed |
| **Grounding DINO** | 2023 | DINO + text encoder with cross-modal fusion | Open-vocabulary detection from text prompts; often paired with SAM |

**Why NMS-free matters:** NMS is a sequential post-processing step with a hand-tuned threshold. It adds latency that varies with scene density and is awkward to accelerate. One-to-one matching removes it.

📄 [DETR](https://arxiv.org/abs/2005.12872) · [Deformable DETR](https://arxiv.org/abs/2010.04159) · [DINO-DETR](https://arxiv.org/abs/2203.03605) · [Co-DETR](https://arxiv.org/abs/2211.12860) · [RT-DETR](https://arxiv.org/abs/2304.08069) · [Grounding DINO](https://arxiv.org/abs/2303.05499)

## 5. OpenMMLab RTM family

Real-time models from MMDetection and MMPose, popular for deployment (ONNX/TensorRT export via MMDeploy).

| Model | Task | Key ideas |
|---|---|---|
| **RTMDet** | Detection, instance seg, rotated boxes | CSPNeXt backbone/neck with large-kernel depthwise convs; shared detection-head convs with separate BatchNorm; dynamic soft-label assignment |
| **RTMPose** | Top-down 2D pose | Detect people first, then predict keypoints per crop. **SimCC**: treat x and y as two 1-D classification problems instead of 2-D heatmaps; Gated Attention Unit refines keypoint features. Fast on CPU and mobile |
| **RTMO** | One-stage multi-person pose | YOLO-style dense prediction with coordinate classification (dual 1-D heatmaps); speed doesn't depend on the number of people |
| **RTMW** | Whole-body pose | 133 keypoints (body, feet, face, hands) |

**Top-down vs bottom-up/one-stage pose:** top-down is more accurate per person but its cost grows with person count. One-stage has constant cost, which is better for crowds.

📄 [RTMDet](https://arxiv.org/abs/2212.07784) · [RTMPose](https://arxiv.org/abs/2303.07399) · [RTMO](https://arxiv.org/abs/2312.07526)

## 6. Segmentation

| Task | Output | Typical models |
|---|---|---|
| Semantic | Class per pixel | FCN, U-Net (encoder-decoder + skip connections), DeepLab (atrous conv, ASPP) |
| Instance | Mask per object | Mask R-CNN (adds a mask head; RoIAlign avoids quantisation) |
| Panoptic | Stuff + things, each pixel one segment | Panoptic FPN, Mask2Former |
| Universal | One model for all three | **Mask2Former**: queries predict masks; *masked attention* limits each query to its current mask |
| Promptable | Mask for any prompt | **SAM** family |

**SAM family**

- **SAM (2023):** heavy MAE-pretrained ViT image encoder (run once per image), light prompt encoder (points, boxes, masks) and fast mask decoder. It outputs 3 masks to handle ambiguity. Trained on SA-1B (11 M images, 1.1 B masks) using a model-in-the-loop data engine.
- **SAM 2 (2024):** adds streaming memory (memory encoder, bank and attention) so one click tracks an object through a video.
- **SAM 3 (2025):** *promptable concept segmentation*. A noun phrase or image exemplar returns masks for **all** matching instances, with identities in video.

**Metrics:** IoU/Jaccard; Dice = `2|A ∩ B| / (|A| + |B|)`; mIoU averages over classes; Panoptic Quality `PQ = SQ × RQ` (segmentation quality × recognition quality).

📄 [U-Net](https://arxiv.org/abs/1505.04597) · [Mask R-CNN](https://arxiv.org/abs/1703.06870) · [Mask2Former](https://arxiv.org/abs/2112.01527) · [SAM](https://arxiv.org/abs/2304.02643) · [SAM 2](https://arxiv.org/abs/2408.00714) · [SAM 3](https://arxiv.org/abs/2511.16719)

## 7. Self-supervised learning

The goal is to learn features from unlabeled images. The central risk is **collapse**: every input maps to the same vector.

| Family | Methods | Learning signal | How collapse is avoided |
|---|---|---|---|
| Contrastive | SimCLR, MoCo | Pull two augmentations of one image together, push other images apart (InfoNCE) | Negatives: large batch (SimCLR) or queue + momentum encoder (MoCo) |
| Non-contrastive | BYOL, SimSiam | Predict one view's embedding from the other | Predictor head + stop-gradient / EMA teacher |
| Clustering | SwAV | Swap cluster assignments between views | Equal-partition (Sinkhorn) constraint |
| Self-distillation | **DINO**, DINOv2, DINOv3 | Student matches EMA teacher's softmax over multi-crop views | Teacher *centering* + *sharpening* |
| Masked image modeling | **MAE**, BEiT, iBOT | Reconstruct masked patches | Reconstruction target is fixed |
| Joint-embedding predictive | **I-JEPA**, V-JEPA, V-JEPA 2 | Predict *embeddings* of masked target blocks from a context block | EMA target encoder, prediction in latent space |

**InfoNCE:** `L = −log [ exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) ]` (cosine similarity, temperature τ).

**Key facts**

- **MAE:** masks 75 % of patches. The encoder sees only visible patches (cheap) and a small decoder reconstructs pixels. Strong for fine-tuning, weaker for frozen linear probes.
- **DINO:** ViT attention maps segment objects without labels; k-NN on frozen features works well.
- **DINOv2:** DINO + iBOT losses on a curated 142 M-image dataset (LVD-142M), then distilled into smaller ViTs. It is the default frozen feature extractor for depth, segmentation and retrieval.
- **DINOv3:** a 7 B-parameter teacher trained on ~1.7 B images. *Gram anchoring* stops dense (patch-level) features degrading during long training. Distilled to ViT and ConvNeXt variants.
- **JEPA (LeCun):** predicting pixels wastes capacity on unpredictable detail, so predict in representation space. I-JEPA needs no hand-crafted augmentations. V-JEPA does the same for video. V-JEPA 2 is trained on 1 M+ hours of video, and its action-conditioned version (V-JEPA 2-AC) plans robot actions zero-shot.

**MAE vs DINO vs JEPA in one line:** MAE reconstructs pixels (good for fine-tuning), DINO matches global embeddings across views (good frozen features), JEPA predicts masked embeddings (semantic features without augmentation tricks, a route to world models).

📄 [SimCLR](https://arxiv.org/abs/2002.05709) · [MoCo](https://arxiv.org/abs/1911.05722) · [BYOL](https://arxiv.org/abs/2006.07733) · [DINO](https://arxiv.org/abs/2104.14294) · [MAE](https://arxiv.org/abs/2111.06377) · [DINOv2](https://arxiv.org/abs/2304.07193) · [DINOv3](https://arxiv.org/abs/2508.10104) · [I-JEPA](https://arxiv.org/abs/2301.08243) · [V-JEPA](https://arxiv.org/abs/2404.08471) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [SSL cookbook](https://arxiv.org/abs/2304.12210)

## 8. Vision-language

| Model | Idea |
|---|---|
| **CLIP** | Image and text encoders trained on 400 M pairs with a symmetric contrastive (softmax) loss over the batch. Zero-shot classification: embed "a photo of a {class}" and pick the nearest |
| **SigLIP / SigLIP 2** | Replaces the softmax over the batch with an independent **sigmoid** loss per pair. No global normalisation, works with smaller batches; common VLM vision encoder |
| **Open-vocabulary detection** | OWL-ViT, Grounding DINO: match region features to text embeddings |

**VLM = vision encoder + connector + LLM**

| Connector | Used by | How |
|---|---|---|
| MLP projector | LLaVA | Project every patch token into the LLM embedding space (simple, many tokens) |
| Q-Former | BLIP-2 | ~32 learned queries cross-attend to image features (few tokens, frozen encoder and LLM) |
| Perceiver resampler + gated cross-attention | Flamingo | Fixed number of visual tokens fed into frozen LLM layers via cross-attention |
| Native dynamic resolution | Qwen2-VL | Variable number of tokens per image; M-RoPE encodes height, width and time |

Training is usually done in stages: (1) align the connector on caption pairs with the encoder and LLM frozen, (2) instruction-tune on visual Q&A, (3) optionally preference-tune.

📄 [CLIP](https://arxiv.org/abs/2103.00020) · [SigLIP](https://arxiv.org/abs/2303.15343) · [BLIP-2](https://arxiv.org/abs/2301.12597) · [LLaVA](https://arxiv.org/abs/2304.08485) · [Flamingo](https://arxiv.org/abs/2204.14198)

## 9. Generation in one table

| Concept | One line |
|---|---|
| DDPM | Add Gaussian noise over T steps; train a network to predict the noise: `L = ‖ε − ε_θ(x_t, t)‖²` |
| Classifier-free guidance | `ε̂ = ε_uncond + w (ε_cond − ε_uncond)`; higher w = more prompt-faithful, less diverse |
| Latent diffusion | Diffuse in a VAE latent space, not pixels (Stable Diffusion) |
| DiT | Replace the U-Net with a transformer over latent patches; scales like ViTs |
| Flow matching | Learn a velocity field along straight noise→data paths; fewer sampling steps |

📄 [DDPM](https://arxiv.org/abs/2006.11239) · [Latent diffusion](https://arxiv.org/abs/2112.10752) · [DiT](https://arxiv.org/abs/2212.09748) · [Flow matching guide](https://arxiv.org/abs/2412.06264)

**Go deeper:** the [generative models and world models](../resources/cheatsheet-library.md#generative-models-and-world-models-aris-deep-dives) sheets cover VAE/VQGAN, diffusion, flow matching, distillation, post-training, image/video/3D generation and world models, each opening with a TL;DR.

## 10. 3D, video and driving

**Interview practice:** [Human-centric computer vision](../resources/online-references.md#human-centric-computer-vision) covers body pose, hand tracking, face analysis, head pose, gaze and driver monitoring. The [camera drowsiness track](../resources/online-references.md#camera-based-drowsiness-detection) adds worked examples, a timestamp replay and automotive validation questions.

| Topic | Key idea |
|---|---|
| Monocular depth | Relative depth is scale-ambiguous; metric depth needs camera intrinsics or learned scale. **Depth Anything** trains on large unlabeled data with a teacher; V2 uses synthetic labels for sharp detail |
| Optical flow | **RAFT**: all-pairs correlation volume + recurrent (GRU) refinement of one flow field |
| Multi-object tracking | **SORT**: Kalman filter predicts boxes, Hungarian matching on IoU. **DeepSORT**: adds appearance embeddings. **ByteTrack**: also matches *low-score* detections in a second pass, which recovers occluded objects |
| Point clouds | **PointNet**: shared per-point MLP + max-pool (permutation invariant). **PointPillars**: vertical pillars → pseudo-image → 2-D CNN. **CenterPoint**: detect object centres in BEV, then refine |
| Camera BEV | **Lift-Splat-Shoot**: predict a depth distribution per pixel, lift features to 3D, splat onto a BEV grid. **BEVFormer**: BEV queries use spatial cross-attention into camera views and temporal self-attention to the previous BEV |
| Fusion | **BEVFusion**: camera and LiDAR both mapped to BEV, then fused. Fusion can be early (raw data), mid (features, most common) or late (detections) |
| Occupancy | Predict whether each 3D voxel is occupied (and its class), which handles odd-shaped obstacles boxes miss (Occ3D benchmark) |
| End-to-end driving | **UniAD**: tracking, mapping, motion forecasting, occupancy and planning in one network, all optimised for planning |
| Scene reconstruction | **NeRF**: MLP maps (x, y, z, view direction) to colour and density, rendered by volume rendering. **3D Gaussian Splatting**: explicit Gaussians rasterised in real time |
| Video models | I3D (inflated 3-D convs), TimeSformer (divided space/time attention), VideoMAE (90 %+ tube masking) |
| Multi-view geometry | Pinhole x = K[R\|t]X; essential E = [t]×R (5-point), fundamental F = K'⁻ᵀEK⁻¹ (normalised 8-point), x'ᵀFx = 0. Triangulate, solve PnP inside RANSAC, then refine everything with **bundle adjustment** (Levenberg-Marquardt over reprojection error, Schur complement). Stereo depth Z = fB/d |
| SfM and SLAM | **COLMAP**: incremental SfM (match → two-view init → register via PnP → triangulate → BA). **GLOMAP**: global SfM (rotation averaging + global positioning). **ORB-SLAM3**: tracking, local mapping and loop closure. Monocular scale is unobservable |
| Learned 3D | **SuperPoint / LightGlue / LoFTR**: learned keypoints and matching. **DUSt3R / MASt3R**: regress per-pixel 3D point maps from image pairs, no calibration needed. **VGGT**: cameras, depth and point maps for many views in one forward pass. **DROID-SLAM**: recurrent dense BA |

📄 [Depth Anything](https://arxiv.org/abs/2401.10891) · [RAFT](https://arxiv.org/abs/2003.12039) · [SORT](https://arxiv.org/abs/1602.00763) · [ByteTrack](https://arxiv.org/abs/2110.06864) · [PointNet](https://arxiv.org/abs/1612.00593) · [PointPillars](https://arxiv.org/abs/1812.05784) · [CenterPoint](https://arxiv.org/abs/2006.11275) · [LSS](https://arxiv.org/abs/2008.05711) · [BEVFormer](https://arxiv.org/abs/2203.17270) · [BEVFusion](https://arxiv.org/abs/2205.13542) · [UniAD](https://arxiv.org/abs/2212.10156) · [3DGS](https://arxiv.org/abs/2308.04079) · [COLMAP](https://demuc.de/papers/schoenberger2016sfm.pdf) · [GLOMAP](https://arxiv.org/abs/2407.20219) · [LightGlue](https://arxiv.org/abs/2306.13643) · [DUSt3R](https://arxiv.org/abs/2312.14132) · [VGGT](https://arxiv.org/abs/2503.11651)

**Go deeper:** the [3D multi-view geometry](../resources/cheatsheet-library.md#3d-multi-view-geometry-classic-papers) papers (calibration, 8-point, 5-point, bundle adjustment, SfM, SLAM, learned matching and feed-forward 3D), plus courses and tools in the [online references](../resources/online-references.md#3d-multi-view-geometry).

## 11. Deployment

| Step | What to know |
|---|---|
| Export | PyTorch → ONNX (check opset and dynamic axes; validate outputs numerically against PyTorch) |
| Compile | TensorRT builds an engine for one GPU: layer fusion, kernel auto-tuning, FP16/INT8 |
| Quantise | **PTQ**: calibrate activation ranges on a few hundred real images. **QAT**: fake-quantise during fine-tuning when PTQ loses too much accuracy. Keep sensitive layers (first conv, detection head) in FP16 if needed |
| Measure | Report p50/p99 latency at fixed batch and resolution, including pre-processing, NMS and memory copies, not just model FLOPs |
| Pipeline | Decode → resize → infer → post-process on GPU (DeepStream/GStreamer) to avoid CPU round-trips for multi-camera video |

Common latency wins: lower input resolution, NMS-free heads (RT-DETR), smaller backbone + distillation, INT8, batching streams, and avoiding Python in the hot loop.

## 12. Quick-fire interview answers

1. **Why does DETR not need NMS?** Hungarian matching assigns each object to exactly one query during training, so the model learns not to output duplicates.
2. **Why did the original DETR train slowly?** Global attention starts near-uniform over all pixels and needs many epochs to focus; there is no multi-scale input. Deformable attention fixes both.
3. **ViT vs CNN on a small dataset?** CNN, or a ViT pretrained with DINOv2/MAE. ViTs lack locality bias and overfit when trained from scratch on small data.
4. **How do you run a ViT at a higher resolution?** Keep the patch size, get more tokens, and interpolate the position embeddings (bicubic), then fine-tune briefly.
5. **How do DINO and MAE avoid collapse?** DINO uses teacher centering + sharpening with an EMA teacher. MAE can't collapse because it reconstructs real pixels.
6. **What does JEPA predict, and why?** Embeddings of masked regions, not pixels, so the model learns semantics instead of unpredictable texture.
7. **CLIP vs SigLIP loss?** CLIP: softmax over the whole batch, so it needs big batches and all-gathers. SigLIP: independent sigmoid per pair, so it is cheaper and works with small batches.
8. **Top-down vs one-stage pose for a crowded stadium camera?** One-stage (RTMO): constant latency regardless of person count.
9. **Why does ByteTrack keep low-confidence boxes?** Occluded objects get low scores; matching them to existing tracks keeps identities instead of fragmenting tracks.
10. **Camera-only BEV: what is the hard part?** Depth. Lifting 2-D features to 3-D needs a depth estimate (LSS) or learned attention to the right pixels (BEVFormer); errors grow with distance.
11. **mAP@0.5 is high but mAP@[.5:.95] is low. What does that mean?** Objects are found but boxes are loose. Improve localisation (box loss, resolution, label assignment).
12. **Your INT8 detector lost 5 mAP. What next?** Check the calibration data matches production, use per-channel weight quantisation, keep the head in FP16, then try QAT.

---

*Part of [aiml-interview-roadmap](../README.md). Content CC BY-SA 4.0. Corrections welcome via an issue or pull request.*
