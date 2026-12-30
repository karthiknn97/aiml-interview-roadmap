# Flashcards — 04 Computer Vision (automotive perception lens)
Answer out loud first, then check. Mark the ones you hesitate on in your gap log ([template](../templates/gap-log.md)).

**Q:** Conv layer output size formula, and the parameter count of a conv layer?
**A:** out = ⌊(W − K + 2P)/S⌋ + 1. Parameters = K·K·C_in·C_out + C_out (bias). For example, 3×3, 64→128 gives 73,856 parameters. FLOPs ≈ 2·K²·C_in·C_out·H_out·W_out.

**Q:** What is the receptive field and how do you grow it?
**A:** The input region that influences one output unit. It grows with depth, stride/pooling and dilated convolutions. Detection and segmentation need large receptive fields for context, which is why they use FPNs, dilated convolutions or attention.

**Q:** Why do CNNs work well on images (inductive biases)?
**A:** Locality (small kernels), weight sharing (translation equivariance) and hierarchical composition (edges → parts → objects). Pooling adds some translation invariance. These biases make CNNs data-efficient compared with ViTs.

**Q:** Key ideas of VGG, ResNet, Inception, MobileNet and EfficientNet.
**A:** VGG: stacks of 3×3 convolutions. ResNet: residual skip connections and bottleneck blocks. Inception: parallel multi-scale branches. MobileNet: depthwise-separable convolutions (8–9× fewer FLOPs) and inverted residuals. EfficientNet: compound scaling of depth, width and resolution, found via NAS.

**Q:** Depthwise-separable convolution — why is it efficient?
**A:** It splits a standard convolution into a depthwise K×K convolution per channel followed by a 1×1 pointwise convolution. The cost ratio is about 1/C_out + 1/K², roughly 8–9× cheaper for 3×3 kernels. It is the backbone of edge models like MobileNet and EfficientNet-Lite.

**Q:** Transfer learning strategy for a small custom dataset.
**A:** Start from ImageNet or foundation weights (DINOv2/CLIP). Replace the head and train the head first with the backbone frozen. Then unfreeze top blocks with a lower LR (discriminative LRs), use strong augmentation, and keep BatchNorm in eval mode if batches are tiny. The more similar the domain, the fewer layers you need to unfreeze.

**Q:** IoU — definition and use.
**A:** IoU = area(A∩B)/area(A∪B). It is used to match predictions to ground truth (TP if IoU ≥ threshold), in NMS, and in losses (GIoU/DIoU/CIoU, which add gradients even when boxes don't overlap).

**Q:** How does non-maximum suppression work, and what are its variants?
**A:** Sort boxes by score, keep the top box, and remove the remaining boxes with IoU > threshold against it; repeat. Variants: class-wise NMS, Soft-NMS (decays scores instead of removing boxes, which helps in crowds), and weighted NMS. DETR avoids NMS entirely through set prediction with Hungarian matching.

**Q:** One-stage vs two-stage detectors.
**A:** Two-stage detectors (Faster R-CNN) use a region proposal network, then RoIAlign plus a classification/regression head; they are more accurate on small objects but slower. One-stage detectors (YOLO, SSD, RetinaNet, FCOS) predict densely in a single pass and are faster, suiting real-time automotive use. RetinaNet's focal loss fixed the foreground/background imbalance.

**Q:** What is focal loss?
**A:** FL = −α(1−p_t)^γ log(p_t). It down-weights easy, well-classified examples (the abundant background) so training focuses on hard ones. γ ≈ 2 is typical. It is used in dense detectors and for imbalanced classification.

**Q:** How is mAP computed (VOC vs COCO)?
**A:** For each class, sort detections by score, match them to ground truth at an IoU threshold, build the precision–recall curve and compute the area under it (AP). Average AP over classes to get mAP. VOC uses IoU 0.5; COCO averages over IoU 0.50:0.05:0.95 and also reports AP_small, AP_medium and AP_large.

**Q:** Anchor-based vs anchor-free detection.
**A:** Anchor-based detectors (Faster R-CNN, YOLOv3–v5) predict offsets from predefined box priors, which need tuning per dataset. Anchor-free detectors (FCOS, CenterNet, YOLOX/v8+) predict centres or points plus distances to box edges directly. They are simpler and have fewer hyperparameters.

**Q:** What is a Feature Pyramid Network (FPN)?
**A:** A top-down pathway with lateral connections that fuses semantically strong deep features with high-resolution shallow features. It produces multi-scale feature maps so small objects are detected on fine levels and large ones on coarse levels. It is standard in detectors and segmenters.

**Q:** Semantic vs instance vs panoptic segmentation, with typical models.
**A:** Semantic segmentation labels every pixel with a class (U-Net, DeepLab with atrous convolutions + ASPP, SegFormer). Instance segmentation separates individual objects (Mask R-CNN). Panoptic segmentation combines both: "stuff" gets semantic labels and "things" get instances (Mask2Former). Metrics: mIoU, mask AP, PQ.

**Q:** Why does U-Net work well?
**A:** An encoder–decoder with skip connections that concatenate high-resolution encoder features into the decoder, recovering precise boundaries. It is data-efficient (originally medical imaging) and is also the backbone of many diffusion models.

**Q:** Vision Transformer (ViT) basics and the trade-offs against CNNs.
**A:** Split the image into 16×16 patches, apply a linear embedding, add position embeddings and a [CLS] token, then a transformer encoder. Global attention from layer 1 means weaker inductive bias, so it needs more data or pretraining (or DeiT-style distillation). Cost is O(N²) in the number of patches, which Swin addresses with windowed attention and hierarchy. It scales better with data and compute.

**Q:** What is CLIP and what can you do with it?
**A:** Contrastive pretraining of image and text encoders on about 400M pairs: matching pairs are pulled together, others pushed apart (InfoNCE). It enables zero-shot classification ("a photo of a {class}"), image–text retrieval and open-vocabulary detection (OWL-ViT, Grounding DINO), and serves as the vision encoder in VLMs.

**Q:** What is SAM (Segment Anything)?
**A:** A promptable segmentation foundation model: a ViT image encoder, a prompt encoder (points, boxes, masks, text via other models) and a lightweight mask decoder, trained on SA-1B (1B masks). It is great for auto-labelling and interactive annotation. SAM 2 extends it to video with memory.

**Q:** What are camera intrinsics and extrinsics, and how do you project a 3D point?
**A:** The intrinsics K hold focal lengths fx, fy, the principal point cx, cy and skew; distortion coefficients are separate. The extrinsics [R|t] map world to camera coordinates. Projection: s·[u, v, 1]ᵀ = K[R|t][X, Y, Z, 1]ᵀ. Calibrate with a checkerboard (OpenCV `calibrateCamera`) and undistort before geometric tasks.

**Q:** What is BEV perception and why is it popular in autonomous driving?
**A:** It lifts multi-camera (and lidar/radar) features into a top-down bird's-eye-view grid, using Lift-Splat-Shoot depth distributions or transformer queries (BEVFormer). BEV gives a unified, metric space for fusion, 3D detection, mapping and planning, and handles overlapping cameras naturally.

**Q:** Early vs late sensor fusion (camera, lidar, radar).
**A:** Early or raw fusion combines raw data or features (e.g. projecting lidar points onto the image, or BEV feature fusion), which is accurate but complex and needs precise calibration and time synchronization. Late fusion combines per-sensor detections or tracks, which is modular and robust to a sensor failure but loses information. Mid-level BEV feature fusion is the current mainstream.

**Q:** How does multi-object tracking by detection work (SORT/DeepSORT/ByteTrack)?
**A:** Detect objects in each frame. Predict each track's state with a Kalman filter (constant-velocity model). Associate detections to tracks with the Hungarian algorithm on an IoU and/or appearance-embedding cost. Manage track birth and death. ByteTrack also associates low-score detections to recover occluded objects. Metrics: MOTA, IDF1, HOTA.

**Q:** Monocular 3D object detection — why is it hard?
**A:** Depth is ambiguous from a single image (scale ambiguity). Models regress depth, dimensions and yaw using priors (object size, ground plane), or predict depth distributions. Errors grow with distance, so lidar or stereo, or multi-frame and multi-camera BEV methods, give better depth.

**Q:** How do you deploy a vision model to an automotive or edge ECU?
**A:** Export to ONNX, then compile with TensorRT (or the vendor SDK: Qualcomm SNPE/QNN, TI TIDL, NVIDIA DriveWorks). Quantize to INT8 with calibration data, or use QAT for accuracy. Fuse ops and prune channels, and run the latency budget at fixed resolution. Validate accuracy parity against fp32. Consider determinism, functional safety (ISO 26262 / SOTIF) and fallback logic.

**Q:** Which augmentations suit driving perception?
**A:** Photometric (brightness, contrast, blur, noise, weather simulation like rain, fog and glare), geometric (scale, crop, horizontal flip only if label semantics allow — careful with traffic rules and signs), mosaic and mixup, copy-paste of rare objects, and simulation or synthetic data for corner cases. Avoid augmentations that break camera geometry when 3D labels depend on it.

**Q:** How do you handle long-tail and corner cases in perception (the "data engine")?
**A:** Use fleet triggers and shadow mode to mine hard or uncertain samples, active learning (uncertainty, disagreement, novelty), auto-labelling with large offline models plus human QA, scenario-based evaluation slices (night, rain, occlusion, rare classes), and synthetic data. Retrain and evaluate per slice, not only on global mAP.
