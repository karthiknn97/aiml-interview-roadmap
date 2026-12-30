# Online references

These are high-value pages that are web-only or whose terms don't allow copying. Read them online. Each was verified reachable in Dec 2026.

| Topic | Reference | Why it's here | Use on |
|---|---|---|---|
| GPU memory / transformer math | [Transformer Math (vibeengines)](https://vibeengines.com/cheatsheet/transformer-math) | KV-cache size, training memory, FLOPs and latency estimates in one page (figures are approximations) | W3–W4 LLM serving / system design |
| LLM security | [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/top-10-for-llm-applications-2026/) | Current risk taxonomy. The PDF on that page is still the 2025 edition, so use the HTML list. | W3 guardrails, W4 design |
| Complexity | [Big-O Cheat Sheet](https://www.bigocheatsheet.com/) | Data-structure operations and sorting complexity on one screen | DSA warm-ups |
| Python for coding interviews | [Python Interview Cheat Sheet (spacecomplexity.ai)](https://spacecomplexity.ai/blog/python-interview-cheat-sheet) | `deque`, `Counter`, `heapq`, `bisect`, `lru_cache` idioms and pitfalls | DSA days |
| Experimentation | [A/B Testing Cheat Sheet (skillveris)](https://www.skillveris.com/cheat-sheets/data-science/a-b-testing) | Power, SRM, peeking, CUPED and guardrail metrics. Use it for concepts; validate any statistical code yourself. | W1 statistics, product-sense questions |
| NumPy | [NumPy broadcasting rules (official)](https://numpy.org/doc/stable/user/basics.broadcasting.html) | Authoritative shape rules plus memory pitfalls | W1 notebook |
| Containers | [Docker CLI Cheat Sheet (official)](https://www.docker.com/resources/cli-cheat-sheet/) | Official command refresher. The PDF link returns 404, so use the page. | W4 MLOps |
| Tracking | [Object tracking lab: SORT, Kalman + Hungarian (PUT)](https://put-jug.github.io/lab-roboticsI/08%20-%20Object%20tracking.html) | Concise SORT pipeline with an IoU cost matrix | W2 perception |
| Augmentation | [Albumentations: bounding-box augmentation](https://albumentations.ai/docs/3-basic-usage/bounding-boxes-augmentations/) | Box formats, synchronized transforms and silent annotation bugs | W2 detection |
| RL | [Spinning Up: PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · [SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html) | Clipped objective, entropy-regularized Bellman equations and pseudocode (MIT) | RL questions |
| MLflow (current API) | [MLflow model registry: aliases & tags](https://mlflow.org/docs/latest/ml/model-registry/workflow/) | Replaces the deprecated "stages" API used in older cheat sheets | W4 MLOps |

## Computer vision deep dive

Explainers for modern CV (detection, DETR, RTM, SAM, ViTs, DINO, JEPA, VLMs, 3D and deployment). The matching papers are linked in the [cheatsheet library](cheatsheet-library.md#05-computer-vision); the [modern CV cheatsheet](../guides/modern-computer-vision.md) summarises them. Verified reachable in Dec 2026.

| Topic | Reference | Why it's here | Use on |
|---|---|---|---|
| CNN basics | [CS231n: Convolutional networks](https://cs231n.github.io/convolutional-networks/) | Convolution, pooling, receptive fields and output-size math | W2 D10 |
| Backbones | [Recent CNN architectures (IIT Hyderabad DL4CV)](https://dl4cv-nptel.github.io/2026/notebooks/Week%205/W05_L2_Recent_CNN_Architectures.html) | ResNet, EfficientNet and ConvNeXt side by side, with runnable blocks | W2 D10 |
| Classical features | [Lil'Log: gradients, HOG, selective search](https://lilianweng.github.io/posts/2017-10-29-object-recognition-part-1/) | Image gradients and HOG explained visually | W2 D10 |
| Augmentation | [d2l.ai: image augmentation](https://d2l.ai/chapter_computer-vision/image-augmentation.html) | Crops, flips and colour jitter with pictures (CC BY-SA) | W2 D9 |
| Two-stage detection | [Lil'Log: R-CNN family](https://lilianweng.github.io/posts/2017-12-31-object-recognition-part-3/) | R-CNN to Mask R-CNN, NMS and RoIAlign | W2 D11 |
| One-stage detection | [Lil'Log: fast detection models](https://lilianweng.github.io/posts/2018-12-27-object-recognition-part-4/) | YOLO, SSD, RetinaNet, focal loss and FPN | W2 D11 |
| YOLO evolution | [YOLOv1 → YOLO11 timeline](https://rilov.github.io/handbook/topics/computer-vision-yolo11-demo/) | What changed per version, including anchor-free heads | W2 D11 |
| Detection metrics | [Roboflow: mAP explained](https://blog.roboflow.com/mean-average-precision/) | Precision-recall, IoU thresholds, AP vs mAP | W2 D11 |
| Segmentation metrics | [IoU, Dice, mIoU formulas](https://alexkhrystoforov.github.io/ds-cheatsheet/pages/metrics/segmentation-metrics.html) | All segmentation metrics on one page | W2 D12 |
| DETR | [Understanding DETR](https://lucas-oma.github.io/post/detr/) | Object queries, bipartite (Hungarian) matching, set loss | W2 D11 |
| Deformable DETR | [Hugging Face: Deformable DETR](https://huggingface.co/docs/transformers/v4.41.2/en/model_doc/deformable_detr) | Sparse deformable attention and why it converges faster | W2 D11 |
| DINO (detector) | [IDEA-Research DINO repo](https://github.com/IDEA-Research/DINO) | Contrastive denoising and mixed query selection, official diagram | W2 D11 |
| Co-DETR | [Sense-X Co-DETR repo](https://github.com/Sense-X/Co-DETR) | One-to-many auxiliary heads that speed up DETR training | W2 D11 |
| RT-DETR | [Roboflow: train RT-DETR](https://blog.roboflow.com/train-rt-detr-custom-dataset-transformers/) | Real-time DETR in practice with Hugging Face | W2 D11 |
| Open-vocabulary detection | [Hugging Face: Grounding DINO](https://huggingface.co/docs/transformers/en/model_doc/grounding-dino) · [zero-shot detection guide](https://huggingface.co/docs/transformers/tasks/zero_shot_object_detection) | Text-prompted detection, with code | W2 D12 |
| RTMDet | [MMDetection RTMDet README](https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/README.md) | Architecture diagram and speed/accuracy tables | W2 D11 |
| RTMPose / RTMW | [MMPose RTMPose README](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md) | SimCC heads, top-down pose, whole-body and deployment numbers | W2 D13 |
| RTMO | [MMPose RTMO README](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmo/README.md) | One-stage multi-person pose in one short page | W2 D13 |
| Semantic segmentation | [Quick intro to semantic segmentation](https://kharshit.github.io/blog/2019/08/09/quick-intro-to-semantic-segmentation) | FCN, U-Net, DeepLab and atrous convolution, illustrated | W2 D12 |
| Universal segmentation | [Hugging Face: Mask2Former](https://huggingface.co/blog/mask2former) | Semantic vs instance vs panoptic with one model | W2 D12 |
| SAM family | [Roboflow: SAM, SAM 2, SAM 3](https://blog.roboflow.com/segment-anything/) | Promptable segmentation, video memory, text concepts | W2 D12 |
| ViT | [LabML annotated ViT](https://nn.labml.ai/transformers/vit/index.html) | Patch embedding, CLS token and position embedding next to the code (MIT) | W2 D12 |
| DeiT / Swin | [Hugging Face: DeiT](https://huggingface.co/docs/transformers/model_doc/deit) · [Swin](https://huggingface.co/docs/transformers/en/model_doc/swin) | Distillation token; shifted-window hierarchical attention | W2 D12 |
| Self-supervised learning | [Lil'Log: self-supervised learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) · [contrastive learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) | Pretext tasks, SimCLR, MoCo, BYOL, SwAV and collapse | W2 D12 |
| DINOv2 / DINOv3 | [Meta: DINOv2](https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/) · [Meta: DINOv3](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | Frozen general features, Gram anchoring, dense features | W2 D12 |
| JEPA | [LeCun's world models explained](https://yassinealouini.github.io/blog/posts/lecun-world-models.html) · [Meta: V-JEPA 2](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | Predict in embedding space, not pixels; world models and planning | W3 D21 |
| CLIP / SigLIP | [Hugging Face: SigLIP 2](https://huggingface.co/blog/siglip2) | Sigmoid vs softmax contrastive loss, multilingual encoders | W3 D21 |
| VLMs | [Hugging Face: VLMs explained](https://huggingface.co/blog/vlms) · [VLM design choices](https://huggingface.co/blog/gigant/vlm-design) | LLaVA projector vs BLIP-2 Q-Former vs Flamingo resampler | W3 D21 |
| VLM models | [BLIP-2](https://huggingface.co/blog/blip-2) · [PaliGemma](https://huggingface.co/blog/paligemma) · [Qwen2-VL](https://qwenlm.github.io/blog/qwen2-vl/) | Concrete architectures: Q-Former, SigLIP+Gemma, dynamic resolution and M-RoPE | W3 D21 |
| Diffusion | [Lil'Log: diffusion models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) | Forward/reverse process, guidance, latent diffusion | W3 D21 |
| Depth | [Hugging Face: metric vs relative depth](https://huggingface.co/blog/Isayoften/monocular-depth-estimation-guide) · [Roboflow: depth models](https://blog.roboflow.com/depth-estimation-models/) | Scale ambiguity, MiDaS, Depth Anything V1/V2, metrics | W2 D13 |
| SLAM | [Think Autonomous: visual SLAM](https://www.thinkautonomous.ai/blog/visual-slam/) | Features, odometry, mapping and loop closure in pictures | W2 D13 |
| 3D Gaussian splatting | [3DGS explained](https://www.itamarweiss.com/blog/gaussian-splatting/) | NeRF vs explicit Gaussians, illustrated | Optional |
| BEV perception | [Awesome BEV perception](https://github.com/vasgaowei/BEV-Perception) | Papers, datasets, occupancy and fusion by category (MIT) | W2 D13 |
| Deployment | [TensorRT: ONNX quick start](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-onnx-deployment.html) · [best practices](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html) | Export, precision choice, profiling | W2 D13, W4 D23 |
| Quantization | [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | Static vs dynamic INT8, calibration and accuracy debugging | W4 D23 |
| Video pipelines | [NVIDIA DeepStream overview](https://docs.nvidia.com/deepstream/text/DS_Overview) | Multi-stream video analytics pipeline on Jetson/GPU | W4 D23 |
| Large papers (linked only, >30 MB) | [DINO](https://arxiv.org/abs/2104.14294) · [DiT](https://arxiv.org/abs/2212.09748) · [SAM 3](https://arxiv.org/abs/2511.16719) · [Depth Anything V2](https://arxiv.org/abs/2406.09414) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) | Too large to keep a copy | As needed |