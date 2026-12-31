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
| Large papers (linked only, >30 MB) | [DINO](https://arxiv.org/abs/2104.14294) · [DiT](https://arxiv.org/abs/2212.09748) · [SAM 3](https://arxiv.org/abs/2511.16719) · [Depth Anything V2](https://arxiv.org/abs/2406.09414) | Too large to keep a copy | As needed |

## 3D multi-view geometry

Courses, books and tools for camera geometry, SfM, bundle adjustment and SLAM. The key papers are linked in the [cheatsheet library](cheatsheet-library.md#3d-multi-view-geometry-classic-papers); the [modern CV cheatsheet](../guides/modern-computer-vision.md#10-3d-video-and-driving) summarises them. Verified reachable in Dec 2026.

| Topic | Reference | Why it's here | Use on |
|---|---|---|---|
| Textbook (free) | [Szeliski: Computer Vision, 2nd ed.](https://szeliski.org/Book/) | Free PDF; chapters 2, 7–13 cover image formation, calibration, SfM, stereo and 3D reconstruction | W2 D13 |
| The MVG bible | [Hartley & Zisserman: Multiple View Geometry](https://www.robots.ox.ac.uk/~vgg/hzbook/) | Book page; two free sample chapters are in the library | As needed |
| State estimation | [Barfoot: State Estimation for Robotics (free PDF)](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf) | SO(3)/SE(3), Gauss-Newton on manifolds, filtering vs batch estimation | Optional |
| Video lectures | [Cyrill Stachniss (photogrammetry, SLAM)](https://www.youtube.com/@CyrillStachniss) | Short whiteboard lectures on camera models, DLT, epipolar geometry, BA and SLAM | W2 D13 |
| Course | [CMU 16-822: Geometry-based Methods in Vision](https://geometric3d.github.io/) | Slides and assignments: projective geometry to SfM and learned 3D | Optional |
| Course | [First Principles of Computer Vision (Shree Nayar)](https://fpcv.cs.columbia.edu/) | Visual, short lectures on image formation, calibration, stereo and SfM | W2 D13 |
| Calibration in code | [OpenCV: camera calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) · [epipolar geometry](https://docs.opencv.org/4.x/da/de9/tutorial_py_epipolar_geometry.html) · [calib3d API](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) | Zhang calibration, F/E matrices, solvePnP, recoverPose, triangulation | W2 D13 |
| Bundle adjustment | [SciPy cookbook: large-scale BA](https://scipy-cookbook.readthedocs.io/items/bundle_adjustment.html) | BA on the BAL dataset with sparse Jacobians, in about 100 lines | Optional |
| SfM in practice | [COLMAP tutorial](https://colmap.github.io/tutorial.html) · [GLOMAP](https://github.com/colmap/glomap) | Incremental vs global SfM pipelines, and how to run them | Optional |
| Registration | [Open3D: ICP registration](https://www.open3d.org/docs/release/tutorial/pipelines/icp_registration.html) | Point-to-point vs point-to-plane ICP, with code | Optional |
| Factor graphs | [GTSAM: factor graphs and SLAM](https://gtsam.org/tutorials/intro.html) | Pose graphs and smoothing in one tutorial | Optional |
| Differentiable geometry | [Kornia geometry](https://kornia.readthedocs.io/en/latest/geometry.html) | PyTorch versions of the camera, epipolar and homography operations | Optional |
| Feed-forward 3D | [VGGT repo](https://github.com/facebookresearch/vggt) | Cameras, depth and point maps from images in one forward pass | Optional |

## Human-centric computer vision

**W2 D13 or extended CV review.** Start with the first sheet in each row. Draw the pipeline from memory, solve its interview drill, then use the linked papers to compare alternatives.

| Track | Study in order | Interview check |
|---|---|---|
| Body | [2D pose and OKS](../guides/05-Computer-Vision/08-Body/01-2D-Pose/README.md) · [3D pose and mesh](../guides/05-Computer-Vision/08-Body/02-3D-Pose-Mesh/README.md) · [tracking and actions](../guides/05-Computer-Vision/08-Body/03-Tracking-Actions/README.md) | Why can better aligned joint error coexist with worse motion? |
| Hands | [Landmarks](../guides/05-Computer-Vision/09-Hands/01-Landmarks-Tracking/README.md) · [mesh and contact](../guides/05-Computer-Vision/09-Hands/02-Mesh-Object-Interaction/README.md) · [gestures](../guides/05-Computer-Vision/09-Hands/03-Gesture-Recognition/README.md) | How would you count a pinch once, even when hands cross? |
| Face | [Detection and alignment](../guides/05-Computer-Vision/10-Face/01-Detection-Alignment/README.md) · [recognition](../guides/05-Computer-Vision/10-Face/02-Recognition-Evaluation/README.md) · [liveness and forensics](../guides/05-Computer-Vision/10-Face/03-Liveness-Deepfake-Evaluation/README.md) · [3D landmarks and expression](../guides/05-Computer-Vision/10-Face/04-Landmarks-3D-Expression/README.md) | Which performance drops come from the crop rather than the embedding? |
| Head and eyes | [Head pose](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/01-Head-Pose/README.md) · [gaze and eye state](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/02-Gaze-Eye-State/README.md) · [driver monitoring](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/03-Driver-Monitoring/README.md) | How do you measure missed events and nuisance alerts under occlusion? |

### Camera-based drowsiness detection

**[Start the six-session track](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/04-Camera-Drowsiness/README.md)** after head pose and eye state. Short on time? Try the [PERCLOS example](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/04-Camera-Drowsiness/02-Blinks-PERCLOS/README.md), [warning evaluation](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/04-Camera-Drowsiness/05-Validation/README.md) and [mock interview with Python replay](../guides/05-Computer-Vision/11-Head-Gaze-Driver-Monitoring/04-Camera-Drowsiness/06-Interview-Lab/README.md).

## LLM and agentic AI deep dive

Official guides, specs and explainers for LLM internals, RAG, agents, orchestration, harnesses, memory, evals and security. The matching cheatsheets and papers are linked in the cheatsheet library ([06 NLP and LLMs](cheatsheet-library.md#06-nlp-and-llms), [12 Agentic AI](cheatsheet-library.md#12-agentic-ai)); the [LLMs and agents cheatsheet](../guides/llms-and-agents.md) summarises them. Verified reachable in Dec 2026.

| Topic | Reference | Why it's here | Use on |
|---|---|---|---|
| Transformer | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Attention, multi-head and encoder-decoder flow, step by step in pictures | D15 |
| Decoder-only LLMs | [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) | Masked self-attention and token-by-token generation | D15 |
| Transformer, interactive | [LLM visualisation (bbycroft)](https://bbycroft.net/llm) | 3D walk-through of every matrix multiply in a small GPT | D15 |
| Transformer variants | [Lil'Log: the transformer family v2](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) | Positional encodings, efficient attention, long context in one survey | D15 |
| Inference math | [Transformer inference arithmetic](https://kipp.ly/p/transformer-inference-arithmetic) | KV-cache size, FLOPs, memory- vs compute-bound: the numbers interviewers ask for | D15, D24 |
| Decoding | [Hugging Face: how to generate](https://huggingface.co/blog/how-to-generate) | Greedy, beam, top-k, top-p and temperature compared | D16 |
| Mixture of experts | [Hugging Face: MoE explained](https://huggingface.co/blog/moe) | Routing, load balancing, capacity factor, Mixtral | D16 |
| Mixture of experts, visual | [A visual guide to MoE](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts) | 50+ diagrams of routers and expert layers | D16 |
| Prompting | [Prompt Engineering Guide](https://www.promptingguide.ai/) | Every prompting technique with examples (CoT, self-consistency, ReAct) | D17 |
| Function calling | [OpenAI: function calling](https://developers.openai.com/api/docs/guides/function-calling) | Tool schemas, parallel calls, strict structured output | D17 |
| Quantization | [A visual guide to quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) | FP16/INT8/INT4, GPTQ, AWQ, GGUF in pictures | D19 |
| Serving | [vLLM and PagedAttention](https://vllm.ai/blog/2023-06-20-vllm) | Why paging the KV cache gives large throughput gains | D20, D24 |
| Hybrid retrieval | [Weaviate: hybrid search explained](https://weaviate.io/blog/hybrid-search-explained) | BM25 + dense fusion (RRF) with diagrams | D18 |
| Contextual retrieval | [Anthropic: contextual retrieval](https://www.anthropic.com/research/contextual-retrieval) | Chunk context, hybrid search and reranking with measured gains | D18 |
| GraphRAG | [Microsoft Research: GraphRAG](https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/) | When a knowledge graph beats plain vector RAG | D18 |
| LLM system patterns | [Eugene Yan: patterns for LLM systems](https://eugeneyan.com/writing/llm-patterns/) | Evals, RAG, fine-tuning, caching, guardrails, feedback: the system-design vocabulary | D20, D24 |
| Agent design | [Anthropic: building effective agents](https://www.anthropic.com/research/building-effective-agents) | Workflows vs agents; prompt chaining, routing, orchestrator-workers, evaluator-optimizer | D20 |
| Agent overview | [Lil'Log: LLM-powered autonomous agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Planning, memory and tool use: the classic map of the field | D20 |
| Agent overview | [Chip Huyen: agents](https://huyenchip.com/2025/01/07/agents.html) | Tools, planning, failure modes and evaluation of agents | D20 |
| Agents, visual | [A visual guide to LLM agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents) | Memory, tools, ReAct, reflection and multi-agent drawn out | D20 |
| Agent whitepaper | [Google: agents whitepaper (Kaggle)](https://www.kaggle.com/whitepaper-agents) | Models, tools and orchestration layer; extensions vs functions vs data stores | D20 |
| Agent course | [Hugging Face agents course](https://huggingface.co/learn/agents-course/unit0/introduction) | Free hands-on course: smolagents, LangGraph, LlamaIndex | D20 |
| Agent course | [Microsoft: AI agents for beginners](https://github.com/microsoft/ai-agents-for-beginners) | Lessons on design patterns, tool use, agentic RAG, multi-agent | D20 |
| Agent code | [GenAI agents (NirDiamant)](https://github.com/NirDiamant/GenAI_Agents) | Runnable notebooks for dozens of agent patterns | D20 |
| Tool design | [Anthropic: writing tools for agents](https://www.anthropic.com/research/writing-tools-for-agents) | How to name, scope and evaluate tools so agents use them well | D20 |
| Context engineering | [Anthropic: effective context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) | Compaction, note-taking, sub-agents and just-in-time retrieval | D20 |
| Context engineering | [Manus: lessons from building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) | KV-cache hit rate, masking tools, file system as memory | D20 |
| Harness | [Anthropic: harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents) | Initialiser and coding agents, progress files, incremental work across context windows | D20 |
| Harness and sandboxing | [Anthropic: Claude Code sandboxing](https://www.anthropic.com/research/claude-code-sandboxing) | File-system and network isolation for agents that run code | D20 |
| Production agents | [12-factor agents](https://github.com/humanlayer/12-factor-agents) | Own your prompts, context window and control flow; small focused agents | D20, D24 |
| Multi-agent | [Anthropic: multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system) | Orchestrator-worker design, token cost and evaluation lessons | D20 |
| Multi-agent, counterpoint | [Cognition: don't build multi-agents](https://cognition.com/blog/dont-build-multi-agents) | Why shared context beats parallel sub-agents for many tasks | D20 |
| MCP | [Model Context Protocol: architecture](https://modelcontextprotocol.io/docs/learn/architecture) | Hosts, clients, servers; tools, resources and prompts | D20 |
| A2A | [Agent2Agent protocol: key concepts](https://a2a-protocol.org/latest/topics/key-concepts/) | Agent cards, tasks and messages between agents; how it complements MCP | D20 |
| Orchestration framework | [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) | Stateful graphs, checkpointing, durable execution | D20 |
| Human in the loop | [LangGraph: interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) | Pausing for approval and resuming a graph | D20 |
| Memory | [LangChain: memory concepts](https://docs.langchain.com/oss/python/concepts/memory) | Short- vs long-term; semantic, episodic and procedural memory | D20 |
| Memory | [LangMem](https://langchain-ai.github.io/langmem/) | Extracting, consolidating and searching long-term memories | D20 |
| Memory | [Mem0 docs](https://docs.mem0.ai/introduction) | Production memory layer: add, search, update, graph memory | D20 |
| Agent SDKs | [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | Agents, handoffs, guardrails and tracing primitives | D20 |
| Agent SDKs | [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) | The Claude Code harness as a library: tools, permissions, sub-agents | D20 |
| Multi-agent frameworks | [CrewAI docs](https://docs.crewai.com/) | Role-based crews and flows | D20 |
| Multi-agent frameworks | [AutoGen](https://microsoft.github.io/autogen/stable/) | Conversational multi-agent patterns from Microsoft | D20 |
| Evals | [Hamel Husain: LLM evals FAQ](https://hamel.dev/blog/posts/evals-faq/) | Error analysis first, binary judges, how many examples you need | D20, D24 |
| Eval metrics | [DeepEval metrics](https://deepeval.com/docs/metrics-introduction) | Faithfulness, answer relevancy, G-Eval, agent task completion | D20 |
| Agent benchmark | [SWE-bench](https://www.swebench.com/) | The standard coding-agent leaderboard and its variants | D20 |
| Observability | [LangSmith observability](https://docs.langchain.com/langsmith/observability) | Tracing, datasets and online evals | D23 |
| Observability | [Langfuse docs](https://langfuse.com/docs) | Open-source tracing, prompt management and evals | D23 |
| Observability | [Arize Phoenix](https://arize.com/docs/phoenix) | Open-source tracing and evals built on OpenTelemetry | D23 |
| Prompt injection | [OWASP: LLM prompt injection prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) | Direct and indirect injection with concrete defences | D20, D24 |
| Prompt injection | [Anthropic: prompt injection defences](https://www.anthropic.com/research/prompt-injection-defenses) | How browser and computer-use agents are hardened | D20 |
| Agent security | [OWASP: AI agent security cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html) | Least privilege for tools, memory poisoning, human approval | D20, D24 |
| RAG security | [OWASP: RAG security cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html) | Access control on retrieval, poisoning, data leakage | D24 |
| Model ops security | [OWASP: secure AI model ops](https://cheatsheetseries.owasp.org/cheatsheets/Secure_AI_Model_Ops_Cheat_Sheet.html) | Supply chain, model storage and deployment controls | D23 |
