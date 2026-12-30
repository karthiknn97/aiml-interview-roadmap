# Visual-First Guide: see it, then say it

Curated **visual / interactive** explanations for every topic in the [4-week roadmap](../roadmap/4-week-crash.md). Every link was checked on 2026-12-29.
The aim is speed: a 10-minute animation or a slider you can drag often replaces an hour of reading. You then **redraw the picture from memory**, because interviewers increasingly say *"draw it on the whiteboard."*

**Legend:** 🎬 video · 🕹️ interactive (drag/click) · 🖼️ illustrated article · 📘 free illustrated book · ⏱ ≈ time at 1.25–1.5× speed

---

## 1. The 15-minute visual protocol (replaces the cheatsheet skim on weekdays)

1. **See (≈8 min):** open the day's *Primary* visual from §2 before you read anything. Interactive pages: change one parameter and predict the result *before* you look.
2. **Sketch (≈4 min):** close the tab and draw the diagram on paper from memory (see the [must-draw list](#4-the-25-diagrams-you-must-be-able-to-draw)). Wherever you get stuck is your gap.
3. **Say (≈3 min):** explain the sketch out loud in 60 seconds, as if to an interviewer. Then go to the day's gems.

Then skim the cheatsheet for formulas only. The picture gives you the intuition; the cheatsheet gives you notation. *Optional* items are for weekends or commutes (most videos work as audio-plus-glances).

---

## 2. Day-by-day visual primer

| Day | Primary (do this one) | Optional / weekend deeper dive |
|---|---|---|
| **D1** | 🕹️ [Eigenvectors explained visually](https://setosa.io/ev/eigenvectors-and-eigenvalues/) + [PCA explained visually](https://setosa.io/ev/principal-component-analysis/) ⏱10m | 🎬 [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) (ch. 3, 6, 7, 14) · 📘 [Immersive Math](https://immersivemath.com/ila/index.html) |
| **D2** | 🕹️ [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/) (drag α and β) ⏱10m | 🖼️ [Ruder, Gradient-descent optimizers](https://www.ruder.io/optimizing-gradient-descent/) (animated saddle points) · 🖼️ [explained.ai Matrix Calculus](https://explained.ai/matrix-calculus/) · 🎬 [3B1B Gradient descent](https://www.3blue1brown.com/lessons/gradient-descent) |
| **D3** | 🖼️ [Colah, Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/) (entropy, cross-entropy, KL as areas) ⏱12m | 🎬 [3B1B Bayes theorem](https://www.3blue1brown.com/lessons/bayes-theorem) · 🕹️ [Seeing Theory, Distributions](https://seeing-theory.brown.edu/probability-distributions/index.html) · 🕹️ [Conditional probability](https://setosa.io/ev/conditional-probability/) |
| **D4** | 🕹️ [Seeing Theory, Frequentist inference](https://seeing-theory.brown.edu/frequentist-inference/index.html) (CIs, p-values) ⏱10m | 🕹️ [rpsychologist p-value](https://rpsychologist.com/pvalue/) / [Cohen's d & power](https://rpsychologist.com/cohend/) · 🎬 [3B1B CLT](https://www.3blue1brown.com/lessons/clt) · 🖼️ [Evan Miller, How Not to Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html) |
| **D5** | 🕹️ [MLU-Explain Logistic regression](https://mlu-explain.github.io/logistic-regression/) + [Decision tree](https://mlu-explain.github.io/decision-tree/) ⏱10m | 🖼️ [explained.ai, L1 vs L2 regularization](https://explained.ai/regularization/) (why L1 is sparse) · 🕹️ [MLU Linear regression](https://mlu-explain.github.io/linear-regression/) · 🎬 [StatQuest index](https://statquest.org/video-index/) (SVM, Naive Bayes) |
| **D6** | 🕹️ [MLU Bias-variance](https://mlu-explain.github.io/bias-variance/) + [Random forest](https://mlu-explain.github.io/random-forest/) ⏱10m | 🖼️ [explained.ai Gradient boosting](https://explained.ai/gradient-boosting/) · 🎬 StatQuest XGBoost series ([index](https://statquest.org/video-index/)) · 🕹️ [MLU Double descent](https://mlu-explain.github.io/double-descent/) |
| **D7** | 🕹️ [MLU ROC & AUC](https://mlu-explain.github.io/roc-auc/) + [Precision-recall](https://mlu-explain.github.io/precision-recall/) ⏱10m | 🕹️ [MLU Cross-validation](https://mlu-explain.github.io/cross-validation/) · 🖼️ [Google Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) · 🕹️ [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) (imbalance, embeddings) |
| **D8** | 🕹️ [TensorFlow Playground](https://playground.tensorflow.org/) (try depth, activation, L2; watch gradients die) ⏱10m | 🎬 [3B1B Neural networks ch. 1](https://www.youtube.com/watch?v=aircAruvnKk) + [Backpropagation](https://www.3blue1brown.com/lessons/backpropagation) · 🖼️ [Colah, Backprop on computational graphs](https://colah.github.io/posts/2015-08-Backprop/) · 🎬 [Karpathy micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) (2.5h, gold) |
| **D9** | 🖼️ [Karpathy, A Recipe for Training NNs](https://karpathy.github.io/2019/04/25/recipe/) ⏱12m | 🎬 [Karpathy makemore 3: Activations, gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) (activation/grad histograms) · 🕹️ [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (memory, mixed precision, ZeRO pictures) · 🖼️ [Loss landscape](https://losslandscape.com/) |
| **D10** | 🕹️ [CNN Explainer](https://poloclub.github.io/cnn-explainer/) ⏱10m | 🖼️ [Conv arithmetic GIFs](https://github.com/vdumoulin/conv_arithmetic) (stride, padding, dilation, transposed) · 🕹️ [Image kernels](https://setosa.io/ev/image-kernels/) · 🎬 [3B1B Convolutions](https://www.3blue1brown.com/lessons/convolutions) · 📘 [CS231n ConvNets](https://cs231n.github.io/convolutional-networks/) |
| **D11** | 🖼️ [LearnOpenCV, mAP explained](https://learnopencv.com/mean-average-precision-map-object-detection-model-evaluation-metric/) + [IoU](https://learnopencv.com/intersection-over-union-iou-in-object-detection-and-segmentation/) ⏱12m | 🖼️ Lilian Weng: [R-CNN family](https://lilianweng.github.io/posts/2017-12-31-object-recognition-part-3/) · [YOLO/SSD/RetinaNet](https://lilianweng.github.io/posts/2018-12-27-object-recognition-part-4/) · 🖼️ [Ultralytics metrics guide](https://docs.ultralytics.com/guides/yolo-performance-metrics/) |
| **D12** | 🖼️ [Jeremy Jordan, Semantic segmentation](https://www.jeremyjordan.me/semantic-segmentation/) (U-Net pictures) ⏱10m | 🕹️ [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer/) · 🖼️ [Illustrated Stable Diffusion](https://jalammar.github.io/illustrated-stable-diffusion/) · 🖼️ [HF CV course: ViT](https://huggingface.co/learn/computer-vision-course/unit3/vision-transformers/vision-transformers-for-image-classification) · 🖼️ [Evaluating segmentation](https://www.jeremyjordan.me/evaluating-image-segmentation-models/) |
| **D13** | 🖼️ [How a Kalman filter works, in pictures](https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/) ⏱12m | 🎬 [First Principles of CV (Nayar)](https://fpcv.cs.columbia.edu/) (camera model, calibration, stereo) · 🖼️ [Lift-Splat-Shoot](https://nv-tlabs.github.io/lift-splat-shoot/) (camera→BEV) · 🎬 [Tesla AI Day 2021](https://www.youtube.com/watch?v=j0z4FweCy4M) (vision section: HydraNet, BEV, data engine) · 🎬 [Cyrill Stachniss](https://www.youtube.com/@CyrillStachniss) (SLAM/sensor fusion) |
| **D14** | 🖼️ [Colah, Understanding LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) ⏱10m | 🖼️ [Alammar, Seq2seq with attention (animated)](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/) · 🖼️ [Distill, Attention & augmented RNNs](https://distill.pub/2016/augmented-rnns/) |
| **D15** | 🎬 [3B1B Attention, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc) ⏱(26m; 1.5× ≈ 17m) | 🕹️ [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (live GPT-2) · 🕹️ [bbycroft LLM 3D viz](https://bbycroft.net/llm) · 🕹️ [Tiktokenizer](https://tiktokenizer.vercel.app/) · 🖼️ [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) · 🖼️ [EleutherAI RoPE](https://blog.eleuther.ai/rotary-embeddings/) · 🎬 [Karpathy GPT tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) |
| **D16** | 🖼️ [Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) ⏱12m | 🖼️ [Visual guide to MoE](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts) · 🖼️ [HF, How to generate (decoding)](https://huggingface.co/blog/how-to-generate) · 🖼️ [Illustrated BERT](https://jalammar.github.io/illustrated-bert/) · 🎬 [3B1B, How LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8) |
| **D17** | 🎬 [Karpathy, Intro to LLMs](https://www.youtube.com/watch?v=zjkBMFhNj_g) (first 20 min, then commute) | 🖼️ [Prompting Guide](https://www.promptingguide.ai/) (CoT, self-consistency diagrams) · 🖼️ [Lilian Weng, Hallucination](https://lilianweng.github.io/posts/2024-07-07-hallucination/) · 🎬 [Karpathy, Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI) (3.5h; best "whole pipeline" picture) |
| **D18** | 🖼️ [Pinecone, HNSW](https://www.pinecone.io/learn/series/faiss/hnsw/) ⏱12m | 🖼️ [Pinecone, Product quantization](https://www.pinecone.io/learn/series/faiss/product-quantization/) · 🖼️ [Illustrated word2vec](https://jalammar.github.io/illustrated-word2vec/) · 🕹️ [Embedding Projector](https://projector.tensorflow.org/) · 🖼️ [Illustrated retrieval transformer](https://jalammar.github.io/illustrated-retrieval-transformer/) |
| **D19** | 🖼️ [Visual guide to quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) ⏱12m | 🖼️ [HF, Illustrating RLHF](https://huggingface.co/blog/rlhf) · 🖼️ [Raschka, LoRA](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html) · 🖼️ [Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1) · 🖼️ [Visual guide to reasoning LLMs](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-reasoning-llms) |
| **D20** | 🖼️ [Visual guide to LLM agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents) ⏱15m | 🖼️ [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (workflow diagrams) · 🖼️ [vLLM PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) (animated KV blocks) · 🖼️ [kipply, Inference arithmetic](https://kipp.ly/transformer-inference-arithmetic/) · 🖼️ [Chip Huyen, Agents](https://huyenchip.com/2025/01/07/agents.html) |
| **D21** | 🖼️ [Raschka, Understanding multimodal LLMs](https://magazine.sebastianraschka.com/p/understanding-multimodal-llms) ⏱15m | 🖼️ [HF, Vision-language models explained](https://huggingface.co/blog/vlms) · 🖼️ [OpenAI CLIP](https://openai.com/index/clip/) (contrastive pre-training figure) |
| **D22** | 🖼️ [Chip Huyen, ML systems design](https://huyenchip.com/machine-learning-systems-design/toc.html) (skim figures) ⏱10m | 🖼️ [Evidently, ML system design case studies](https://www.evidentlyai.com/ml-system-design) (pick 2 matching your target) · 📘 [Made With ML](https://madewithml.com/) |
| **D23** | 🖼️ [Evidently, Data drift explained](https://www.evidentlyai.com/ml-in-production/data-drift) ⏱10m | 🖼️ [Google Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) (rules 1–20) · 📘 Made With ML: monitoring and testing chapters |
| **D24** | Redraw: **RAG pipeline + ACL filter + eval loop** from memory, then compare with [Anthropic agents](https://www.anthropic.com/engineering/building-effective-agents) and [Pinecone HNSW](https://www.pinecone.io/learn/series/faiss/hnsw/) | 🖼️ Evidently case studies: filter for "RAG" / "LLM" |
| **D25** | 🎬 [Tesla AI Day 2021](https://www.youtube.com/watch?v=j0z4FweCy4M): data engine / auto-labelling part ⏱15m | 📘 [Harvard ML Systems book](https://harvard-edge.github.io/cs249r_book/) (efficient AI and on-device chapters) · 🖼️ [Visual guide to quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) (INT8 recap) |
| **D26** | 🕹️ [Red Blob Games, A* introduction](https://www.redblobgames.com/pathfinding/a-star/introduction.html) + 🕹️ [MLU Reinforcement learning](https://mlu-explain.github.io/reinforcement-learning/) ⏱12m | 📘 [HF Deep RL course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) (PPO unit) · 🖼️ [HF RLHF](https://huggingface.co/blog/rlhf) (connect PPO to RLHF) |
| **D27** | 🎬 [Karpathy, Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) (attention-coding part, ~30m) | 🕹️ [Python Tutor](https://pythontutor.com/) (step through your k-means/kNN code) · 🕹️ [VisuAlgo](https://visualgo.net/en) |
| **D28** | Redraw all **25 must-draw diagrams** (§4) in 20 min and mark the ones you couldn't | Rewatch only the items behind the ones you missed |

---

## 3. Library by topic (the best of each kind)

### Math for AI
| Resource | Type | Why it's a gem |
|---|---|---|
| [3Blue1Brown, Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) / [Calculus](https://www.3blue1brown.com/topics/calculus) / [Probability](https://www.3blue1brown.com/topics/probability) | 🎬 | Matrices as transformations and the determinant as area; the gold standard for intuition |
| [Setosa, Explained Visually](https://setosa.io/ev/) | 🕹️ | PCA, eigenvectors, Markov chains, conditional probability, image kernels; 5 minutes each |
| [Seeing Theory (Brown)](https://seeing-theory.brown.edu/) | 🕹️ | Probability → inference → regression, all draggable |
| [Immersive Math](https://immersivemath.com/ila/index.html) | 📘🕹️ | A full linear algebra book with interactive figures |
| [Colah, Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/) | 🖼️ | The best picture of entropy, cross-entropy and KL; explains why cross-entropy is the loss |
| [Distill, Momentum](https://distill.pub/2017/momentum/) · [Gaussian processes](https://distill.pub/2019/visual-exploration-gaussian-processes/) | 🕹️ | Optimization and GPs you can play with |
| [rpsychologist visualizations](https://rpsychologist.com/viz) | 🕹️ | p-values, power, effect size, MLE, all draggable |
| [explained.ai](https://explained.ai/matrix-calculus/) | 🖼️ | Matrix calculus written for deep learning |
| [MML book](https://mml-book.github.io/) · [BetterExplained](https://betterexplained.com/) | 📘🖼️ | Reference + "aha" explanations |

### Classical ML
| Resource | Type | Why it's a gem |
|---|---|---|
| [MLU-Explain (Amazon)](https://mlu-explain.github.io/) | 🕹️ | Scrollytelling for bias-variance, ROC, PR, trees, RF, CV, double descent, LR/logreg, RL |
| [StatQuest](https://statquest.org/video-index/) ([YouTube](https://www.youtube.com/@statquest)) | 🎬 | Short, step-by-step: XGBoost math, SVM kernels, PCA, regularization, ROC |
| [explained.ai Gradient boosting](https://explained.ai/gradient-boosting/) / [Regularization](https://explained.ai/regularization/) | 🖼️ | The clearest "fit the residuals" and "why L1 is sparse" pictures |
| [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) | 🕹️🎬 | Refreshed course with interactive exercises |
| [Distill, How to use t-SNE effectively](https://distill.pub/2016/misread-tsne/) · [Understanding UMAP](https://pair-code.github.io/understanding-umap/) | 🕹️ | A classic trap question ("cluster sizes mean nothing in t-SNE") |

### Deep learning
| Resource | Type | Why it's a gem |
|---|---|---|
| [3B1B Neural Networks series](https://www.3blue1brown.com/topics/neural-networks) | 🎬 | From the perceptron to GPT in 8 videos |
| [TensorFlow Playground](https://playground.tensorflow.org/) | 🕹️ | Build intuition for depth, width, activations and regularization in your browser |
| [Karpathy, Zero to Hero](https://karpathy.ai/zero-to-hero.html) | 🎬💻 | micrograd → makemore → GPT → tokenizer → GPT-2 reproduction. Best hands-on course |
| [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) | 📘 | Free 2023 book with exceptionally clear figures, plus notebooks |
| [Dive into Deep Learning](https://d2l.ai/) | 📘💻 | Runnable code for every concept |
| [Loss Landscape](https://losslandscape.com/) · [Distill, Feature visualization](https://distill.pub/2017/feature-visualization/) · [Circuits](https://distill.pub/2020/circuits/zoom-in/) | 🖼️ | What networks optimize and what they learn |
| [Ultra-Scale Playbook (HF)](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | 🕹️📘 | Data, tensor, pipeline parallelism and ZeRO with memory diagrams |

### Computer vision & automotive perception
| Resource | Type | Why it's a gem |
|---|---|---|
| [CNN Explainer](https://poloclub.github.io/cnn-explainer/) | 🕹️ | Click any neuron to see its exact convolution |
| [conv_arithmetic](https://github.com/vdumoulin/conv_arithmetic) | 🖼️ | The GIFs everyone copies; settles transposed-conv questions |
| [CS231n notes](https://cs231n.github.io/) | 📘 | Still the best CNN fundamentals |
| [Lilian Weng, Object detection series](https://lilianweng.github.io/posts/2017-12-31-object-recognition-part-3/) | 🖼️ | One-page diagrams of the R-CNN family, YOLO, SSD and RetinaNet |
| [Jeremy Jordan, Segmentation](https://www.jeremyjordan.me/semantic-segmentation/) | 🖼️ | U-Net, dilated convs and metrics, clearly drawn |
| [HF Computer Vision course](https://huggingface.co/learn/computer-vision-course/unit0/welcome/welcome) | 📘💻 | ViT, CLIP, detection, 3D vision, multimodal |
| [First Principles of Computer Vision (Columbia)](https://fpcv.cs.columbia.edu/) | 🎬 | Camera model, calibration, stereo, optical flow; short animated lectures |
| [Kalman filter in pictures](https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/) | 🖼️ | The best explanation of predict and update as Gaussians |
| [Lift-Splat-Shoot](https://nv-tlabs.github.io/lift-splat-shoot/) · [Tesla AI Day 2021](https://www.youtube.com/watch?v=j0z4FweCy4M) | 🖼️🎬 | Camera→BEV and a real automotive data engine |
| [Cyrill Stachniss](https://www.youtube.com/@CyrillStachniss) | 🎬 | Sensor fusion, SLAM, photogrammetry; 5-minute explainers + full lectures |
| [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer/) · [GAN Lab](https://poloclub.github.io/ganlab/) | 🕹️ | Generative models you can watch step by step |

### NLP & LLMs
| Resource | Type | Why it's a gem |
|---|---|---|
| [Jay Alammar, Illustrated series](https://jalammar.github.io/illustrated-transformer/) | 🖼️ | Transformer, GPT-2, BERT, word2vec, Stable Diffusion, retrieval: *the* canonical diagrams |
| [3B1B, Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M) → [Attention](https://www.youtube.com/watch?v=eMlx5fFNoYc) → [Facts/MLP](https://www.youtube.com/watch?v=9-Jl0dxWQs8) | 🎬 | Embeddings as directions, QKV geometry |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | 🕹️ | Type a prompt and watch live GPT-2 attention, temperature and top-k |
| [bbycroft LLM Visualization](https://bbycroft.net/llm) | 🕹️ | A 3D walk through every matrix multiply of a GPT |
| [Tiktokenizer](https://tiktokenizer.vercel.app/) | 🕹️ | See BPE tokens and why LLMs miscount letters |
| [Maarten Grootendorst, Visual guides](https://newsletter.maartengrootendorst.com/) | 🖼️ | Quantization, MoE, Mamba/SSM, agents, reasoning LLMs; hundreds of custom figures |
| [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) · [Raschka self-attention from scratch](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html) | 💻 | Bridge from picture to code (D27) |
| [kipply, Inference arithmetic](https://kipp.ly/transformer-inference-arithmetic/) · [How to Scale Your Model (Google DeepMind)](https://jax-ml.github.io/scaling-book/) | 🖼️📘 | Roofline, KV cache, FLOPs: the back-of-envelope interview math |
| [HF LLM course](https://huggingface.co/learn/llm-course/chapter1/1) · [Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1) · [HF RLHF](https://huggingface.co/blog/rlhf) | 📘🖼️ | Training pipeline from pre-training to RL |
| [Umar Jamil](https://www.youtube.com/@umarjamilai) · [AI Coffee Break](https://www.youtube.com/@AICoffeeBreak) · [Serrano.Academy](https://www.youtube.com/@SerranoAcademy) · [Welch Labs](https://www.youtube.com/@WelchLabs) | 🎬 | Paper-to-code walkthroughs (LLaMA, LoRA, diffusion) · 10-minute paper explainers · gentle visuals · cinematic history and intuition |

### RAG, agents & serving
| Resource | Type | Why it's a gem |
|---|---|---|
| [Pinecone Learn: HNSW](https://www.pinecone.io/learn/series/faiss/hnsw/), [PQ](https://www.pinecone.io/learn/series/faiss/product-quantization/) | 🖼️ | ANN index internals with animations |
| [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | 🖼️ | Six workflow/agent patterns as diagrams; widely referenced in interviews |
| [Visual guide to LLM agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents) · [Lilian Weng, Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) · [Chip Huyen, Agents](https://huyenchip.com/2025/01/07/agents.html) | 🖼️ | Planning, memory, tools, failure modes |
| [vLLM PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) | 🖼️ | The animated KV-block figure explains continuous batching |
| [Prompting Guide](https://www.promptingguide.ai/) | 🖼️ | Technique catalogue with diagrams |

### ML system design & MLOps
| Resource | Type | Why it's a gem |
|---|---|---|
| [Evidently, ML system design case studies](https://www.evidentlyai.com/ml-system-design) | 🖼️ | Hundreds of real company write-ups; pick ones matching your target employer |
| [Chip Huyen, ML systems design](https://huyenchip.com/machine-learning-systems-design/toc.html) · [Made With ML](https://madewithml.com/) | 📘 | Framework + production MLOps with diagrams |
| [Google Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) | 🖼️ | 43 rules; quoting one well impresses |
| [Harvard ML Systems book](https://harvard-edge.github.io/cs249r_book/) | 📘 | Edge/efficient AI, relevant to automotive deployment |

### DSA (visual)
[VisuAlgo](https://visualgo.net/en) (animations + quizzes) · [USF visualizations](https://www.cs.usfca.edu/~galles/visualization/Algorithms.html) (heaps, tries, graphs step by step) · [Algorithm Visualizer](https://algorithm-visualizer.org/) · [NeetCode roadmap](https://neetcode.io/roadmap) (every problem has a drawn video solution) · [Python Tutor](https://pythontutor.com/) (watch pointers move).

---

## 4. The 25 diagrams you must be able to draw

Interviewers ask you to "sketch it". If you can draw these from memory, you can explain them. Tick each one off on D28.

1. SVD as rotate → scale → rotate; PCA as the direction of maximum variance
2. GD vs momentum vs Adam paths on an elongated valley
3. Entropy / cross-entropy / KL as message-length areas
4. Null vs alternative distributions with α, β and power shaded
5. ROC curve with the random diagonal + PR curve under imbalance
6. Bias-variance U-curve (and the double-descent extension)
7. Gradient boosting: sequential residual fitting
8. Computational graph with forward values and backward gradients
9. BatchNorm vs LayerNorm: which axes are normalized
10. Residual block + why the gradient highway helps
11. Conv output-size formula with a receptive-field cone
12. IoU, NMS and a precision-recall curve → AP
13. Two-stage (Faster R-CNN) vs one-stage (YOLO) vs DETR pipelines
14. U-Net encoder-decoder with skip connections
15. Pinhole camera: intrinsics K, extrinsics [R|t], world → pixel
16. Camera features lifted to BEV (LSS) + multi-sensor fusion (early/mid/late)
17. Kalman predict/update + Hungarian matching tracker loop
18. LSTM cell gates
19. Scaled dot-product attention with Q·Kᵀ, mask, softmax, ·V; multi-head split
20. Decoder-only Transformer block (pre-norm, MHA, MLP, residuals) + KV cache growth
21. LoRA: W + B·A low-rank side path
22. RLHF pipeline (SFT → reward model → PPO) vs DPO
23. RAG pipeline: ingest → chunk → embed → index (HNSW) → hybrid retrieve → re-rank → generate → cite → eval
24. Agent loop (ReAct: thought → action → observation) with tools, memory and guardrails
25. ML system design box diagram: data → features → training → registry → serving → monitoring → feedback loop

---

## 5. How this speeds you up
- **Encoding:** a picture plus a verbal explanation (dual coding) is retained better than either alone. That's why step 2 of the protocol is *sketch*.
- **Interview signal:** drawing attention or a RAG pipeline cleanly in 60 seconds shows deep understanding faster than reciting formulas.
- **Budget:** about 10 minutes of visuals each weekday replaces most of the cheatsheet skim, so the 1-hour weekday stays at 1 hour.
