# Applied AI / ML Engineer — Study Roadmap

**Default plan:** 20 weeks at about 10–12 hours/week. Each week is roughly 60% concepts and 40% hands-on work.
The weekly rhythm is: read the cheatsheet → watch or read one deeper source → build something small → do the self-check out loud, as if in an interview.

> The plan assumes you can already code in Python and know basic ML. It can be compressed or expanded once the open questions at the end are answered.

---

## 0. Library map

| Area | Core cheatsheets (Stanford, MIT and others) | More cheatsheets |
|---|---|---|
| **Math for AI** | [cheatsheet-probability.pdf](https://stanford.edu/~shervine/teaching/cme-106/cheatsheet-probability), [cheatsheet-statistics.pdf](https://stanford.edu/~shervine/teaching/cme-106/cheatsheet-statistics) (Stanford CME 106), [refresher-algebra-calculus.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/refresher-algebra-calculus.pdf), [refresher-probabilities-statistics.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/refresher-probabilities-statistics.pdf); *optional:* Stanford CME 102 ODEs ([first-order](https://github.com/shervinea/stanford-cme-102-ordinary-differential-equations/blob/master/cheatsheet-first-ode.pdf), [second-order](https://github.com/shervinea/stanford-cme-102-ordinary-differential-equations/blob/master/cheatsheet-second-ode.pdf), [applications](https://github.com/shervinea/stanford-cme-102-ordinary-differential-equations/blob/master/cheatsheet-applications.pdf)) | [01-Math-for-AI/](../resources/cheatsheet-library.md#01-math-for-ai): Harvard Stat110 probability sheet, Matrix Cookbook, CS229 Linear Algebra / Probability / Convex Optimization reviews, *Matrix Calculus for DL* (Parr & Howard), *Mathematics for ML* book, [hypothesis tests & CIs](https://cheatdx.com/sheets/hypothesis-testing) |
| **Python & data tooling** | [super-study-guide-data-science-tools.pdf](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/super-study-guide-data-science-tools.pdf) (MIT 15.003, 23 pp.), or by topic: [SQL](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-data-retrieval-with-sql.pdf) (joins, window functions, CTEs), [pandas](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-data-manipulation-with-python.pdf), [Python viz](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-data-visualization-with-python.pdf), [Git & Bash](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-engineering-productivity-tips.pdf), [R ↔ Python](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/conversion-guide-r-python-data-manipulation.pdf) (R guides only if you use R) | [02-Python-Data-Tools/](../resources/cheatsheet-library.md#02-python-and-data-tools): Python, NumPy, Pandas, Matplotlib, Seaborn, SciPy, SQL ×2, [SQL window functions](https://learnsql.com/blog/sql-window-functions-cheat-sheet/), [advanced pandas](https://github.com/astroboy1183/ml-handbook/blob/main/docs/cheatsheets/pandas.md), Git, Bash, PySpark, Dask, Jupyter |
| **Classical ML** | [super-cheatsheet-machine-learning.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/super-cheatsheet-machine-learning.pdf) (CS229: supervised, unsupervised, tips & tricks), [ML_cheatsheets.pdf](https://aqeel-anwar.com) (Aqeel Anwar: bias/variance, metrics, Bayes, regression, regularization, ensembles, CNNs, detection, attention, DS&A, behavioral) | [03-Machine-Learning/](../resources/cheatsheet-library.md#03-machine-learning): Data Science Cheatsheet (aaronwangy), Scikit-Learn, MS algorithm chooser, Regression, Clustering, ML notes (md) |
| **Deep learning** | [super-cheatsheet-deep-learning.pdf](https://github.com/afshinea/stanford-cs-230-deep-learning/blob/master/en/super-cheatsheet-deep-learning.pdf) (CS230: CNN, RNN, tips & tricks), [cheatsheet-deep-learning.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/cheatsheet-deep-learning.pdf) | [04-Deep-Learning/](../resources/cheatsheet-library.md#04-deep-learning): PyTorch, Keras, TensorFlow, Neural Network Zoo/Cells/Graphs, DL notes (md) |
| **Computer vision** | [cheatsheet-convolutional-neural-networks.pdf](https://github.com/afshinea/stanford-cs-230-deep-learning/blob/master/en/cheatsheet-convolutional-neural-networks.pdf) (detection, YOLO/R-CNN, face verification, style transfer), [cheatsheet-diffusion-large-vision-models.pdf](https://github.com/afshinea/stanford-cme-296-diffusion-large-vision-models/blob/main/en/cheatsheet-diffusion-large-vision-models.pdf) (Stanford CME 296: DDPM, flow matching, ViT/CLIP, VLMs) | [05-Computer-Vision/](../resources/cheatsheet-library.md#05-computer-vision): OpenCV-Python cheatsheet; Stanford CS231A geometry notes: [camera models](https://web.stanford.edu/class/cs231a/course_notes/01-camera-models.pdf), [single-view metrology](https://web.stanford.edu/class/cs231a/course_notes/02-single-view-metrology.pdf), [epipolar geometry](https://web.stanford.edu/class/cs231a/course_notes/03-epipolar-geometry.pdf), [stereo](https://web.stanford.edu/class/cs231a/course_notes/04-stereo-systems.pdf), [active & volumetric stereo](https://web.stanford.edu/class/cs231a/course_notes/05-active-volumetric-stereo.pdf), [fitting & matching (RANSAC)](https://web.stanford.edu/class/cs231a/course_notes/06-fitting-matching.pdf), [representation learning](https://web.stanford.edu/class/cs231a/course_notes/07-representation-learning.pdf), [monocular depth & tracking](https://web.stanford.edu/class/cs231a/course_notes/08-monocular_depth_estimation.pdf), [optical & scene flow](https://web.stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf), [optimal estimation / Kalman](https://web.stanford.edu/class/cs231a/course_notes/10-optimal-estimation.pdf); [micro Lie theory (SO(3)/SE(3))](https://arxiv.org/abs/1812.01537), [camera-IMU calibration (Kalibr)](https://github.com/ethz-asl/kalibr/wiki); 3D multi-view geometry: [H&Z epipolar chapter](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/HZepipolar.pdf), [classic papers](../resources/cheatsheet-library.md#05-computer-vision), [learning-based 3D papers](../resources/cheatsheet-library.md#05-computer-vision); [mAP/IoU metrics (Ultralytics)](https://github.com/ultralytics/ultralytics/blob/main/docs/en/guides/yolo-performance-metrics.md), [torchvision](https://github.com/nadeem-majeedch/Data-Science-AI-Cheat-Sheets/blob/main/11-Computer-Vision/torchvision.md) |
| **NLP & LLMs** | [cheatsheet-transformers-large-language-models.pdf](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models/blob/main/en/cheatsheet-transformers-large-language-models.pdf) (Stanford CME 295), [cheatsheet-recurrent-neural-networks.pdf](https://github.com/afshinea/stanford-cs-230-deep-learning/blob/master/en/cheatsheet-recurrent-neural-networks.pdf), [Large Language Model Cheat Sheet.pdf](https://github.com/Abonia1/CheatSheet-LLM) (Abonia), *Language Models Interview Handbook* (L. Siagian, 151 Qs, 16 chapters; paid book, not linked) | [06-NLP-LLM/](../resources/cheatsheet-library.md#06-nlp-and-llms): Hugging Face ×2, NLP notes, spaCy/NLTK NLP sheet, mlabonne *LLM Course* roadmap, [LoRA/QLoRA/DPO 1-pager](https://www.arnabdey.co/ai-cheatsheet/llm-finetuning-lora-qlora-pytorch-cheatsheet.html), [production RAG/agents/evals pack](https://github.com/sraodev/awesome-opensource-ai-cheat-sheets) |
| **MLOps & ML system design** | – | [07-MLOps-System-Design/](../resources/cheatsheet-library.md#07-mlops-and-ml-system-design): Chip Huyen *ML Systems Design* booklet, DMLS chapter cheatsheets ch.1–11, DVC, [kubectl quick reference](https://kubernetes.io/docs/reference/kubectl/quick-reference/), [MLOps/MLflow/monitoring/AWS pack](https://github.com/nadeem-majeedch/Data-Science-AI-Cheat-Sheets) |
| **Classical AI & RL** | [super-cheatsheet-artificial-intelligence.pdf](https://github.com/afshinea/stanford-cs-221-artificial-intelligence/blob/master/en/super-cheatsheet-artificial-intelligence.pdf) (CS221: reflex, states/search/MDP, variables/CSP/Bayes nets, logic) | [08-Reinforcement-Learning/](../resources/cheatsheet-library.md#08-reinforcement-learning): Sutton-Barto RL sheet, RL sheet, Udacity Deep RL |
| **Interview prep** | Language Models Interview Handbook, the behavioral/STAR pages at the end of [ML_cheatsheets.pdf](https://aqeel-anwar.com) | [09-Interview-Prep/](../resources/cheatsheet-library.md#09-interview-prep): ML/DL/NLP question banks, alirezadir ML-interview guide, Chip Huyen ML Interviews Book TOC, [behavioral guide + rubrics](https://www.techinterviewhandbook.org/behavioral-interview/) (Tech Interview Handbook) |
| **DSA & coding interviews** | – | [10-DSA-Coding/](../resources/cheatsheet-library.md#10-dsa-and-coding-interviews): Tech Interview Handbook [per-topic DSA cheatsheets](https://www.techinterviewhandbook.org/algorithms/study-cheatsheet/) (19 topics: techniques, corner cases, must-do problems) and the [coding-interview cheatsheet, techniques & rubrics](https://www.techinterviewhandbook.org/coding-interview-cheatsheet/) |
| **All areas: AI Engineering sheets** | – | [11-AI-Engineering-Cheatsheets/](../resources/ai-engineering-cheatsheets.md): 156 one-topic sheets (MIT, 2026) grouped by area. ★ marks the 57 interview-core sheets (LLM internals, inference/serving, RAG, agents/MCP, evals, CV, training, MLOps). |
| **Online-only** | – | [online references](../resources/online-references.md): OWASP LLM Top 10 2026, Big-O, transformer memory math, Python interview idioms, A/B testing, Docker CLI, Spinning Up PPO/SAC |

---

## Phase 1 — Foundations (Weeks 1–3)

### Week 1 · Linear algebra & calculus
- **Topics:** vectors and matrices, norms, rank, eigen-decomposition, SVD, PCA intuition, gradients, Jacobian/Hessian, chain rule, matrix calculus.
- **Read:** [refresher-algebra-calculus.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/refresher-algebra-calculus.pdf) → [CS229-Linear-Algebra-Review.pdf](https://cs229.stanford.edu/section/cs229-linalg.pdf) → [Matrix-Calculus-for-Deep-Learning.pdf](https://arxiv.org/pdf/1802.01528). Keep [Matrix-Cookbook.pdf](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) as a reference. *MML book* ch. 2–5 if you want depth.
- **Build:** implement PCA with SVD in NumPy and compare it to `sklearn.decomposition.PCA`. Derive the gradient of the MSE loss by hand.
- **Self-check:** Why does PCA use eigenvectors of the covariance matrix? What does a large condition number mean for training?

### Week 2 · Probability & statistics
- **Topics:** random variables, common distributions, Bayes' rule, expectation/variance, MLE vs MAP, CLT, confidence intervals, hypothesis tests, p-values, A/B testing, KL divergence and entropy.
- **Read:** [cheatsheet-probability.pdf](https://stanford.edu/~shervine/teaching/cme-106/cheatsheet-probability), [cheatsheet-statistics.pdf](https://stanford.edu/~shervine/teaching/cme-106/cheatsheet-statistics), [Probability-Cheatsheet-Harvard-Stat110.pdf](https://github.com/wzchen/probability_cheatsheet/blob/master/probability_cheatsheet.pdf), [CS229-Probability-Review.pdf](https://cs229.stanford.edu/section/cs229-prob.pdf). Also the Bayes/MLE/MAP pages of [ML_cheatsheets.pdf](https://aqeel-anwar.com).
- **Build:** simulate the CLT. Write an A/B test (t-test and bootstrap CI) on a toy dataset.
- **Self-check:** Derive the logistic regression loss from MLE. When do you use MAP instead of MLE? Explain cross-entropy as KL divergence.

### Week 3 · Optimization + Python/data toolkit
- **Topics:** convexity, gradient descent/SGD/momentum/Adam, learning-rate schedules, Lagrange multipliers; NumPy vectorization, Pandas, SQL joins and window functions, Git.
- **Read:** [CS229-Convex-Optimization-Review.pdf](https://cs229.stanford.edu/section/cs229-cvxopt.pdf), the MIT 15.003 [SQL](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-data-retrieval-with-sql.pdf), [pandas](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-data-manipulation-with-python.pdf) and [Git & Bash](https://github.com/shervinea/mit-15-003-data-science-tools/blob/master/en/study-guide-engineering-productivity-tips.pdf) study guides, plus [02-Python-Data-Tools/](../resources/cheatsheet-library.md#02-python-and-data-tools) (NumPy and the rest).
- **Optional (ODE lens on optimization):** [CME 102 first-order ODEs](https://github.com/shervinea/stanford-cme-102-ordinary-differential-equations/blob/master/cheatsheet-first-ode.pdf) and [applications](https://github.com/shervinea/stanford-cme-102-ordinary-differential-equations/blob/master/cheatsheet-applications.pdf). Gradient descent is Euler's method on the gradient flow dθ/dt = −∇L. Heavy-ball momentum is a discretized damped oscillator, so under-, critically and over-damped motion maps onto how momentum β behaves. The same picture underlies neural ODEs and diffusion probability-flow ODEs. Skip it if time is short; it rarely comes up in interviews.
- **Build:** implement SGD and Adam from scratch on linear regression and plot the convergence. Do 10 SQL problems (LeetCode/StrataScratch).

## Phase 2 — Classical machine learning (Weeks 4–6)

### Week 4 · Supervised learning
- **Topics:** linear/logistic regression, regularization (L1/L2), k-NN, Naive Bayes, SVM and kernels, decision trees, GLMs.
- **Read:** [cheatsheet-supervised-learning.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/cheatsheet-supervised-learning.pdf), [Data-Science-Cheatsheet-aaronwangy.pdf](https://github.com/aaronwangy/Data-Science-Cheatsheet/blob/main/Data_Science_Cheatsheet.pdf), [Regression-BSU.pdf](https://github.com/FavioVazquez/ds-cheatsheets/blob/HEAD/Machine_Learning/Supervised%20Learning/bsu-regression.pdf).
- **Build:** logistic regression from scratch, then the same model with scikit-learn ([Scikit-Learn-DataCamp.pdf](https://media.datacamp.com/legacy/v1676302389/Marketing/Blog/Scikit-Learn_Cheat_Sheet.pdf)).

### Week 5 · Ensembles, unsupervised learning, feature engineering
- **Topics:** bagging, random forests, boosting (XGBoost/LightGBM), stacking; k-means, GMM/EM, hierarchical clustering, PCA/ICA, t-SNE/UMAP; encoding, scaling, missing data, leakage.
- **Read:** [cheatsheet-unsupervised-learning.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/cheatsheet-unsupervised-learning.pdf), [Clustering-Segmentation.pdf](https://github.com/FavioVazquez/ds-cheatsheets/blob/HEAD/Machine_Learning/Unsupervised%20Learning/segmentation_clustering.pdf), the ensemble pages of [ML_cheatsheets.pdf](https://aqeel-anwar.com), [DMLS-05-Feature-Engineering.pdf](https://github.com/ghazi-f/DMLS_cheat_sheets/blob/HEAD/DMLS%20Chapter%205%20Feature%20Engineering.pdf).
- **Build:** a Kaggle tabular competition using a full pipeline: EDA → features → LightGBM → CV → SHAP.

### Week 6 · Evaluation & ML practice
- **Topics:** bias/variance, cross-validation, precision/recall/F1/ROC-AUC/PR-AUC, calibration, class imbalance, hyperparameter search, error analysis.
- **Read:** [cheatsheet-machine-learning-tips-and-tricks.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/cheatsheet-machine-learning-tips-and-tricks.pdf), [Microsoft-ML-Algorithm-Chooser.pdf](https://github.com/FavioVazquez/ds-cheatsheets/blob/HEAD/Machine_Learning/Choosing_Model/microsoft-machine-learning-algorithm-cheat-sheet-v7.pdf), [DMLS-06-Model-Dev-Offline-Eval.pdf](https://github.com/ghazi-f/DMLS_cheat_sheets/blob/HEAD/DMLS%20Chapter%206%20model%20development%20and%20offline%20evaluation.pdf).
- **Self-check:** ✅ Phase gate — answer the *ML* section of [ML-Interview-Questions-h9tect.md](https://github.com/h9-tect/AI-cheatsheets/blob/HEAD/Machine_learning_interview_questions.md) out loud.

## Phase 3 — Deep learning (Weeks 7–8)

### Week 7 · Neural network fundamentals in PyTorch
- **Topics:** MLPs, backprop, activations, initialization, BatchNorm/LayerNorm, dropout, optimizers, LR schedules, mixed precision.
- **Read:** [cheatsheet-deep-learning.pdf](https://github.com/afshinea/stanford-cs-229-machine-learning/blob/master/en/cheatsheet-deep-learning.pdf), [cheatsheet-deep-learning-tips-tricks.pdf](https://github.com/afshinea/stanford-cs-230-deep-learning/blob/master/en/cheatsheet-deep-learning-tips-tricks.pdf), [PyTorch-Deep-Learning-DataCamp.pdf](https://media.datacamp.com/legacy/v1695985637/Marketing/Blog/Deep_Learning_with_PyTorch_1.pdf), [Neural-Networks-Zoo.pdf](https://github.com/kailashahirwar/cheatsheets-ai/blob/HEAD/PDFs/Neural%20Networks%20Zoo.pdf).
- **Build:** Karpathy's *micrograd* (autograd from scratch), then an MLP on MNIST with a clean training loop, checkpoints, and TensorBoard/W&B logging.

### Week 8 · Sequence models
- **Topics:** RNN/LSTM/GRU, vanishing gradients, seq2seq, attention (Bahdanau → scaled dot-product).
- **Read:** [cheatsheet-recurrent-neural-networks.pdf](https://github.com/afshinea/stanford-cs-230-deep-learning/blob/master/en/cheatsheet-recurrent-neural-networks.pdf), the attention pages of [ML_cheatsheets.pdf](https://aqeel-anwar.com).
- **Build:** a character-level LSTM text generator, then add attention.

## Phase 4 — Computer vision (Weeks 9–10)

### Week 9 · CNNs & classic CV
- **Topics:** convolutions, receptive field, pooling, architectures (LeNet → AlexNet → VGG → ResNet → EfficientNet), transfer learning, augmentation; OpenCV basics (filters, edges, geometric transforms, camera calibration).
- **Read:** [cheatsheet-convolutional-neural-networks.pdf](https://github.com/afshinea/stanford-cs-230-deep-learning/blob/master/en/cheatsheet-convolutional-neural-networks.pdf), the CNN architecture pages of [ML_cheatsheets.pdf](https://aqeel-anwar.com), [OpenCV-Python-v5.pdf](https://github.com/a-anjos/python-opencv/blob/HEAD/cv2cheatsheet-v5.pdf).
- **Deeper:** Stanford CS231n notes (cs231n.github.io).
- **Build:** fine-tune ResNet/EfficientNet on a custom dataset; visualize Grad-CAM.

### Week 10 · Detection, segmentation, modern vision
- **Topics:** IoU, NMS, anchors, one-stage vs two-stage detectors (YOLO, Faster R-CNN, DETR), mAP; semantic/instance segmentation (U-Net, Mask R-CNN, SAM); ViT, CLIP, diffusion (DDPM, latent diffusion), VLMs.
- **Read:** the detection sections of the CS230 CNN sheet and of [ML_cheatsheets.pdf](https://aqeel-anwar.com), [cheatsheet-diffusion-large-vision-models.pdf](https://github.com/afshinea/stanford-cme-296-diffusion-large-vision-models/blob/main/en/cheatsheet-diffusion-large-vision-models.pdf). Generative deep dives (each opens with a TL;DR): [diffusion foundations](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/main/docs/tutorials/diffusion_foundations_tutorial_en.md), [flow matching](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/main/docs/tutorials/flow_matching_tutorial_en.md); optional: [world models](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/main/docs/tutorials/world_models_tutorial_en.md).
- **Build:** train YOLO (Ultralytics) on a custom dataset and export it to ONNX. Run zero-shot classification with CLIP.

## Phase 5 — NLP & Transformers (Weeks 11–12)

### Week 11 · Classic NLP → Transformers
- **Topics:** text preprocessing, TF-IDF, word2vec/GloVe, tokenization (BPE/WordPiece/SentencePiece), Transformer architecture (MHA, positional encodings incl. RoPE, encoder/decoder), BERT vs GPT vs T5.
- **Read:** [NLP-Cheatsheet-h9tect.md](https://github.com/h9-tect/AI-cheatsheets/blob/HEAD/NLP.md), [cheatsheet-transformers-large-language-models.pdf](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models/blob/main/en/cheatsheet-transformers-large-language-models.pdf) §1–2, Interview Handbook ch. 2–5.
- **Build:** Karpathy's *nanoGPT / "Let's build GPT"*; a tokenizer with BPE.

### Week 12 · Hugging Face & applied NLP
- **Topics:** fine-tuning encoders for classification/NER, embeddings and semantic search, topic modeling/clustering, evaluation (F1, BLEU/ROUGE, BERTScore).
- **Read:** [HuggingFace-Cheatsheet-Abonia.pdf](https://github.com/Abonia1/HuggingFace-CheatSheet/blob/HEAD/HuggingFace%20Cheat%20Sheet.pdf), [HuggingFace-DataCamp.pdf](https://media.datacamp.com/cms/working-with-hugging-face.pdf), [NLP-Python-spaCy-NLTK.md](https://github.com/janlukasschroeder/nlp-cheat-sheet-python/blob/HEAD/README.md), Interview Handbook ch. 6–7.
- **Build:** fine-tune DistilBERT for classification with `Trainer` and push it to the Hub.

## Phase 6 — LLMs & GenAI engineering (Weeks 13–15)

### Week 13 · LLM fundamentals, prompting, decoding
- **Topics:** pretraining objectives, scaling laws, decoding (greedy/beam/top-k/top-p/temperature), in-context learning, CoT, structured outputs, function calling, hallucination.
- **Read:** [cheatsheet-transformers-large-language-models.pdf](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models/blob/main/en/cheatsheet-transformers-large-language-models.pdf) §3–4, [Large Language Model Cheat Sheet.pdf](https://github.com/Abonia1/CheatSheet-LLM), Interview Handbook ch. 10, 15.

### Week 14 · RAG & agents
- **Topics:** chunking, embeddings, vector DBs (FAISS/pgvector/Qdrant), hybrid search (BM25 + dense), re-ranking, query rewriting, grounding/citations, RAG evaluation (RAGAS, LLM-as-judge); agents (ReAct, tool use, MCP, multi-agent), guardrails.
- **Read:** Interview Handbook ch. 8–9, 12; the RAG/agents sections of [LLM-Course-Roadmap-mlabonne.md](https://github.com/mlabonne/llm-course/blob/HEAD/README.md).
- **Build (portfolio project #1):** a production-style RAG app over your own technical PDFs (e.g. this cheatsheet library). It should have hybrid retrieval, a re-ranker, an eval set, and a FastAPI + Docker setup.

### Week 15 · Fine-tuning, alignment, serving
- **Topics:** SFT, LoRA/QLoRA/PEFT, quantization (GPTQ/AWQ/GGUF), RLHF/DPO/GRPO, distillation, KV cache, paged attention, vLLM/TGI, latency/throughput/cost trade-offs, multimodal LLMs.
- **Read:** [cheatsheet-transformers-large-language-models.pdf](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models/blob/main/en/cheatsheet-transformers-large-language-models.pdf) §5+, Interview Handbook ch. 11, 13–14, 16, the fine-tuning and deployment sections of the mlabonne roadmap.
- **Build (portfolio project #2):** QLoRA-fine-tune a 1–8B model on a domain task, evaluate it against the base model, and serve it with vLLM.

## Phase 7 — MLOps & ML system design (Weeks 16–17)

### Week 16 · Productionizing ML
- **Topics:** data engineering, training data and labeling, deployment patterns (batch/online/edge), model compression, monitoring, data/concept drift, continual learning, A/B and shadow deployment, CI/CD for ML, feature stores, experiment tracking (MLflow), DVC.
- **Read:** [DMLS-01-Overview.pdf](https://github.com/ghazi-f/DMLS_cheat_sheets/blob/HEAD/DMLS%20Chapter%201%20Overview.pdf) through DMLS-11 in [07-MLOps-System-Design/](../resources/cheatsheet-library.md#07-mlops-and-ml-system-design), plus [DVC.pdf](https://github.com/FavioVazquez/ds-cheatsheets/blob/HEAD/General/DVC/DVC_cheatsheet.pdf).
- **Build:** add MLflow tracking, a Dockerized inference API, and drift monitoring (Evidently) to project #1 or #2.

### Week 17 · ML system design interviews
- **Framework:** clarify requirements → metrics (offline/online) → data → features → model → serving → monitoring → iteration.
- **Read:** [ML-Systems-Design-ChipHuyen.pdf](https://github.com/chiphuyen/machine-learning-systems-design/blob/HEAD/build/build1/consolidated.pdf), [ML-Interviews-Guide-alirezadir.md](https://github.com/alirezadir/Machine-Learning-Interviews/blob/HEAD/README.md).
- **Practice:** design recommendation feeds, search ranking, fraud detection, an LLM customer-support assistant, and a vision-based defect/perception pipeline.

## Phase 8 — Classical AI & RL (Week 18, lighter)
- **Topics:** search (BFS/DFS/UCS/A*), MDPs, value/policy iteration, Q-learning, policy gradients, PPO (also used in RLHF), CSPs, Bayesian networks, logic.
- **Read:** [super-cheatsheet-artificial-intelligence.pdf](https://github.com/afshinea/stanford-cs-221-artificial-intelligence/blob/master/en/super-cheatsheet-artificial-intelligence.pdf), [RL-Cheatsheet-SuttonBarto-linker81.pdf](https://github.com/linker81/Reinforcement-Learning-CheatSheet/blob/HEAD/rl_cheatsheet.pdf), [Deep-RL-Udacity.pdf](https://github.com/udacity/deep-reinforcement-learning/blob/HEAD/cheatsheet/cheatsheet.pdf).
- **Build:** tabular Q-learning on FrozenLake, then DQN on CartPole.

## Phase 9 — Interview sprint (Weeks 19–20)
- **Daily:** 1–2 coding problems (arrays, hashing, two pointers, graphs, DP — see the DS&A pages in [ML_cheatsheets.pdf](https://aqeel-anwar.com)), plus 10 rapid-fire ML/DL/NLP/LLM questions from [09-Interview-Prep/](../resources/cheatsheet-library.md#09-interview-prep) and the 151 questions in the Interview Handbook.
- **Twice a week:** one mock ML system design (45 min), one "ML coding" exercise (implement k-means, attention, or a training loop from scratch).
- **Behavioral:** prepare 6–8 STAR stories using the behavioral pages at the end of [ML_cheatsheets.pdf](https://aqeel-anwar.com).
- **Final review:** re-read the four Stanford super-cheatsheets and the CME 295/296 sheets.

---

## Recommended free deeper resources (online courses)
- **Math:** 3Blue1Brown *Essence of Linear Algebra / Calculus*; *Mathematics for ML* book (free PDF, see the [library](../resources/cheatsheet-library.md#01-math-for-ai)).
- **ML:** Andrew Ng's ML Specialization; Stanford CS229 lectures.
- **DL:** Karpathy's *Neural Networks: Zero to Hero*; fast.ai *Practical Deep Learning*; d2l.ai.
- **CV:** Stanford CS231n.
- **NLP/LLM:** Stanford CS224n, Stanford CME 295 (cme295.stanford.edu), Hugging Face NLP & LLM courses, mlabonne *LLM Course*.
- **MLOps:** *Designing Machine Learning Systems* (Chip Huyen), Made With ML, Full Stack Deep Learning.

## Progress tracker
| Week | Topic | Read | Built | Self-check | Notes |
|---|---|---|---|---|---|
| 1 | Linear algebra & calculus | ☐ | ☐ | ☐ | |
| 2 | Probability & statistics | ☐ | ☐ | ☐ | |
| 3 | Optimization + tooling | ☐ | ☐ | ☐ | |
| 4 | Supervised learning | ☐ | ☐ | ☐ | |
| 5 | Ensembles & unsupervised | ☐ | ☐ | ☐ | |
| 6 | Evaluation & practice | ☐ | ☐ | ☐ | |
| 7 | NN fundamentals / PyTorch | ☐ | ☐ | ☐ | |
| 8 | Sequence models | ☐ | ☐ | ☐ | |
| 9 | CNNs & classic CV | ☐ | ☐ | ☐ | |
| 10 | Detection/segmentation/diffusion | ☐ | ☐ | ☐ | |
| 11 | Transformers | ☐ | ☐ | ☐ | |
| 12 | Hugging Face & applied NLP | ☐ | ☐ | ☐ | |
| 13 | LLM fundamentals | ☐ | ☐ | ☐ | |
| 14 | RAG & agents | ☐ | ☐ | ☐ | |
| 15 | Fine-tuning & serving | ☐ | ☐ | ☐ | |
| 16 | MLOps | ☐ | ☐ | ☐ | |
| 17 | ML system design | ☐ | ☐ | ☐ | |
| 18 | Classical AI & RL | ☐ | ☐ | ☐ | |
| 19–20 | Interview sprint | ☐ | ☐ | ☐ | |
