# Presentation attacks and manipulated media

**Can one detector cover both?** A presentation attack detector (PAD) evaluates what is shown to a sensor. A media forensics model looks for signs of digital manipulation. A genuine recording replayed on a display is not necessarily a deepfake. A manipulated file can enter a pipeline without a camera.

| Evaluation | Hold out | Report |
|---|---|---|
| PAD | People, cameras, capture sessions and attack instruments | APCER: attacks accepted as bona fide, by attack type. BPCER: bona fide presentations rejected, at the same threshold. |
| Manipulated video | Source videos, identities, generators and compression pipelines | Video-level ROC-AUC and recall at a fixed false-positive rate. Include uncertainty by video, not by frame. |

**Interview trap:** Randomly splitting frames lets near-duplicates from the same recording enter train and test. Group all edits with their source. Compare same-domain and unseen-domain performance, and reserve a separate split for choosing the threshold.

1. **PAD:** [Survey](https://arxiv.org/abs/2106.14948) -> [CelebA-Spoof](https://arxiv.org/abs/2007.12342) -> [Wild Face challenge](https://arxiv.org/abs/2304.05753). Ask which capture conditions each study actually measures.
2. **Media forensics:** [FaceForensics++](https://arxiv.org/abs/1901.08971) and [DFDC](https://arxiv.org/abs/2006.07397) cover different data collection choices. Compare [DeepfakeBench](https://arxiv.org/abs/2307.01426) with [Deepfake-Eval-2024](https://arxiv.org/abs/2503.02857) for controlled versus real-world evaluation.

**Design drill:** A moderation model has 90% recall and 1% false positives on a stream with 0.1% manipulated clips. Per 100,000 clips, expect 90 true alerts and about 999 false ones: only about 8% precision. Explain how you would handle uncertain clips and review capacity.
