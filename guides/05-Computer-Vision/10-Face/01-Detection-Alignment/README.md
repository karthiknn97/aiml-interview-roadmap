# Face detection and alignment

**Interview prompt:** The detector improves on a benchmark, but face verification gets worse. What changed?

```text
frame -> boxes + landmarks -> similarity warp -> fixed-size crop -> embedding
         check recall         check eye order    check padding      check scores
```

A true-positive box can still produce a bad crop. Estimate a similarity transform (rotation, uniform scale and translation) from eye centres, nose and mouth corners to the recognizer's template. Do not force the template onto a profile with unreliable far-side landmarks.

| Design | Read | What to look for |
|---|---|---|
| Cascade | [MTCNN](https://arxiv.org/abs/1604.02878) | Early rejection saves work; recall lost in stage one cannot be recovered. |
| Dense predictions | [RetinaFace](https://arxiv.org/abs/1905.00641) | Joint box and landmark supervision. Compare small-face recall at fixed false positives. |
| Compute allocation | [SCRFD](https://arxiv.org/abs/2105.04714) | Where to spend compute across feature scales for a given face-size distribution. |
| Mobile | [BlazeFace](https://arxiv.org/abs/1907.05047) | Measure GPU latency, not just FLOPs. Check crop jitter across adjacent frames. |
| One-stage baseline | [YOLO5Face](https://arxiv.org/abs/2105.12931) | How five landmark coordinates can be predicted alongside detection outputs. |

**Debug drill:** Freeze the recognizer and the pairs. Compare the old and new detectors on the same frames, first with reference crops, then predicted crops. Count missed faces separately. For matched faces, plot landmark residuals and genuine-pair scores by yaw, face size and blur. Check BGR/RGB, mirrored left/right labels, letterbox reversal and crop normalization before retraining.

**Implementation:** [InsightFace](https://github.com/deepinsight/insightface). Check code, weights and dataset licences separately.
