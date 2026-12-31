# 2D pose: from pixels to people

**Whiteboard prompt:** You have 30 ms per frame. A single-person demo works, but the camera now sees a crowd. What breaks?

**Start visually:** [COCO vs MediaPipe keypoint sheet](https://aifitnessapi.com/cheat-sheets/pose-keypoints.pdf), [33-landmark diagram](https://chuoling.github.io/mediapipe/solutions/pose.html), [UCLA's regression and heatmap walkthrough](https://ucladeepvision.github.io/CS188-Projects-2024Winter/2024/03/22/team38-pose-estimation.html) and [Human Pose Estimation 101](https://github.com/cbsudux/Human-Pose-Estimation-101).

| Approach | Pipeline | Failure mode |
|---|---|---|
| Top-down | Detect people -> crop each -> predict joints -> undo crop | Missed boxes cap recall. Per-person inference and crop transfers grow with crowd size. |
| Bottom-up | Detect all joints -> group by person | Crossed limbs can connect to the wrong torso. Small joints share one feature map. |
| One-stage | Predict person instances and their joints together | Association is built into the output. Inspect duplicate suppression and small-person recall. |

**Decode one wrist.** A `192 x 256` crop with stride 4 has a `48 x 64` heatmap. Picking a cell centre alone introduces up to 2 crop pixels of rounding error per axis. A crop scaled down from `384 x 512` doubles that error in image pixels. Subpixel refinement reduces rounding, not annotation noise. Invert the exact crop affine transform, including padding and flips.

| Head | Representation | Trade-off |
|---|---|---|
| Direct regression | Two coordinates per joint | Tiny output; a single estimate hides ambiguity. |
| Heatmap | `H * W` scores per joint | Spatial evidence and multiple peaks, at a memory cost. |
| SimCC | Separate horizontal and vertical logits | `Nx + Ny` scores. Independent peaks can pair the x of one candidate with the y of another. |

**Score it:** PCK counts distances below a threshold times a declared reference length. COCO-style OKS averages `exp(-d_i^2 / (2 * s^2 * k_i^2))` over labelled joints, with `s` the square root of object area and `k_i` the joint tolerance. COCO's implementation uses `k_i = 2 * sigma_i`. Labelled but occluded joints count; unlabelled joints do not. AP also depends on ranking and matching across OKS thresholds.

**Read next:** [RTMPose](https://arxiv.org/abs/2303.07399) versus [RTMO](https://arxiv.org/abs/2312.07526). Benchmark frame latency at 1, 4 and 12 people, reporting p95 end to end. Compare joint AP with boxes supplied versus predicted.

## Pick a failure mode

| Symptom | Read in order | Experiment |
|---|---|---|
| Wrist peaks are coarse | [Stacked Hourglass](https://arxiv.org/abs/1603.06937), [HRNet](https://arxiv.org/abs/1902.09212), [DARK](https://arxiv.org/abs/1910.06278), [SimCC](https://arxiv.org/abs/2107.03332) | Freeze the backbone. Change only the decoder and plot error against input scale. |
| Limbs swap in crowds | [OpenPose](https://arxiv.org/abs/1812.08008), [HigherHRNet](https://arxiv.org/abs/1908.10357), [DEKR](https://arxiv.org/abs/2104.02300), [CrowdPose](https://arxiv.org/abs/1812.00324) | Separate missing joints from correct joints assigned to the wrong person. |
| Transformer models all look alike | [TokenPose](https://arxiv.org/abs/2104.03516), [ViTPose++](https://arxiv.org/abs/2212.04246), [ED-Pose](https://arxiv.org/abs/2302.01593), [Group Pose](https://arxiv.org/abs/2308.07313), [DETRPose](https://arxiv.org/abs/2506.13027) | Label each token as patch, person or joint. Identify which modules perform association. |
| Good body AP but poor fingers | [COCO-WholeBody](https://arxiv.org/abs/2007.11858), [DWPose](https://arxiv.org/abs/2307.15880), [RTMW](https://arxiv.org/abs/2407.08634), [Sapiens](https://arxiv.org/abs/2408.12569) | Evaluate hands and face separately by visible pixel size. Compare one full-body crop with dedicated hand crops. |
| Mobile latency spikes | [BlazePose](https://arxiv.org/abs/2006.10204), [MoveNet](https://blog.tensorflow.org/2021/05/next-generation-pose-detection-with-movenet-and-tensorflowjs.html), [YOLO-Pose](https://arxiv.org/abs/2204.06806), [YOLO11](https://docs.ultralytics.com/models/yolo11/) | Compare tracking frames with re-detection frames. Include preprocessing and transfers. |

**Reference desk:** [OKS worked example](https://learnopencv.com/object-keypoint-similarity/), [2D pose survey](https://arxiv.org/abs/2204.07370), [MMPose](https://mmpose.readthedocs.io/en/latest/) and [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
