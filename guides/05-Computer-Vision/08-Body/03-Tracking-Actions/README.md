# Tracking and action recognition

**Design a repetition counter.** Keep a separate state machine for each stable track. For an elbow, compute `u = shoulder - elbow`, `v = wrist - elbow`, then `angle = atan2(norm(cross(u,v)), dot(u,v))`. Reject near-zero bones and low-confidence endpoints. A 2D angle is a projection, not a clinical measurement.

```text
extended -> flexing -> flexed -> extending -> extended (+1)
                missing evidence -> unknown, not a completed rep
```

Use separate entry and exit thresholds and a dwell interval in seconds. Test camera angle changes, partial repetitions, long occlusions and ID swaps. If an identity changes across an occlusion, do not carry over the previous person's count.

| Input | What it captures | What it misses |
|---|---|---|
| Joint graph over time | Limb configuration and trajectories. Connect anatomical neighbours and the same joint across frames. | Object identity, appearance and contact cues. |
| Stacked joint heatmaps | Spatial uncertainty over time. A 3D CNN can consume them as a volume. | High memory cost; overlapping people need careful grouping. |
| RGB clip | Objects and scene context, e.g. drinking versus touching the face. | Background shortcuts and unnecessary personal detail. |

**Time budget:** A 16-frame causal window sampled at 15 Hz spans 1 second between first and last samples. That is startup context, not necessarily a 1-second delay per subsequent decision. A centred window needs future frames and cannot be evaluated as if causal.

**Evaluation:** Split by person and recording before making windows. Use per-class F1 for actions, event precision/recall with one-to-one timing matches for repetitions, absolute count error per session, and ID switches for tracking. Compare a clean-joints baseline with predicted joints to isolate the bottleneck.

**Trace one action:** [UCLA's illustrated pipeline](https://ucladeepvision.github.io/CS188-Projects-2023Winter/2023/03/26/team10-har-pose-estimation.html) connects pose and action transformers. Compare [ST-GCN](https://arxiv.org/abs/1801.07455), [PoseC3D](https://arxiv.org/abs/2104.13586) and [SlowFast](https://arxiv.org/abs/1812.03982). Which input would distinguish waving from wiping a window?
