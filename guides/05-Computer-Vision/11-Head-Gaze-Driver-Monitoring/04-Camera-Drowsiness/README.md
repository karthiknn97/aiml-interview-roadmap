# Camera-based driver drowsiness detection

**The interview problem:** Two drivers spend 10% of a minute with their eyes closed. One makes 30 brief closures of 0.2 seconds; the other makes two closures of 3 seconds. If you include every closure, both get the same score. Which information did you throw away?

You lost the duration distribution, the longest uninterrupted closure, when it happened, and how quickly the eyes reopened. A model also needs to know whether the camera actually saw the eyes. **Measure visible behaviour first. Estimate sleepiness separately.**

```text
timestamped RGB / near-infrared video
  -> driver track -> pose + eye crops -> visibility and aperture per eye
                                            |
                 +--------------------------+-----------------------+
                 |                          |                       |
           fast event path           slower trend path        quality path
           ongoing closure           blink dynamics           obscured eyes
           onset and duration        PERCLOS + nods           missing frames
                 |                          |                       |
                 +--------------------------+-----------------------+
                           evidence + uncertainty over time
                                        |
                       evaluate against an independent reference
```

## Study path

| Session | Read and practise | Exit test |
|---|---|---|
| 1. Observe | [Camera, optics and eye state](01-Camera-Eyes/README.md) | Explain how a downward glance, a blink and a tracking failure can give the same landmark ratio. |
| 2. Measure | [Blink dynamics and PERCLOS](02-Blinks-PERCLOS/README.md) | Compute closure time, coverage and uncertainty with dropped frames. |
| 3. Label | [Datasets and ground truth](03-Labels-Datasets/README.md) | Choose a dataset for blink timing, severity or cross-camera robustness. Defend what it cannot establish. |
| 4. Learn | [Causal temporal models](04-Temporal-Models/README.md) | Compare a transparent baseline, an event sequence model and a video network under equal latency. |
| 5. Test | [Validation and automotive protocols](05-Validation/README.md) | Score a full drive, including unavailable time, and distinguish Euro NCAP from type approval. |
| 6. Rehearse | [Interview questions and runnable replay](06-Interview-Lab/README.md) | Solve a missing-data case, then explain your design in 90 seconds. |

**If you only have 30 minutes:** Read the worked example in session 2, the leakage check in session 3 and the numerical question in session 5. Then answer the opening question again under a policy that excludes short blinks.

## Three papers to open first

1. [Abe, PERCLOS evidence review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/) - start with the methodology section. Compare definitions before comparing results.
2. [Massoz, Verly and Van Droogenbroeck, multi-timescale video model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/) - draw Figures 1-3 from memory. Where does the system compress pixels into a signal?
3. [Anund et al., real-road observer study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0064782) - compare the group-level result with individual changes. What would go wrong if an observer rating were treated as exact truth?

## Companion papers

| Read | Look for |
|---|---|
| [Xiong et al. - blink detection](https://pmc.ncbi.nlm.nih.gov/articles/PMC11784707/) | Figure 1 separates contact and camera-based sensing. |
| [Abe - PERCLOS review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/) | Blink exclusion, sampling rates and cases where PERCLOS is insensitive. |
| [Anund et al. - real-road ratings](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0064782) | Why observer labels and changes in self-ratings can disagree. |
| [Bodaghi et al. - UL-DD preprint](https://arxiv.org/abs/2507.13403) | Label timing in a continuous driving simulator session. |
| [Massoz et al. - multi-timescale model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/) | From eye crops to four time horizons. |
| [Perkins et al. - implementation challenges](https://arxiv.org/abs/2109.08355) | Section VI distinguishes detection from prediction. |

The papers retain their authors' attribution and original licences. The paper licences do not grant access to participant videos.

**Scope:** Interview preparation and offline analysis, not a validated driving aid. A camera does not measure sleep directly. No score here establishes fitness to drive. Use synthetic data or authorized recordings; do not induce drowsiness or test a prototype while driving.
