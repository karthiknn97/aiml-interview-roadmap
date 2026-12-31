# 2. Blink dynamics and PERCLOS

[Study path](../README.md) | [Next: labels and datasets](../03-Labels-Datasets/README.md)

**Define your variant before quoting a number.** PERCLOS is a family of time-based closure measures. In a common P80 convention, more than 80% closed means less than 20% open relative to a stated reference. The 80% concerns **one observation**, not the fraction of a minute needed to issue a warning.

## Six decisions that change the result

1. **Reference:** lid gap, iris diameter, pupil occlusion or a calibrated proxy. Specify equality at the boundary.
2. **Eyes:** require bilateral agreement, fuse valid eyes or measure a designated eye. Log disagreement and monocular coverage.
3. **Time:** use a trailing window in capture time, clip intervals at both edges and report startup coverage.
4. **Blinks:** include all closures, or exclude specified brief closures. State whether they leave only the numerator or also the denominator. [Abe's review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/) describes exclusions below 250, 400 or 500 ms in different studies. These are not universal settings.
5. **Gaps:** count only supported intervals. A closure followed by a two-second gap is not automatically a two-second closure. Do not concatenate events across an unobserved interval.
6. **Availability:** report valid time and longest gap. With zero valid time the estimate is undefined, not zero. A product needs a separately validated quality policy.

## Worked example: why two dashboards disagree

```text
seconds    0             20      22       30            42          56    60
state      |---- open ----|closed|-- open --|-- unknown --|--- open --|closed|
duration        20           2        8          12            14        4
```

Let `W` be window duration, `V` usable duration and `C` qualifying closure time. Assume all marked closures count. The first and last observed edges may censor an event; count only what falls inside the window.

| Quantity | Calculation | Interpretation |
|---|---|---|
| Coverage | `V/W = 48/60 = 80%` | The camera observed four fifths of the window. |
| Observed-time P80 | `C/V = 6/48 = 12.5%` | Conditional on visibility. Not necessarily representative if face loss follows head droop. |
| Lower and upper full-window fractions | `C/W = 10%` to `(C+W-V)/W = 30%` | Bounds if every missing instant could be open or closed. Not confidence intervals. |
| Longest observed continuous closure | `4 s` | The event reaches the window edge. Its final duration is not yet known. |

**Sampling trap:** In 5 s open at 30 fps and 5 s closed at 10 fps, 50 of 200 frames are closed (25%), but 5 of 10 seconds are closed (50%). Weight intervals by duration, not frame count. Do not substitute processing timestamps for capture time.

## Preserve the waveform

```text
openness   high -------\                 /--------
                        \_______________/
                        fall   dwell   rise
```

| Feature | Definition to specify | Failure mode |
|---|---|---|
| Blink duration | Onset to reopening using declared landmarks or crossings | Time below P80 is not the full blink duration. |
| Amplitude | Local pre-blink level minus minimum opening | A downward gaze can lower both levels. |
| Reopening velocity | Change in aperture divided by elapsed time during the rise | Derivatives amplify jitter; image scale and smoothing affect units. |
| Blink rate | Completed events per valid minute | At low coverage a small count is unstable; show numerator and exposure. |
| Tail and trend | Longest ongoing closure, duration quantiles, change from baseline | A mean hides rare events. A quantile based on two blinks is not robust. |

**Causality trap:** You cannot know at onset that a closure will be short. Keep ongoing duration separately from completed blinks. If publishing a blink-excluded statistic, label it provisional or delay it explicitly. A centred smoother uses future samples.

**Evidence:** [Wilkinson et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3836343/) evaluated closure dynamics against vigilance-task errors, not on-road crash risk. [RLDD](https://arxiv.org/abs/1904.07312) uses blink duration, amplitude, opening velocity and frequency. Try the [timestamp replay](../06-Interview-Lab/README.md) before moving on.
