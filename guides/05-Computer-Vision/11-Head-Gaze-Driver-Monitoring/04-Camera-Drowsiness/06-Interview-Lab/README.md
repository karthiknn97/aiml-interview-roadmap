# 6. Camera drowsiness mock interview and replay lab

[Study path](../README.md) | [Measurement definitions](../02-Blinks-PERCLOS/README.md) | [Scoring](../05-Validation/README.md)

## Give a 90-second design answer

> First I would agree on two targets: visible sustained closure and a slower sleepiness trend. I would timestamp the cabin video, track the driver seat and estimate each eye's visibility and aperture separately. I would retain ongoing closure duration even before a blink ends. For the trend, I would compare a transparent baseline using closure fraction, blink durations and reopening speed against a causal sequence model. I would expose gaps and missing data, not interpret them as alertness. I would label visible events independently of self-reported sleepiness, split by driver before windowing, and replay complete held-out drives. My operating point would trade off missed episodes, false alerts per driving hour, delay and coverage. I would test eyewear, low sun, night, gaze changes and frame drops. Finally, I would distinguish the camera component from the vehicle-level evidence required for a warning system.

## Ten follow-ups

| Question | What a strong answer includes |
|---|---|
| 1. Why not use EAR below 0.2? | EAR varies with anatomy, pitch, landmarks and camera sampling. A raw ratio of 0.2 is not 20% openness. Compare against independent annotations. |
| 2. Is one three-second closure the same as fifteen 200 ms blinks? | Equal total closed time if all count, different event structure. Keep the longest run, ongoing duration and a declared short-blink policy. |
| 3. The driver wears opaque sunglasses. Can head pose replace eyes? | It may add separately validated evidence but cannot reconstruct eyelid motion. Expose unavailable ocular data and measure the fallback separately. |
| 4. Why can the blink rate fall during a severe closure? | A closed eye produces no completed blink until it reopens. A blink-only model can go silent when continuous duration matters most. |
| 5. What if the driver starts the trip sleepy? | A baseline that assumes the first minutes are alert is biased. Compare a population prior and gated, bounded, session-local adaptation against a no-adaptation baseline. |
| 6. Can you infer drowsiness from yawning? | Yawning is nonspecific. Test speech, singing and yawning while alert. Compare incremental value at fixed false-alert burden. |
| 7. Why does a random split beat a driver split? | Identity, session background and near-duplicate windows can leak. Group first and measure the gap on previously unseen drivers. |
| 8. Can a model predict five minutes ahead? | Define a future outcome and horizon, exclude existing episodes and censor missing follow-up. A retrospective rating is not a precise onset timestamp. |
| 9. Why does the offline model beat streaming? | Audit centred filters, future frames, full-session normalization, batch statistics, skipped frames, pipeline resets and score age. Replay one frame at a time. |
| 10. How would you catch a model learning the data collection protocol? | Test background-only, timestamp-only and prompt-masked baselines. Swap or hold out devices, rooms and recording protocols. |

## Runnable lab: replay a synthetic minute

Use Python 3, no dependencies. Inputs are **supported, non-overlapping intervals**, not frames. A gap between intervals is unknown. The caller must bound each observation's validity using sensor timing; passing the entire gap as a closed interval would manufacture evidence. The exercise includes all observed closures and does not trigger any warning.

```python
from math import isfinite


def closure_stats(intervals, start, end):
    if not (isfinite(start) and isfinite(end) and start < end):
        raise ValueError("Expected a finite, positive measurement window")
    valid = closed = longest = run = 0.0
    previous_end = None
    for left, right, state in intervals:
        if not (isfinite(left) and isfinite(right) and left < right):
            raise ValueError("Expected a finite, positive interval")
        if previous_end is not None and left < previous_end:
            raise ValueError("Intervals must be ordered and disjoint")
        if state not in ("open", "closed", "unknown"):
            raise ValueError("Unrecognized eye state")
        if left != previous_end or state != "closed":
            run = 0.0
        previous_end = right
        width = max(0.0, min(right, end) - max(left, start))
        if state != "unknown":
            valid += width
        if state == "closed":
            closed += width
            run += width
            longest = max(longest, run)
    return (closed / valid if valid else None, valid / (end - start), longest)


trace = [(0, 20, "open"), (20, 22, "closed"), (22, 30, "open"),
         (42, 56, "open"), (56, 60, "closed")]
print(closure_stats(trace, 0, 60))
print(closure_stats(trace, 30, 42))
print(closure_stats(trace, 55, 59))
```

Expected tuples are `(closed fraction or None, coverage, longest observed run in seconds)`:

```text
(0.125, 0.8, 4.0)
(None, 0.0, 0.0)
(0.75, 1.0, 3.0)
```

**Change one thing at a time:** Split `(56,60)` into adjacent closed intervals `(56,58)` and `(58,60)`. The result should be identical. Now remove `(58,59)` from the observation. The longest observed run becomes 2 s, not 3 s; coverage becomes `47/60`. Represent timestamps as integer ticks when deciding whether intervals touch.

## Small portfolio experiment

Use consented data under its access terms, or keep the experiment synthetic. Pick one reference at a time. On DROZY, use PVT timing for a vigilance task; on RLDD, predict clip class. Do not pool the two target definitions as if they were identical.

1. Freeze a participant-disjoint split. Document the time alignment and how unavailable intervals enter scoring.
2. Compare a closure-only baseline, a blink-feature model, and one causal temporal model. For each, repeat with simulated frame gaps and reduced sampling.
3. Plot aperture, visibility, ongoing duration and predicted score on the same capture-time axis. Add reference markers. Inspect one miss, one nuisance alert and one correctly unavailable segment.
4. Present a one-page results table with target, participant count, coverage, task-appropriate errors, uncertainty and latency. Report event delay only if independent event timestamps exist.
