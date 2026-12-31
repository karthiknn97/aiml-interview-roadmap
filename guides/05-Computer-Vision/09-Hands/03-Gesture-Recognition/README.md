# Static gestures and dynamic sequences

**Start with a measurable task:** Detect one pinch event, not every frame in which the fingers are touching.

```text
open -- gap below close threshold for a dwell time --> pinched (emit once)
pinched -- gap above a larger release threshold --> open
unreliable landmarks --> unknown (do not emit)
```

Use `gap = distance(thumb tip 4, index tip 8) / distance(index base 5, little base 17)`. Require a reliable denominator. For a palm width of 80 pixels, a 12-pixel gap is 0.15. The same normalized gap at 40 pixels is only 6 pixels, so pixel noise matters more.

| Problem | First baseline | Real failure to test |
|---|---|---|
| Static hand shape | Joint angles + small classifier | Mirroring and unfamiliar hands. |
| Swipe or wave | Timestamped trajectories + causal temporal convolution | Wrist-centering every frame can erase the swipe. Preserve the global wrist trajectory. |
| Two-hand command | Per-hand features + relative wrist motion | Switched IDs, a temporarily missing hand. |
| Continuous signing | Sequence model with hands, body and facial cues | Isolated gesture labels do not capture language, non-manual cues or coarticulation. |

**Interview drill:** A classifier is 99% accurate yet triggers constantly. Measure false triggers per hour of ordinary motion, missed events and onset-to-trigger p95. Include long no-gesture recordings, near-miss gestures and person-disjoint splits. Tune thresholds on validation, not the test set.

**Reading path:** [On-device gesture recognition](https://arxiv.org/abs/2111.00038) -> [gesture survey](https://arxiv.org/abs/2501.11992) -> [WLASL word-level recognition](https://arxiv.org/abs/1910.11006). For a different objective, compare recognizing an observed sequence in [Ego4D](https://arxiv.org/abs/2110.07058) with forecasting future hand motion in [EggHand](https://arxiv.org/abs/2605.07642).
