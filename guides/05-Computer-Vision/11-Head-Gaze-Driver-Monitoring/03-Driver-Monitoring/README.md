# Driver monitoring: design an evaluation, not just a classifier

**Deep dive:** [Camera-based drowsiness detection](../04-Camera-Drowsiness/README.md) covers eyelid dynamics, camera quality, datasets, temporal models, automotive validation and a runnable replay exercise.

```text
timestamped video -> visibility and quality checks -> face / head / eyes / hands
                  -> time-aligned observations -> event logic -> reviewable output
```

**Keep the targets separate.** Gaze away from a defined zone, prolonged eye closure, observable hand position and sensor unavailability are different signals. A driver looking forward is not necessarily attentive. A hand near the wheel does not prove physical contact.

**Worked example:** Over a 60-second window, 12 seconds are unobservable. Of the remaining 48, 6 seconds meet the chosen eyelid closure criterion. The observed closed-time fraction is `6/48 = 12.5%` with `48/60 = 80%` coverage. Counting missing frames as open would give 10%. Define the PERCLOS variant, closure threshold, blink policy, time weighting and minimum coverage before comparing systems. These numbers illustrate arithmetic, not warning thresholds.

| Stress case | What to measure |
|---|---|
| Sunglasses, glare or camera obstruction | Coverage, false confident predictions and time to report unavailable. |
| Mirror checks versus longer off-road glances | Event precision and recall, onset delay, confusion by zone and duration. |
| Dropped frames or thermal throttling | Timestamp gaps and p95 capture-to-output latency, not just network runtime. |
| New driver, seat position or camera | Driver- and vehicle-disjoint performance, worst-slice error and confidence calibration. |

**Interview drill:** A frame classifier scores 99% but produces frequent nuisance alerts. Replay complete held-out drives with timestamps. Merge contiguous predictions into events, match each event at most once, and report false alerts per driving hour, missed events, detection delay and unavailable time. Tune only on validation drives. Do not infer production safety or regulatory compliance from benchmark accuracy.

**Evidence to bring to a design interview:**

- [Drive&Act](https://www.driveandact.com/) illustrates fine-grained in-cabin activities. Decide which questions the labels can answer before treating them as ground truth for distraction.
- Compare the scope of EU [2021/1341 on drowsiness and attention warning](https://eur-lex.europa.eu/eli/reg_del/2021/1341/oj/eng) and [2023/2590 on advanced distraction warning](https://eur-lex.europa.eu/eli/reg_del/2023/2590/oj/eng). Check applicability and current amendments separately.
- [Euro NCAP protocols](https://www.euroncap.com/en/for-engineers/protocols/safe-driving/) are consumer assessment materials, not EU type approval law. Always name the protocol version and assessment year.
