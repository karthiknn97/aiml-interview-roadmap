# 4. From eyelid observations to a causal model

[Study path](../README.md) | [Next: validation](../05-Validation/README.md)

**Design constraint:** At capture time `t`, use only measurements available through `t`. Preserve a separate path for an ongoing closure; waiting for the blink to end or for a minute-long window to fill would delay evidence.

## A model ladder, not a leaderboard

| Baseline | Input and objective | Choose it when | Test that could disprove its value |
|---|---|---|---|
| Explicit features + logistic regression or boosted trees | Trailing closure fraction, coverage, duration statistics, velocities, pose and valid sample counts | Data are small and traceability matters | Remove the eye features. If accuracy stays high, investigate driver, clock or background shortcuts. |
| Event GRU or hierarchical LSTM | Completed blinks with duration, amplitude, reopening velocity, rate and elapsed time | Event order and spacing matter; [RLDD](https://arxiv.org/abs/1904.07312) provides a baseline | Insert a long closure with no completed blink. Does the separate continuous path still capture it? |
| Causal temporal convolution (TCN) | Aperture, validity masks, pose and elapsed time on a regular grid | Predictable memory and parallel training are useful | Compare against shuffled traces and a single timescale, matching available history. |
| Compact video encoder + causal attention | Eye and face clips, masks and timestamps | A scalar gap loses relevant motion or context | Mask background, compress the input, and test an unseen camera. Inspect startup and p95 timing. |
| Multi-task or mixture-of-experts model | Separate outputs for quality, eye state and sleepiness, optionally other measured signals | There is independent supervision for the extra tasks | Compare to the same backbone without auxiliary losses; measure missing-modality behaviour. |

**Two helpful papers:** [Massoz et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165048/) jointly studied 5, 15, 30 and 60 second decisions with reaction-time supervision. Those are experimental windows, not mandated warning delays. [VDMoE](https://arxiv.org/abs/2410.21086) explores RGB video, regional facial cues and remote photoplethysmography in a simulator. A colour-derived pulse feature does not automatically transfer to a monochrome NIR sensor.

## Draw the receptive field

For stride-one causal layers with one convolution per layer, kernel width `k` and dilations `d_i`, the receptive field is `R = 1 + (k-1) * sum(d_i)`. Two convolutions per block change the sum. At 10 Hz with `k=3` and dilations `1,2,4,8,16`, `R=63` samples spanning 6.2 seconds. It cannot see a complete minute unless it receives pooled history or more context.

**Practical compromise:** Extract rapid eyelid changes at the native capture rate. Send short-interval features to a slower trend model while preserving duration, extrema, visibility and counts. A simple average before decimation may erase a short closure. A causal convolution requires left padding only; a bidirectional model is an offline comparator, not a streaming result.

## Training and inference contract

- **Dense supervision:** Train aperture regression only on measurable eyes. Train visibility on both observable and unobservable examples. Keep genuinely closed but visible eyes in the training set.
- **Sparse supervision:** For ordinal `y` in 1-9, one option is eight ordered probabilities `q_k = P(y > k)` with non-increasing `q_k`. Use binary targets `1[y > k]` at labelled times. Then `E[y] = 1 + sum(q_k)` and `P(y >= 8) = q_7`. A mean of 7 is not a probability.
- **Calibration:** Fit probability calibration on held-out drivers using the intended class prevalence. Compare reliability plots and Brier scores across conditions. Do not tune on the final test set.
- **Missing input:** Pass masks and elapsed time explicitly. Reset persistent state on driver changes; declare the gap policy for short interruptions. Track prediction age. A repeated last frame is not fresh evidence.
- **Context:** Treat yawns, nods and gaze as supporting cues. Speaking resembles yawning, rough roads induce head movement, and distraction need not imply sleepiness. Run each cue alone and then with eyes, holding the split fixed.

**Latency drill:** Model inference takes 20 ms, but a centred 31-frame smoother at 30 fps needs 15 future frames: 500 ms of lookahead alone. Measure exposure, queueing, preprocessing, inference, smoothing and decision persistence on the target device. Report time to first valid estimate separately from steady-state latency.

**Read critically:** [Perkins et al., implementation challenges](https://arxiv.org/abs/2109.08355) and [Fu et al., survey](https://arxiv.org/abs/2408.12990). When comparing two reported scores, first match the reference label, temporal unit, subject split and future information allowed.
