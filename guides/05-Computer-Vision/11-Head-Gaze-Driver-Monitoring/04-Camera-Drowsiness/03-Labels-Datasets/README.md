# 3. Choose the label before the model

[Study path](../README.md) | [Next: temporal models](../04-Temporal-Models/README.md)

**Question to ask first:** Are we detecting a visible eye closure now, estimating subjective sleepiness over the previous interval, or forecasting a future performance lapse? They need different labels, clocks and metrics.

| Reference | What it measures | What it cannot establish by itself |
|---|---|---|
| Frame or interval annotations | Visible eyelid state, onset, reopening, visibility | Whether the person fell asleep or felt sleepy |
| Karolinska Sleepiness Scale (KSS) | A person's ordinal 1-9 self-rating at specified times | Exact microsleep onset, or equally spaced differences between levels |
| Observer-rated sleepiness | Behaviour apparent to a human rater | An independent physiological measure. The observer may rely on the same visual features as the model. |
| Psychomotor vigilance task (PVT) | Reaction times and lapses during a task | Continuous road-driving performance |
| EOG / EEG with a scoring protocol | Eye movements / electrical brain activity | A perfectly aligned reference without clock synchronization, artifact review and explicit scoring rules |
| Lane or steering changes | Driving performance in context | A unique cause: road geometry, driver assistance and distraction also affect these signals |

**Reality check:** [Anund et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0064782) compared ratings, EOG and driving measures on real roads with 24 participants. Observers predicted only 16% of changes in KSS in that study. Group association does not guarantee that a rating follows each driver's transitions.

## Dataset decision table

| Resource | Best question to ask | Main limitation or audit |
|---|---|---|
| [DROZY](https://www.drozy.ulg.ac.be/) | Can NIR eyelid dynamics track PVT lapses or KSS? Fourteen participants; timestamps, PSG, PVT and landmark data. | Lab task, not road driving. Some tests run at 15 rather than 30 fps. Inspect missing tests and interpolation indices. The site distinguishes encoded video from omitted raw images. |
| [UTA-RLDD](https://arxiv.org/abs/1904.07312) and [baseline code](https://github.com/rezaghoddoosian/Early-Drowsiness-Detection) | Can RGB blink sequences distinguish alert, low-vigilance and drowsy clips? About 30 hours from 60 people. | Indoor self-recordings, not a fleet trial. A clip class is not a dense event label. Check whether the low-vigilance class collapses into its neighbours. |
| [NTHU-DDD study](https://arxiv.org/abs/1910.09722) | Which eyewear, illumination and simulated behaviours break a system? | Acted signs may be exaggerated. Good performance need not transfer to gradual natural sleepiness. |
| [FatigueView](https://doi.org/10.1109/TITS.2022.3216017) | How sensitive is recognition to camera viewpoint? | Keep synchronized views of a recording together. A different camera on the same person is not an unseen-driver test. |
| [UL-DD publication](https://www.nature.com/articles/s41597-025-06540-1) and [preprint](https://arxiv.org/abs/2507.13403) | How well does a camera-only trajectory follow ratings in 40-minute simulator sessions? Nineteen subjects, KSS every four minutes. | Ten ratings per complete session, not thousands of independent labels. Do not use simulator telemetry at inference when claiming camera-only performance. |
| [VTD](https://arxiv.org/abs/2412.04888) | Does adding tactile information help compared with the same video model? | The fatigue and takeover experiments are different tasks. Evaluate the camera branch separately. |

These are study references, not rights to use recordings, identities or weights. Obtain permission under each dataset's terms. Start with synthetic traces before handling participant data.

## Build a leakage-resistant experiment

1. **Define the target clock.** For a rating at `t`, document whether it describes an interval ending at `t` or current status. Align camera and reference clocks using synchronization events. Exclude rating prompts from input if they reveal the target.
2. **Split first.** Group by participant across sessions, views and derived crops. Split before generating overlapping windows. Reserve unseen cameras or sites for a separate transfer test. With few participants, tune in inner grouped folds and report outer held-out participants.
3. **Align labels conservatively.** At 30 fps a four-minute interval has 7,200 frames, not 7,200 independent KSS observations. Pool the preceding features once per rating or use weak supervision. Do not interpolate the next rating into an online input.
4. **Separate detection from forecasting.** For a forecast at `t` with horizon `H`, allow inputs only through `t`. Score a new event in `(t,t+H]`, exclude already-active events as declared, and censor windows without enough follow-up. Report lead time as well as misses.
5. **Look for shortcuts.** Compare full-face, eye-only, background-only and time-since-start baselines. Shuffle temporal order within clips as an ablation. If the score barely changes, the model may use appearance or session context rather than movement.

**Interview trap:** Labels generated by `EAR < threshold` let you test how well a network imitates that rule. They do not validate sleepiness. Keep an independently labelled subset and measure annotator disagreement before attributing every error to the model.
