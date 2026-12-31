# 5. Validate the warning system, not just the network

[Study path](../README.md) | [Next: mock interview and replay](../06-Interview-Lab/README.md)

## Pick a unit of evaluation

| Unit | Report | Check alongside it |
|---|---|---|
| Eye / frame | Visibility confusion matrix, aperture error, precision and recall for visible closures | Error by eye resolution, gaze, eyewear, pitch, NIR/RGB and day/night. Count missing closed eyes. |
| Blink / continuous closure | One-to-one event precision and recall, onset and offset error, duration error | Split events, merged events and left/right censoring. |
| Ordinal rating | Per-driver MAE, weighted kappa, confusion between adjacent levels | Marginal label distribution and a constant baseline. A KSS report is not a frame label. |
| Drowsy episode | Miss rate, event recall, alert precision and delay among detected episodes | Undetected episodes and time unavailable. Separate ongoing detection from forecasting. |
| Drive | False alerts per driving hour, coverage, longest blind interval, p95 end-to-end latency | False alerts per observable hour too; suppressing all outputs should not look good. |

**Specify matching before scoring.** For an internal evaluation, define reference intervals independently. Merge adjacent predicted positives into alert episodes using a declared reset policy. Match alerts to references one-to-one within a predefined tolerance. If matches overlap, define a deterministic assignment rule. Count duplicate unmatched alerts as nuisance alerts unless a declared policy groups them. Never tune the tolerance after inspecting test predictions. A regulatory protocol may use another rule.

## Worked interview case

In 20 hours of driving, there are 10 reference episodes. The system emits 12 alerts. Eight match distinct episodes. Two references are missed, one during a blackout. Only 16 hours have usable camera evidence.

| Metric | Result |
|---|---|
| End-to-end recall | `8/10 = 80%` |
| Conditional recall if exactly one reference is wholly unobservable | `8/9 = 88.9%` (report both, not just this one) |
| Alert precision | `8/12 = 66.7%` |
| False alerts per driving hour | `4/20 = 0.20` |
| False alerts per observable hour if all four occurred then | `4/16 = 0.25` |
| Time coverage | `16/20 = 80%` |

**How confident are you?** Resample drivers with their complete drives, not individual frames. Report subject-macro and pooled results. With zero false alerts in 20 hours, a simple stationary Poisson model gives a one-sided 95% upper rate of `-ln(0.05)/20 = 0.150 per hour`, not zero. Clustered errors and a narrow test population undermine that model.

## Automotive protocol reading guide

These are document-specific study notes, not legal advice, universal thresholds or a compliance determination. Check applicable amendments, vehicle category and assessment year before use.

| Source and location | What to take away |
|---|---|
| [EU 2021/1341](https://eur-lex.europa.eu/eli/reg_del/2021/1341/oj/eng), Annex I, Part 1, 2.3 and 3.3 | DDAW includes privacy requirements and analysis of other vehicle systems. The cited text requires warning at a level equivalent to KSS 8 or above and permits warning at 7. This is **not** a camera confidence threshold or proof that a camera-only prototype qualifies. |
| Same regulation, Part 2, 5.1.2-5.1.5 | The KSS validation route discusses approximately five-minute ratings covering the preceding interval, with qualifications, and a specific warning-matching rule. A previous or next rating of at least 7 can matter for a true positive. Do not substitute a frame ROC. |
| [Euro NCAP Driver Engagement v1.2](https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf), PDF p. 16, 1.3 | Drowsiness, microsleep, sleep and unresponsiveness are distinct assessment states. For this version, the microsleep and sleep definitions refer to 1-2 s and at least 3 s of closure respectively. These are assessment definitions, not a medical diagnosis or a complete warning algorithm. |
| [SD 201 v1.1](https://cdn.euroncap.com/cars/assets/sd_201_driver_monitoring_dossier_guidance_v11_4fbc6a9531.pdf), PDF p. 15 | Examine the denominators: false alerts averaged across hours versus true positives averaged across subjects. Compare the evidence sets, not just the numbers. |
| [SD 202 v1.2](https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf), PDF pp. 11-12 | Distinguish the impairment dossier review from scripted closure checks. Passing a scripted event does not demonstrate gradual drowsiness detection. |

[Euro NCAP's version index](https://www.euroncap.com/safe-driving/) covers consumer assessments. It is distinct from EU type approval. Keep [advanced driver distraction warning](https://eur-lex.europa.eu/eli/reg_del/2023/2590/oj/eng) separate from drowsiness even when the camera is shared.

## Release-review questions

- Does the quality gate fail more often for genuinely drowsy drivers? Report coverage by reference state, not only globally.
- Can performance be reproduced with eye visibility reduced by glasses, low sun, reflections or a changed mount? Include speech, yawns, mirror checks and face loss as negative or uncertain cases.
- Is there a documented unavailable state, timeout and recovery test? Does the evaluation include first use, driver changes and thermal frame drops?
- Are identity recognition and unnecessary raw-video storage excluded? Distinguish research consent, operational data minimization and the applicable privacy obligations.
