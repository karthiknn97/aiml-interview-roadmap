# 1. What can the camera actually see?

[Study path](../README.md) | [Next: blink dynamics](../02-Blinks-PERCLOS/README.md)

**Start with two outputs per eye:** `visibility` (is this measurement usable?) and `aperture` (how open is the eye?). A recognisable closed eyelid can be high quality. A dark lens hiding the eye cannot.

## From cabin image to measurement

| Stage | Design choice | Diagnostic |
|---|---|---|
| Capture | Record exposure midpoint or capture timestamp, sequence ID and camera mode. Keep inference completion time separate. | Plot actual frame intervals and exposure across tunnels and direct sunlight. |
| Select driver | Associate the face with the driver seat and track it over time. Reset temporal history after a track change. | Introduce a passenger leaning into view. Never transfer a previous track's baseline. |
| Stabilize | Undo crop rotation and scale using stable facial anchors. Preserve the original pose and crop transform. | Check whether the crop follows the moving eyelid and artificially cancels its motion. |
| Estimate | Predict left/right aperture, visibility and uncertainty. Compare with annotated eye crops. | Plot error by native eye width, pitch, yaw, eyewear and illumination. |
| Fuse | Declare how both eyes, one eye, disagreement and missing observations are handled. | Replay one-sided glare, winks, head turns and valid bilateral closure separately. |

**RGB versus near-infrared (NIR).** RGB carries colour cues but depends on cabin light. Active NIR can improve night visibility. Solar IR, lens coatings, reflections and sensor saturation can still obscure the eyelids. A narrow optical filter can suppress some ambient light, not recover blocked photons. Assess sensor noise, motion blur, contrast and eyewear transmission on actual hardware. Treat illuminator eye safety as a separate qualified hardware assessment.

**Resolution check:** A 1-pixel error in lid separation is 25% of a 4-pixel opening but 6.25% of a 16-pixel opening. Upsampling the crop to 224 pixels does not restore the lost detail. During annotation review, inspect the native image too.

## Three estimators to compare

1. **Landmarks:** With six points around the eye, corners `p1,p4` and opposed lid pairs `p2,p6` and `p3,p5`, compute `EAR = (d26 + d35) / (2*d14)`. Use Euclidean distances in the same pixel coordinate system. A normalized x scales with image width and y with height; undo that anisotropy first. Reject tiny denominators. Landmark indices vary by model.
2. **Eye-crop CNN:** Predict open, partially closed and closed, plus a separate visibility head. Use a distribution or an ordinal loss for ambiguous boundaries. A classifier giving `P(closed)=0.8` is **not** measuring an eyelid that is 80% closed.
3. **Lid contours or segmentation:** Estimate a continuous gap or an occluded fraction of a defined reference. More annotation work, but easier to audit geometry. A missing pupil is not sufficient evidence of closure.

**Calibration example:** With reliable open and closed EAR anchors of 0.30 and 0.05, an observed 0.10 gives `(0.10-0.05)/(0.30-0.05) = 0.20` normalized openness. That is a proxy, not a measured pupil diameter. Check the relationship against human aperture annotations across pose. Reject collapsed anchor ranges. Compare a fixed population baseline with session-local adaptation using only reliable, past observations. An always-updating baseline can gradually normalize away drooping lids.

| Observation | Plausible alternative | Test |
|---|---|---|
| Both ratios fall as pitch changes | Looking at the instrument cluster | Compare lid motion relative to a pose-matched open reference. |
| One eye appears closed for several seconds | Temple occlusion, wink or reflection | Inspect the other eye and visibility. Mark bilateral evidence unavailable if required. |
| Both eyes disappear with a bright crop | Saturation | Check clipped pixels and landmark instability; do not synthesize a closure. |
| Closed labels coincide with face loss | Quality model rejects real closures | Audit recall of **visible closed** eyes and coverage conditional on true state. |

**Read visually:** [MediaPipe face geometry](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) for the front end; [Xiong et al., blink detection review](https://pmc.ncbi.nlm.nih.gov/articles/PMC11784707/) for the method taxonomy; [condition-adaptive driver video model](https://arxiv.org/abs/1910.09722) for the role of illumination and glasses. None alone validates drowsiness detection in a vehicle.
