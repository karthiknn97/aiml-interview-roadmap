# Gaze, eyelids and calibration

**Head direction is not gaze.** A driver can glance toward a mirror without turning their head. Estimate a gaze vector and confidence, not just yaw. Declare the origin, frame and sign: some datasets use a vector pointing toward the eye rather than away from it.

```text
eye crops + face context -> gaze direction -> rotate into camera frame
eye centre + direction   -> ray            -> screen intersection or cabin zone
```

**Ray-plane example:** For eye centre `o`, direction `g`, point `p` on a plane and normal `n`, the intersection is `o + t*g` with `t = dot(n,p-o)/dot(n,g)`. Reject near-parallel rays and `t <= 0`. At 60 cm, a 5-degree error near the screen centre is about `60 * tan(5 degrees) = 5.25 cm`. A good mean angular error may still confuse adjacent zones.

**Blink baseline:** Number six eyelid landmarks around one eye starting at the outer corner. With corners 1 and 4, `EAR = (dist(2,6) + dist(3,5)) / (2 * dist(1,4))`. Calibrate against an open-eye baseline. A missing eye, strong reflection or tiny denominator is unknown, not closed. EAR is not itself a percent-closure measurement.

**Evaluation:** Report angular error from the normalized dot product, per-zone confusion and unknown rate. Separate person-independent results from calibrated results. Split by driver before sampling frames. Test bright reflections, head turns, night illumination and different eyewear.

**Visual walkthrough:** [Gaze direction versus screen position](https://roboflow.com/blog/gaze-direction-position). For additional benchmarks see the [gaze estimation reading list](https://github.com/cvlab-uob/Awesome-Gaze-Estimation).

**Compare four tasks:** [MPIIGaze](https://arxiv.org/abs/1711.09017) studies everyday laptop use. [iTracker](https://arxiv.org/abs/1606.05814) targets a screen point on mobile devices. [ETH-XGaze](https://arxiv.org/abs/2007.15837) covers extreme head and gaze angles; use the [capture setup](https://ait.ethz.ch/xgaze) to see the difference. [L2CS-Net](https://arxiv.org/abs/2203.03339) predicts gaze angles. Explain why screen error in cm cannot be compared directly to angular error in degrees.
