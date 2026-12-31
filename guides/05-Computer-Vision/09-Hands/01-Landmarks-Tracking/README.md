# Hand landmarks and tracking

**Draw the 21 landmarks.** In the [MediaPipe diagram](https://chuoling.github.io/mediapipe/solutions/hands.html), landmark 0 is the wrist. Each finger is a chain ordered from base to tip.

```text
thumb     1 --  2 --  3 --  4
index     5 --  6 --  7 --  8
middle    9 -- 10 -- 11 -- 12
ring     13 -- 14 -- 15 -- 16
little   17 -- 18 -- 19 -- 20
```

**Pipeline:** Detect palms, extract rotated crops, regress landmarks and handedness, then derive the next crop from stable landmarks. Re-detect after tracking loss. A palm is less deformable than the full hand. Test mirrored camera previews separately from the actual model input.

**Normalize for a gesture classifier:** Subtract the wrist. Divide by palm width, e.g. the distance from 5 to 17, provided it is reliable. Build an axis toward 9 and a second perpendicular axis from the palm span. If the palm is edge-on and the axes collapse, mark the sample uncertain. Keep absolute orientation as a separate input if the gesture depends on it.

**Debug drill:** Two hands cross and swap IDs. Associate tracks using predicted wrist motion, hand scale and landmark geometry. Use handedness as soft evidence, not a unique identifier. Compare ID switches, reacquisition delay and fingertip jitter. Never treat wrist-relative depth as an absolute camera distance.

**Reading path:** Start with the pipeline diagram in [MediaPipe Hands](https://arxiv.org/abs/2006.10214). Compare [RGB and depth approaches](https://arxiv.org/abs/1903.01013), then study [annotation strategies](https://arxiv.org/abs/2206.02257). Use [FreiHAND](https://arxiv.org/abs/1909.04349) for single hands and [InterHand2.6M](https://arxiv.org/abs/2008.09309) for mutual occlusion.
