# Facial landmarks, 3D shape and expression

**Draw the distinction:** A detector locates a face. A landmark model locates semantic points. A dense mesh estimates a surface. A fitted face model separates identity-dependent shape, expression and pose. None of these directly measures a person's emotional state.

| Output | Useful for | Failure to test |
|---|---|---|
| Sparse landmarks | Eye alignment and head pose | An apparent jaw contour moves across the surface as yaw changes. |
| Dense landmarks | Eyelid and mouth motion | Occluded points can be plausible predictions rather than observations. |
| Parametric mesh | Reprojection under a new pose | Camera scale, expression and identity shape can compensate for one another. |
| Action units | Observable facial movements | Multiple movements can co-occur. Do not force one mutually exclusive class. |

**Metric:** NME is mean landmark distance divided by a declared reference length. A 3-pixel error is 5% of a 60-pixel eye separation but 2% of a 150-pixel box width. Do not compare results without checking the denominator, landmark subset and visibility rules.

**Fit a face:** Predict shape and expression coefficients, articulate the jaw and neck, project through a camera and compare the rendered and observed landmarks. Weight confident observations more heavily. For video, share identity shape across frames, but let pose and expression vary.

**Interview drill:** A face mesh jitters during speech. Compare stable nose-bridge motion with lip motion after compensating for head pose. Smooth rigid pose separately from expression. Measure lag on rapid blinks as well as stationary jitter.

## Choose a reading path

| Goal | Start visually | Compare |
|---|---|---|
| Localize points | [Face Landmarker outputs](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) and [STAR loss diagrams](https://docsaid.org/en/blog/papers/face-analysis/star-loss) | [FAN](https://arxiv.org/abs/1703.07332) heatmaps, [PFLD](https://arxiv.org/abs/1902.10859) regression and [STAR](https://arxiv.org/abs/2306.02763) for ambiguous contours. Check [correlated errors](https://arxiv.org/abs/1911.10576), not only average NME. |
| Recover shape | [FLAME](https://flame.is.tue.mpg.de/) and [illustrated DECA notes](https://zhangtemplar.github.io/deca/) | [3DMM survey](https://arxiv.org/abs/1909.01815), [3DDFA-V2](https://arxiv.org/abs/2009.09960) for video alignment, [DECA](https://arxiv.org/abs/2012.04012) for detail, [MICA](https://arxiv.org/abs/2204.06607) for scale and [DAD-3DHeads](https://arxiv.org/abs/2204.03688) for dense evaluation. |
| Handle ambiguous labels | [Expression taxonomy](https://github.com/wangyanckxx/SurveyFER) and [survey](https://arxiv.org/abs/2408.15777) | [AffectNet](https://arxiv.org/abs/1708.03985) versus [AffectNet+](https://arxiv.org/abs/2410.22506), [label distributions](https://arxiv.org/abs/2209.10448) and [action units](https://arxiv.org/abs/2204.11053). Compare annotator disagreement with model uncertainty. |
| Model expression and motion | [EMOCA](https://arxiv.org/abs/2204.11312) versus [SMIRK](https://arxiv.org/abs/2404.04104) | Contrast the motion fields in [First Order Motion Model](https://arxiv.org/abs/2003.00196), implicit keypoints in [LivePortrait](https://arxiv.org/abs/2407.03168) and rigged points in [GaussianAvatars](https://arxiv.org/abs/2312.02069). |
