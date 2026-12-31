# 3D body pose and mesh recovery

```text
2D joints over time -> lift to root-relative 3D joints -> check bone lengths
image features      -> pose + shape + camera          -> mesh -> project to 2D
calibrated views    -> match people across cameras   -> triangulate -> refine
```

**Why can a good overlay be wrong?** In `u = fx * X/Z + cx`, doubling X and Z leaves u unchanged. The same applies to Y. A skeleton can also bend toward or away from the camera. Temporal priors narrow plausible solutions but do not create metric scale. A calibrated baseline or known scene dimensions supply extra evidence.

**SMPL in four steps:** Start with a template, add shape-dependent offsets, compute joint locations and apply pose-dependent corrective offsets. Blend the articulated joint transforms at each vertex using skinning weights. Pose is not body shape. A common setup has 24 rotations including global orientation and 10 shape coefficients; check the implementation and joint regressor. SMPL-X also models hands and expressive faces.

| Question | Metric | What it can hide |
|---|---|---|
| Are the joints close? | MPJPE: mean Euclidean joint error, often in mm | Root alignment removes translation error. Specify the protocol. |
| Is the pose right up to a similarity transform? | PA-MPJPE: align translation, rotation and scale first | Wrong global orientation and scale. |
| Does the surface fit? | PVE: mean corresponding vertex distance | Requires matching topology and an explicit alignment convention. |
| Does motion look stable? | Joint acceleration error, foot slip, trajectory drift | Framewise errors alone miss jitter and sliding. |

**Interview drill:** PA-MPJPE improves but the person floats above the floor. Check camera extrinsics, global translation, scene scale and foot contacts. Evaluate world-space error separately. Do not compare numbers across different joint sets or root conventions.

## Five comparisons worth drawing

Start with [illustrated body models](https://flecart.github.io/notes/parametric-human-body-models/) and the [human modelling overview](https://arxiv.org/abs/2406.19290). Use the [3D pose and mesh survey](https://arxiv.org/abs/2402.18844) as a reference rather than reading every paper in order.

1. **What is learned?** Compare [SMPL](https://institute-tue.ellis.eu/publications/smpl-2015), [SMPL-X](https://arxiv.org/abs/1904.05866) and [STAR](https://arxiv.org/abs/2008.08535). Look for which vertices move when one joint bends. [AMASS](https://arxiv.org/abs/1904.03278) puts motion datasets into a common representation.
2. **What does time add?** [VideoPose3D](https://arxiv.org/abs/1811.11742) uses temporal convolutions. [PoseFormer](https://arxiv.org/abs/2103.10455), [MixSTE](https://arxiv.org/abs/2203.00859) and [PoseFormerV2](https://arxiv.org/abs/2303.17472) make different choices about joint and frame attention. [MotionBERT](https://arxiv.org/abs/2210.06551) asks what noisy motion can teach before fine-tuning.
3. **Fit or regress?** [HMR](https://arxiv.org/abs/1712.06584) versus [SPIN](https://arxiv.org/abs/1909.12828). For partial visibility read [PARE](https://arxiv.org/abs/2104.08527); for crop location read [CLIFF](https://arxiv.org/abs/2208.00571). Compare [4DHumans](https://arxiv.org/abs/2305.20091) and [TokenHMR](https://arxiv.org/abs/2404.16752) for tracking versus pose priors.
4. **What if the camera moves?** Compare camera motion and foot contacts in [WHAM](https://arxiv.org/abs/2312.07531), SLAM in [TRAM](https://arxiv.org/abs/2403.17346) and gravity alignment in [GVHMR](https://arxiv.org/abs/2409.06662).
5. **What does a second view buy?** Contrast [learnable triangulation](https://arxiv.org/abs/1905.05754) with [VoxelPose](https://arxiv.org/abs/2004.06239). For a real application compare [OpenCap](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011462) with its [monocular variant](https://arxiv.org/abs/2603.24733).

**Code drill:** In [MMPose's metric implementation](https://mmpose.readthedocs.io/en/latest/_modules/mmpose/evaluation/metrics/simple_keypoint_3d_metrics.html), find where the alignment mode is chosen. Test translation, scale and rotation separately on a synthetic skeleton. [MMHuman3D](https://github.com/open-mmlab/mmhuman3d) provides a larger toolbox.
