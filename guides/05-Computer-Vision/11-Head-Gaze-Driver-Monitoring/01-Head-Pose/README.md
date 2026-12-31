# Head pose: geometry versus regression

```text
2D landmarks + 3D template + camera model -> robust PnP -> R, t -> reprojection check
face crop -> orientation network -> rotation representation -> camera-frame rotation
```

**PnP baseline:** Pair stable nose and eye landmarks with corresponding 3D template points. Use calibrated intrinsics and matching distortion conventions. Estimate the object-to-camera transform. Inspect reprojection error and positive depth. A generic template can bias translation and orientation even when the fit looks good.

**Crop trap:** A crop beginning at `(x0,y0)` and resized by `(sx,sy)` changes the principal point to `((cx-x0)*sx, (cy-y0)*sy)` and focal lengths to `(sx*fx, sy*fy)`, before any padding. Either update the intrinsics or invert the crop on landmarks. Do not do both.

| Representation | Why use it? | Pitfall |
|---|---|---|
| Euler angles | Intuitive yaw, pitch and roll | Order, signs, wrap-around and gimbal lock. A difference from +179 to -179 degrees is 2 degrees on that circle. |
| Unit quaternion | Compact composition and interpolation | `q` and `-q` describe the same rotation. |
| 6D | Predict two vectors; normalize the first, orthogonalize and normalize the second, cross them for the third. | Nearly parallel vectors are unstable. Check row versus column conventions. |

**Evaluate:** For valid rotations in the same frame, angular error is `acos(clamp((trace(R_pred^T R_true)-1)/2, -1, 1))`. Convert radians to degrees. Report by yaw, occlusion and camera position. Separately check signed yaw bias using a known turn.

**Read next:** Draw the axes in [OpenCV's PnP diagrams](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html). Compare the angle bins and residual learning of [HopeNet](https://arxiv.org/abs/1710.00925) with the rotation loss of [6DRepNet](https://arxiv.org/abs/2202.12555). [Zhou et al.](https://arxiv.org/abs/1812.07035) explain the continuity argument behind 6D representations.
