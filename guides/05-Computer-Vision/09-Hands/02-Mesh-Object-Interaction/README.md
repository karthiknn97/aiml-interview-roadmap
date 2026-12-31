# Hand mesh, two hands and object contact

**Joints or surface?** Landmarks are enough for finger angles. A grasp also needs surface geometry, contact and relative hand-object position. A low wrist-aligned joint error does not prove the fingers touch the object.

| Representation | Prediction | Interview pitfall |
|---|---|---|
| Keypoints | Sparse joint positions or heatmaps | Many finger surfaces and rotations fit the same joints. |
| MANO | Articulated pose and hand shape driving a skinned mesh | The usual 16 skeletal joints include the wrist. A 21-point evaluation often adds five fingertip vertices and reorders joints. |
| Two hands plus object | Separate poses and shapes in one frame, object pose or surface | Aligning each hand independently removes the relative displacement you need to evaluate. |

**Reconstruction objective:** Combine confidence-weighted reprojection, 3D supervision where available, a pose prior and temporal consistency. Add contact terms only where contact is supported. Penalizing separation everywhere makes the mesh stick to the object. Check penetration independently.

**Example:** Both hands are reconstructed perfectly in their own wrist frames, but the predicted right wrist is 8 cm too far from the left. Root-relative MPJPE can still be zero. Report relative wrist error, fingertip-to-surface distances, penetration and object-relative error alongside it. Split evaluation by unseen objects as well as unseen people.

**Read by design choice:**

- **Representation:** [MANO](https://arxiv.org/abs/2201.02610) versus [I2L-MeshNet](https://arxiv.org/abs/2008.03713). Compare a parametric prior with per-axis likelihoods. For scale and latency contrast [HaMeR](https://arxiv.org/abs/2312.05251) with [MobRecon](https://arxiv.org/abs/2112.02753).
- **Occlusion:** [Hand4Whole](https://arxiv.org/abs/2011.11534) uses body context. [ACR](https://arxiv.org/abs/2303.05938) and [InterWild](https://arxiv.org/abs/2303.13652) focus on two hands.
- **Contact:** Contrast the annotation setup in [HO-3D](https://arxiv.org/abs/1907.01481), articulated objects in [ARCTIC](https://arxiv.org/abs/2204.13662) and first-person multi-view tracking in [HOT3D](https://arxiv.org/abs/2411.19167).
