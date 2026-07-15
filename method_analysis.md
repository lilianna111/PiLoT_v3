# PiLoT vs PixelSfM: Method Analysis

## 1. PiLoT Pipeline — Step by Step

PiLoT is a render-based UAV localization system. It runs two parallel OS processes that communicate through multiprocessing queues.

### Entry Point

`run_feicuiwan.sh` calls `main.py` with `--config` (YAML), `--name` (sequence name), and `--init_euler`/`--init_trans` (initial GPS/IMU pose read from a per-sequence `.txt` file). `main.py` constructs `DualProcessTask`, calls `run()`, then `eval()`.

### Step 1 — Initialization (`DualProcessTask.__init__`)

- Reads the GT pose file via `get_init` to extract `(euler_angles, translation, origin)` in WGS84.
- Builds `query_camera` and `render_camera` (Camera objects) from config intrinsics.
- Loads all query images from disk into `self.query_list` via `read_image_list`.
- Calls `load_poses` to build a dict of all GT poses in ECEF w2c form (used only for evaluation and reset).
- Pre-fills `pose_q` with two copies of the initial pose so the render process can start immediately.

### Step 2 — Dual-Process Loop (`DualProcessTask.run`)

Two OS processes run concurrently via two multiprocessing queues:
- `pose_q`: localization → render (estimated pose for next frame)
- `task_q`: render → localization (rendered color + depth + pose)

### Step 3 — Rendering Worker (`rendering_worker`)

For each pose consumed from `pose_q`:
1. Calls `renderer.update_pose(trans, euler)` on the OSG scene graph renderer (iterates 15 times for Near/Far convergence).
2. Calls `renderer.get_color_image()` and `renderer.get_depth_image()` to get a synthetic RGB image and depth map at the current estimated pose.
3. Optionally pads the color image to a multiple of 16 (`pad_to_multiple`).
4. Pushes `(color, depth, euler, trans)` onto `task_q`.

### Step 4 — Back-Projection (`back_project` → `get_3D_samples_v3`)

Called inside `localization_worker` before each localization call. `get_3D_samples_v3` does:

1. **Seed generation**: `generate_rotvecs_cuda_sym3d` creates a 12×12 grid of (pitch, yaw) offsets (±11° in 2° steps, roll fixed at 0) centered on the *previous frame's* estimated pose (`query_euler_angles`, `query_translation`). This yields N ≈ 144 candidate poses.
2. **Batch pose construction**: `euler_angles_to_matrix_ECEF_batch_special_cuda` converts all N (pitch, roll, yaw) + (lon, lat, alt) pairs to N×4×4 ECEF c2w matrices on GPU. Y and Z columns are then negated to match the OSG screen coordinate convention.
3. **Depth back-projection**: `read_valid_depth` samples depth at M random 2D pixel locations (500 by default, sampled in `back_project`). `get_Points3D_torch_cuda` unprojects them to ECEF 3D points using the render camera's K and the render pose's R, t.
4. **Scale and origin shift**: If `mul` is set, all coordinates are scaled. The ECEF `origin` is subtracted from all 3D points and translation vectors so the optimizer works in a local coordinate frame.
5. **Centering (dd)**: The bounding-box center `dd` of the point cloud is computed. Points are shifted by `-dd`; the render pose and all candidate query poses absorb `+R @ dd` into their translation for numerical stability.
6. **w2c conversion**: All N candidate c2w poses are inverted to w2c `Pose` objects (`initial_poses_w2c`).

Returns: `(Points_3D_ECEF_origin_center [M,3], T_render [Pose], initial_poses_w2c [N Pose], dd [3])`.

### Step 5 — Feature-Metric Pose Refinement (`refine_query_pose`)

Called inside `RenderLocalizer.run_query`, which calls `BaseRefiner.refine_query_pose`:

1. Both the query image and rendered color image are zero-padded to a square via `zero_pad`.
2. `dense_feature_extraction` runs the feature network on both images, producing multi-scale feature maps and per-pixel uncertainty/weight maps.
3. `refine_pose_using_features` iterates from coarsest to finest scale. At each level:
   - Selects `F_q` (query features) and `F_ref` (render features) at that level.
   - Calls `opt.run(p3d, F_ref, F_q, T_i, qcamera_feat, T_render, rcamera_feat, W_ref_query, ...)` where `opt` is the LM optimizer.
   - The output `T_opt` [N refined poses] becomes `T_i` for the next finer scale.

### Step 6 — Candidate Selection (`refine_query_pose`, post-optimization)

1. `build_c2w_batch` converts all N optimized w2c poses back to ECEF c2w (undoes dd, mul, origin, axis flip).
2. Computes `(dR, dt)` between each candidate and the render prior pose.
3. Filters candidates by thresholds `R_thes` and `dis_thes`.
4. Picks the candidate with minimum feature cost among valid ones.
5. `pixloc_to_osg` converts the winning ECEF c2w matrix back to (pitch, roll, yaw) + (lon, lat, alt).

### Step 7 — Feedback and Output

- The winning `(euler_angles, translation)` is pushed back onto `pose_q` for the next frame's render.
- If `evaluate_XYZ_EULER_single` detects a large error, the GT pose is used instead (cheat reset for evaluation).
- Results are written to a `.txt` file; `eval()` calls `evaluate_XYZ_EULER` for final metrics.

---

## 2. PixelSfM Pipeline — Step by Step

PixelSfM refines SfM reconstructions and query localization by jointly optimizing keypoint positions and camera poses against dense CNN feature maps.

### Entry Point (`demo.py`)

`main()` calls `build_sfm_model` then `localize_query`.

### Step 1 — Feature Extraction

`extract_features.main(feature_conf, IMAGES, image_list=references, feature_path=FEATURES)` runs SuperPoint on all mapping images, storing keypoints and descriptors in `features.h5`.

### Step 2 — Pair Construction and Matching

`pairs_from_exhaustive.main(SFM_PAIRS, image_list=references)` enumerates all image pairs. `match_features.main(matcher_conf, SFM_PAIRS, features=FEATURES, matches=MATCHES)` runs SuperGlue to produce 2D-2D correspondences.

### Step 3 — PixSfM Reconstruction (`sfm.reconstruction`)

`PixSfM` wraps COLMAP incremental SfM with two additional optimization stages:

**3a. Keypoint Adjustment (KA)**
For each matched keypoint pair, the dense CNN feature at the keypoint location in one image should match the dense CNN feature at the corresponding location in the other image. KA minimizes this feature-metric cost as a per-keypoint 2D optimization (poses held fixed), producing sub-pixel accurate keypoints that are more consistent with the dense feature field.

**3b. Bundle Adjustment (BA)**
After triangulation, PixSfM runs a joint bundle adjustment that simultaneously optimizes camera poses and 3D point positions using the same feature-metric cost (rather than reprojection error). The Hessian is structured as a standard BA problem and solved with Schur complement.

The `raw_sfm` baseline disables both KA and BA (`{"KA": {"apply": False}, "BA": {"apply": False}}`), showing the improvement from PixSfM's joint optimization.

### Step 4 — Query Localization (`localize_query`)

1. Extract SuperPoint features for the query image.
2. Build query-reference pairs and run SuperGlue matching.
3. `QueryLocalizer` + `pose_from_cluster`:
   - **PnP+RANSAC**: Uses 2D-3D correspondences (query keypoints matched to map 3D points) to get an initial 6DoF pose via `pycolmap`.
   - **Query Bundle Adjustment (QBA)**: Refines the query pose (and optionally intrinsics) using the feature-metric cost against the dense feature maps of the reference images. The 3D points are held fixed; only the query pose is optimized. The `dense_features` from `sfm_outputs["feature_manager"]` provide the reference feature maps.

---

## 3. Comparison

### What is Similar

| Aspect | PiLoT | PixelSfM |
|---|---|---|
| Core cost function | Feature-metric: minimize distance between dense CNN features projected from 3D points | Feature-metric: same principle |
| Optimizer | LM (Levenberg-Marquardt) with Schur complement | LM with Schur complement |
| Multi-scale | Coarse-to-fine over feature pyramid levels | Coarse-to-fine over feature pyramid levels |
| Uncertainty weighting | Per-pixel confidence maps weight the feature cost | Per-keypoint uncertainty from the feature network |
| 3D point source | Depth map back-projection from rendered scene | COLMAP triangulation from matched keypoints |
| Pose representation | 6DoF w2c Pose (R, t) in local ECEF frame | 6DoF w2c Pose in COLMAP convention |

### What is Different

| Aspect | PiLoT | PixelSfM |
|---|---|---|
| Map representation | Implicit: an OSG 3D scene graph rendered on-the-fly | Explicit: a sparse SfM point cloud with stored descriptors |
| 3D point quality | Noisy: depth from a rendered depth buffer (geometric errors from the 3D model) | Accurate: triangulated from real multi-view images with KA-refined keypoints |
| Reference "image" | Synthetic rendered color image at the estimated pose | Real database photographs |
| Candidate poses | N ≈ 144 seeds from a grid search over (pitch, yaw) offsets | Single initial pose from PnP+RANSAC |
| Point optimization | `FeatureMetricBundleLM` jointly optimizes pose AND 3D points per candidate | QBA optimizes pose only (3D points fixed after BA) |
| Coordinate system | ECEF with WGS84 GPS input; local origin subtracted for numerical stability | COLMAP local SfM coordinate system |
| Temporal structure | Sequential video: previous frame's pose seeds the next frame's candidate grid | Single-query localization, no temporal continuity |
| Feedback loop | Render → localize → render (closed loop, pose drives next render) | Open loop: SfM map is fixed, query pose is estimated once |

### How PixelSfM's Joint Keypoint+Pose Optimization Applies to PiLoT

PiLoT's main source of error is **noisy 3D points**: the depth buffer from the OSG renderer contains geometric inaccuracies (mesh resolution, LOD artifacts, missing geometry). The back-projected `Points_3D_ECEF_origin_center` are therefore noisy, and the feature-metric optimizer must absorb this noise entirely through pose correction.

`FeatureMetricBundleLM` in `bundle_lm.py` already implements the joint pose+point Schur-complement LM step (`_schur_lm_step`). It maintains per-candidate independent point cloud copies (`p3d_batch [N,M,3]`) and simultaneously updates both the 6DoF pose increment `dT` and the 3D point increments `dP` at each iteration. The cost function (`JointFeatureCost`) computes Hessian blocks A (pose×pose [6,6]), B (pose×point [N,6,3]), C (point×point [N,3,3]) and gradients `g_T` [6], `g_P` [N,3].

**Concrete integration path:**

1. **Replace the pose-only optimizer with `FeatureMetricBundleLM`**: In `refine_pose_using_features` (the `opt.run(...)` call), switching to `FeatureMetricBundleLM.run` also returns `p3d_batch [N,M,3]` — one refined point cloud per candidate. The refined points from the winning candidate could then be used as the 3D map for the next frame instead of re-back-projecting from the depth buffer.

2. **Warm-start point clouds across frames**: Because PiLoT is sequential, the refined `p3d_batch[pose_index]` from frame t could be passed forward as the initial point cloud for frame t+1 (after transforming by the pose delta), reducing reliance on the noisy depth buffer over time. This is analogous to PixelSfM's KA stage: keypoints are iteratively refined toward the feature field.

3. **Depth as a prior, not a hard constraint**: Currently `get_3D_samples_v3` treats the depth-back-projected points as fixed inputs. With joint optimization, the depth value provides an initial 3D position but the optimizer is free to move each point to minimize the feature cost. This is exactly what PixelSfM's KA does for 2D keypoints — it treats the detector output as initialization and refines it.

4. **Point regularization**: Because rendered depth has systematic bias (mesh faces, LOD boundaries), a regularization term penalizing large `dP` deviations from the depth-back-projected position would be beneficial. This is straightforward to add inside `_schur_lm_step` as `lambda * ||dP||^2` added to the diagonal of C before inversion.

5. **Candidate pruning via point consistency**: After joint optimization, candidates whose refined point clouds have high variance (points moved far from their initial positions) are likely geometrically inconsistent and can be pruned before the `dis_thes`/`R_thes` filter in `refine_query_pose`.

The key insight is that PixelSfM's power comes from treating 2D keypoint positions as variables rather than fixed observations. PiLoT's analogous move is to treat the 3D point positions (obtained from noisy depth) as variables rather than fixed inputs — which `FeatureMetricBundleLM` already supports structurally.

### Step 1: Initialization (`DualProcessTask.__init__`)
- Loads YAML config; reads camera intrinsics and dataset paths.
- Calls `get_init(gt_pose)` to read the first-frame GPS/IMU pose (lon, lat, alt, pitch, roll, yaw) and converts it to ECEF via `WGS84_to_ECEF`.
- Calls `load_poses` to build a dict of all ground-truth poses in ECEF w2c form (used only for evaluation and reset).
- Builds `query_camera` (Camera object) and `render_camera` (Camera object for the OSG renderer).
- Pre-loads all query images via `read_image_list`.
- Seeds `pose_q` with the initial pose twice (so the render worker has something to consume immediately).

### Step 2: Dual-Process Loop (`DualProcessTask.run`)
Two OS processes run concurrently, communicating via two multiprocessing queues:
- `pose_q`: localization → render (estimated pose for next frame)
- `task_q`: render → localization (rendered color + depth + pose)

### Step 3: Rendering Worker (`rendering_worker`)
For each pose consumed from `pose_q`:
1. Calls `renderer.update_pose(trans, euler)` on the OSG scene graph renderer (iterates 15 times for Near/Far convergence).
2. Calls `renderer.get_color_image()` and `renderer.get_depth_image()` to get a synthetic RGB image and a depth map at the current estimated pose.
3. Optionally pads the color image to a multiple of 16.
4. Pushes `(color, depth, euler, trans)` onto `task_q`.

### Step 4: Back-Projection (`back_project` → `get_3D_samples_v3`)
For each frame, before calling the localizer, the localization worker calls `back_project`, which calls `get_3D_samples_v3`:

1. **Seed generation**: `generate_rotvecs_cuda_sym3d` creates a 12×12 grid of (pitch, yaw) offsets (±11° in 2° steps, roll fixed at 0) centered on the *previous frame's* estimated pose (`query_euler_angles`, `query_translation`). This yields N ≈ 144 candidate poses.
2. **Batch pose construction**: `euler_angles_to_matrix_ECEF_batch_special_cuda` converts all N (pitch, roll, yaw) + (lon, lat, alt) pairs to N×4×4 ECEF c2w matrices on GPU.
3. **Axis flip**: Y and Z columns are negated to match the OSG screen coordinate convention.
4. **Depth back-projection**: `read_valid_depth` samples depth at M random 2D pixel locations (500 by default, sampled in `back_project`). `get_Points3D_torch_cuda` unprojects them to ECEF 3D points using the render camera's K and the render pose's R, t.
5. **Scale and origin shift**: If `mul` is set, all coordinates are scaled. The ECEF origin is subtracted from all 3D points and all translation vectors so the optimizer works in a local coordinate frame.
6. **Centering (dd)**: The bounding-box center `dd` of the point cloud is computed. Points are shifted by `-dd`; the render pose and all candidate query poses absorb `+R @ dd` into their translation. This keeps the point cloud near the origin for numerical stability.
7. **w2c conversion**: All N candidate c2w poses are inverted to w2c `Pose` objects (`initial_poses_w2c`).

Returns: `(Points_3D_ECEF_origin_center [M,3], T_render [Pose], initial_poses_w2c [N Pose], dd [3])`.

### Step 5: Feature-Metric Pose Refinement (`refine_query_pose`)
Called inside `RenderLocalizer.run_query`, which calls `BaseRefiner.refine_query_pose`:

1. **Image preprocessing**: Both the query image and the rendered color image are zero-padded to a square of size `query_width`.
2. **Dense feature extraction**: `dense_feature_extraction` runs the feature network (e.g., a multi-scale CNN) on both images, producing feature maps and uncertainty/weight maps at multiple scales.
3. **Multi-scale optimization loop** (`refine_pose_using_features`): Iterates from coarsest to finest scale. At each scale:
   - Selects the feature maps `F_q` (query) and `F_ref` (render) at that level.
   - Calls `opt.run(p3d, F_ref, F_q, T_i, qcamera_feat, T_render, rcamera_feat, W_ref_query, ...)` where `opt` is the LM optimizer (see bundle_lm below).
   - The output `T_opt` (N refined poses) becomes the input `T_i` for the next finer scale.
4. **Candidate selection** (back in `refine_query_pose`):
   - `build_c2w_batch` converts all N optimized w2c poses back to ECEF c2w (undoes dd, mul, origin, axis flip).
   - Computes rotation error `dR` and translation error `dt` between each candidate and the render prior.
   - Filters candidates by thresholds `R_thes` and `dis_thes`.
   - Picks the candidate with minimum feature cost among valid ones.
5. **Pose extraction**: `pixloc_to_osg` converts the winning ECEF c2w matrix back to (pitch, roll, yaw) + (lon, lat, alt).

### Step 6: Feedback and Output
- The winning `(euler_angles, translation)` is pushed back onto `pose_q` for the next frame's render.
- If `evaluate_XYZ_EULER_single` detects a large error (reset condition), the GT pose is used instead (cheat reset for evaluation).
- Results are written to a `.txt` file; `eval()` calls `evaluate_XYZ_EULER` for final metrics.

---

## 2. PixelSfM Pipeline — Step by Step

### Entry Point (`demo.py`)
`main()` calls `build_sfm_model` then `localize_query`.

### Step 1: Feature Extraction
`extract_features.main(feature_conf, IMAGES, image_list=references, feature_path=FEATURES)` runs SuperPoint on all mapping images, storing keypoints and descriptors in `features.h5`.

### Step 2: Pair Construction and Matching
`pairs_from_exhaustive.main(SFM_PAIRS, image_list=references)` enumerates all image pairs.
`match_features.main(matcher_conf, SFM_PAIRS, features=FEATURES, matches=MATCHES)` runs SuperGlue to produce 2D-2D correspondences.

### Step 3: PixSfM Reconstruction (`sfm.reconstruction`)
`PixSfM` wraps COLMAP incremental SfM with two additional optimization stages:

**3a. Keypoint Adjustment (KA)**
Before or during triangulation, PixSfM refines the 2D keypoint positions by minimizing a feature-metric cost: for each matched keypoint pair, the dense CNN feature at the keypoint location in one image should match the dense CNN feature at the corresponding location in the other image. This is a per-keypoint 2D optimization (not pose optimization). The result is sub-pixel accurate keypoints that are more consistent with the dense feature field.

**3b. Bundle Adjustment (BA)**
After triangulation, PixSfM runs a joint bundle adjustment that simultaneously optimizes camera poses and 3D point positions using the same feature-metric cost (rather than reprojection error). The Hessian is structured as a standard BA problem (poses + points) and solved with Schur complement.

The `raw_sfm` baseline disables both KA and BA (`{"KA": {"apply": False}, "BA": {"apply": False}}`), showing the improvement from PixSfM's joint optimization.

### Step 4: Query Localization (`localize_query`)
1. Extract SuperPoint features for the query image.
2. Build query-reference pairs and run SuperGlue matching.
3. `QueryLocalizer` + `pose_from_cluster`:
   - **PnP+RANSAC**: Uses 2D-3D correspondences (query keypoints matched to map 3D points) to get an initial 6DoF pose via `pycolmap`.
   - **Query Bundle Adjustment (QBA)**: Refines the query pose (and optionally intrinsics) using the feature-metric cost against the dense feature maps of the reference images. The 3D points are held fixed; only the query pose is optimized. The `dense_features` from `sfm_outputs["feature_manager"]` provide the reference feature maps.

---

## 3. Comparison

### What is Similar

| Aspect | PiLoT | PixelSfM |
|---|---|---|
| Core cost function | Feature-metric: minimize distance between dense CNN features projected from 3D points | Feature-metric: same principle |
| Optimizer | LM (Levenberg-Marquardt) with Schur complement | LM with Schur complement |
| Multi-scale | Coarse-to-fine over feature pyramid levels | Coarse-to-fine over feature pyramid levels |
| Uncertainty weighting | Per-pixel confidence maps weight the feature cost | Per-keypoint uncertainty from the feature network |
| 3D point source | Depth map back-projection from rendered scene | COLMAP triangulation from matched keypoints |
| Pose representation | 6DoF w2c Pose (R, t) in local ECEF frame | 6DoF w2c Pose in COLMAP convention |

### What is Different

| Aspect | PiLoT | PixelSfM |
|---|---|---|
| Map representation | Implicit: an OSG 3D scene graph rendered on-the-fly | Explicit: a sparse SfM point cloud with stored descriptors |
| 3D point quality | Noisy: depth from a rendered depth buffer (no real sensor noise model, but geometric errors from the 3D model) | Accurate: triangulated from real multi-view images with KA-refined keypoints |
| Reference "image" | Synthetic rendered color image at the estimated pose | Real database photographs |
| Candidate poses | N ≈ 144 seeds from a grid search over (pitch, yaw) offsets | Single initial pose from PnP+RANSAC |
| Point optimization | `FeatureMetricBundleLM` jointly optimizes pose AND 3D points per candidate | QBA optimizes pose only (3D points fixed after BA) |
| Coordinate system | ECEF with WGS84 GPS input; local origin subtracted for numerical stability | COLMAP local SfM coordinate system |
| Temporal structure | Sequential video: previous frame's pose seeds the next frame's candidate grid | Single-query localization, no temporal continuity |
| Feedback loop | Render → localize → render (closed loop, pose drives next render) | Open loop: SfM map is fixed, query pose is estimated once |

### How PixelSfM's Joint Keypoint+Pose Optimization Could Apply to PiLoT

PiLoT's main source of error is **noisy 3D points**: the depth buffer from the OSG renderer contains geometric inaccuracies (mesh resolution, LOD artifacts, missing geometry). The back-projected 3D points `Points_3D_ECEF_origin_center` are therefore noisy, and the feature-metric optimizer must absorb this noise entirely through pose correction.

`FeatureMetricBundleLM` in `bundle_lm.py` already implements the joint pose+point Schur-complement LM step (`_schur_lm_step`). It maintains per-candidate independent point cloud copies (`p3d_batch [N,M,3]`) and simultaneously updates both the 6DoF pose increment `dT` and the 3D point increments `dP` at each iteration. The cost function (`JointFeatureCost`) computes Hessian blocks A (pose×pose), B (pose×point), C (point×point) and gradients `g_T`, `g_P`.

**Concrete integration path:**

1. **Replace the pose-only optimizer with `FeatureMetricBundleLM`**: In `refine_pose_using_features` (line 393), `opt.run(p3d, F_ref, F_q, T_i, ...)` currently returns only refined poses. Switching to `FeatureMetricBundleLM.run` would also return `p3d_batch [N,M,3]` — one refined point cloud per candidate. The refined points from the winning candidate could then be used as the 3D map for the next frame instead of re-back-projecting from the depth buffer.

2. **Warm-start point clouds across frames**: Because PiLoT is sequential, the refined `p3d_batch[pose_index]` from frame t could be passed forward as the initial point cloud for frame t+1 (after transforming by the pose delta), reducing reliance on the noisy depth buffer over time. This is analogous to PixelSfM's KA stage: keypoints are iteratively refined toward the feature field.

3. **Depth as a prior, not a hard constraint**: Currently `get_3D_samples_v3` treats the depth-back-projected points as fixed inputs. With joint optimization, the depth value provides an initial 3D position but the optimizer is free to move each point along its ray (or off it) to minimize the feature cost. This is exactly what PixelSfM's KA does for 2D keypoints — it treats the detector output as initialization and refines it.

4. **Point regularization**: Because rendered depth is not random noise but has systematic bias (mesh faces, LOD boundaries), a regularization term penalizing large `dP` deviations from the depth-back-projected position would be beneficial. PixelSfM uses the feature cost alone; PiLoT could add a depth-consistency term `lambda * ||dP||^2` to the point gradient `g_P`, which is straightforward to add inside `_schur_lm_step`.

5. **Candidate pruning via point consistency**: After joint optimization, candidates whose refined point clouds have high variance (points moved far from their initial positions) are likely to be geometrically inconsistent and can be pruned before the `dis_thes`/`R_thes` filter in `refine_query_pose`. This adds a geometric sanity check on top of the existing feature-cost-based selection.

The key insight is that PixelSfM's power comes from treating 2D keypoint positions as variables rather than fixed observations. PiLoT's analogous move is to treat the 3D point positions (obtained from noisy depth) as variables rather than fixed inputs — which `FeatureMetricBundleLM` already supports structurally.
