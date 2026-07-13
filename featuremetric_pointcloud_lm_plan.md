# PiLoT 单对图像 Pose-Point Featuremetric BA 修改计划

本文档依据以下代码的实际运行路径整理：

- PiLoT：`/home/amax/Documents/code/pilot_ral/PiLoT_origin`
- Pixel-Perfect SfM：`/home/amax/Documents/code/pixelsfm/pixel-perfect-sfm`

当前阶段不做 GT 评估，只运行多初值联合优化，并保存最优候选对应的 refined query pose 和 refined point cloud。

## 1. 当前任务和输入

### 1.1 用户提供的输入

```text
REF_IMAGE_PATH
REF_NOISY_DEPTH_PATH
REF_GT_POSE_TXT
QUERY_IMAGE_PATH
OUTPUT_DIR
```

唯一的 pose TXT 使用：

```text
image_name lon_deg lat_deg alt_m roll_deg pitch_deg yaw_deg
```

PiLoT 现有解析规则保持不变：

```text
translation   = [lon, lat, alt]
internal euler = [pitch, roll, yaw]
```

`REF_GT_POSE_TXT` 有两个用途：

```text
1. 作为固定的reference pose，用于noisy depth反投影和reference重投影
2. 作为query多候选初始pose的中心
```

不再输入 query noisy pose，也不输入 query GT pose。

### 1.2 继续由现有 config 提供

```text
query camera intrinsics
reference camera intrinsics
reference image/render resolution
feature network checkpoint
feature pyramid配置
mul
padding
sample point数量，当前为500
robust loss和confidence配置
```

现有候选角度范围和候选数量实际硬编码在 `get_3D_samples_v3()` 调用的
`generate_rotvecs_cuda_sym3d()` 中；当前 `num_init_pose` 参数不控制这组活动候选。

### 1.3 不再需要

```text
renderer输出
GT depth
GT point cloud
query noisy pose
query GT pose
外部mask
matching/keypoints
COLMAP reconstruction
```

`REF_NOISY_DEPTH_PATH` 已经包含需要模拟的 depth/point-cloud error。代码不再额外给 depth 或 3D points 加扰动。

## 2. External depth 必须采用的格式

### 2.1 Renderer 实际输出格式

PiLoT renderer 的深度生成链为：

```text
3DTilesRender/ModelRenderScene.cpp
-> GL_DEPTH_COMPONENT16
-> uint16 z-buffer
-> inverseZBuffer()
-> CV_32F linear depth
-> pybind cv::Mat
-> numpy.squeeze()
```

代码依据：

- `SnapshotCallback` 使用 `GL_UNSIGNED_SHORT` 读取深度纹理；
- `ModelRenderScene::getDepthImage()` 先构造 `CV_16UC1`；
- 使用 near/far projection parameters调用 `inverseZBuffer()`；
- 转换结果写入 `CV_32F imageFloat`；
- C++ 在返回前沿高度方向执行一次 `cv::flip`；
- Python `get_depth_image()` 执行 `np.array(...).squeeze()`。

因此定位线程实际接收到的是：

```text
type:  numpy.ndarray
dtype: float32
shape: [H, W]
axis:  第一维为图像y/row，第二维为图像x/column
origin: 左上角，与返回的reference RGB对齐
value: 相机坐标系光轴Z方向的线性深度
unit:  meter
```

这里是 camera `Z-depth`，不是相机中心到点的欧氏 range。代码的反投影公式：

```text
X_camera = K^-1 (depth_z * [u,v,1]^T)
```

要求第三维正好等于输入 `depth_z`。

### 2.2 外部文件格式确定为 NPY

新入口固定读取：

```text
REF_NOISY_DEPTH_PATH = *.npy
```

文件应由以下形式保存：

```python
np.save(path, depth.astype(np.float32))
```

读取后必须满足：

```python
depth = np.load(REF_NOISY_DEPTH_PATH)
assert depth.dtype == np.float32
assert depth.ndim == 2
assert depth.shape == ref_image.shape[:2]
assert np.isfinite(depth).all()
```

不要提供：

- 原始 OpenGL `uint16` z-buffer；
- 16-bit PNG；
- 归一化到 `[0,1]` 的 depth；
- disparity/inverse-depth；
- radial range；
- 带 NaN/Inf 的数组。

### 2.3 无效深度约定

当前 `read_valid_depth()` 的有效条件是：

```text
sampled_depth > 0
```

所以外部输入统一规定：

```text
有效depth：有限的 float32 正数，单位米
无效depth：0.0
```

不能使用负值、NaN 或 Inf 表示无效。背景/far-plane如果没有真实表面，也应写成 `0.0`，否则当前代码会把正的 far-plane depth 当成有效点。

### 2.4 图像、depth和内参必须一致

必须同时满足：

```text
depth.shape == REF_IMAGE的(H,W)
W,H == config中的reference camera size
depth像素(u,v)与REF_IMAGE像素(u,v)表示同一条camera ray
depth没有额外resize/crop/flip
```

如果 depth经过 resize，必须使用与图像相同的 resize，并同步修改 config 内参；本方案默认不做该操作。

## 3. 新的端到端流程

### 3.1 不再启动 render worker

原 `rendering_worker()` 向定位线程发送：

```text
(color, depth, render_euler, render_trans)
```

新单对模式直接从文件构造同等数据：

```text
color        = cv2.imread(REF_IMAGE_PATH)
depth        = np.load(REF_NOISY_DEPTH_PATH)
render_euler = REF_GT_POSE_TXT中的[pitch,roll,yaw]
render_trans = REF_GT_POSE_TXT中的[lon,lat,alt]
```

不需要修改 renderer，也不需要为了进入定位线程而再次渲染。

### 3.2 Reference noisy depth反投影

定位线程继续使用现有随机采样：

```text
在reference图像中随机采样500个p_ref_obs=[u,v]
-> read_valid_depth()过滤depth<=0
-> 保留p_ref_obs = mkpts_r[valid]
-> 使用REF_GT_POSE和K_ref反投影
-> 得到P_initial_ecef
-> mul/origin/dd
-> 得到P_initial_local
```

反投影公式：

```text
X_ref_camera_j
  = K_ref^-1 (d_noisy_j [u_j,v_j,1]^T)

P_initial_ecef_j
  = R_ref_c2w X_ref_camera_j + t_ref_c2w
```

这些点就是 joint BA 的初始 point cloud。代码不再额外修改 altitude/XYZ。

必须保存并传到 optimizer：

```text
p_ref_obs                [N,2]
sampled_noisy_depth_m    [N]
P_initial_local          [N,3]
origin, dd, mul
```

当前 `get_3D_samples_v3()` 只返回 points和poses，不返回 `mkpts_r[valid]`，因此必须扩展 experiment 返回值。

### 3.3 以 Reference pose 为中心生成 Query 候选

不读取 query initial/noisy pose。单对模式把 reference pose 同时作为候选中心：

```text
candidate_base_euler = ref_euler_gt
candidate_base_trans = ref_trans_gt
```

然后复用当前 `get_3D_samples_v3()` 的候选生成逻辑：

```python
query_euler_angles = generate_rotvecs_cuda_sym3d(
    base_pitch=ref_pitch,
    base_roll=ref_roll,
    base_yaw=ref_yaw,
    ...)

query_T_c2w = euler_angles_to_matrix_ECEF_batch_special_cuda(
    query_euler_angles, ref_translation)
```

因此当前代码使用参数 `translation` 构造候选平移在本任务中是正确的：它就是
reference GT translation，不再需要 `query_translation`。

当前活动候选的准确规则是：

```text
pitch offset = [11,9,7,5,3,1,-1,-3,-5,-7,-9,-11] deg
yaw offset   = [11,9,7,5,3,1,-1,-3,-5,-7,-9,-11] deg
roll offset  = [0] deg
角度候选数K = 12 * 12 * 1 = 144

每个角度候选再增加一个随机方向的平移：
第0个候选的额外平移被显式置0；其余候选的半径位于
[0, 1.0 * mul]的LM局部坐标范围
```

这套现有列表不包含 `0 deg` pitch/yaw offset，因此“以 ref pose 为中心撒种子”
不等于“ref pose 本身也在候选集合中”。本计划保持现有行为，不额外插入 ref pose候选。

所有候选必须使用同一组：

```text
origin
mul
dd
axis convention
w2c/c2w conversion
```

数值稳定 origin确定为：

```text
origin_ecef = WGS84_to_ECEF(reference GT translation)
```

反投影得到的 `P_initial` 数值对所有候选相同，但进入联合 LM 前必须复制成独立状态：

```text
P_initial_candidates[k,j,:] = P_initial[j,:],  k=1...K
```

从第一次更新开始，每个候选独立优化 `(T_query_k, P_k)`。候选之间不得共享可更新的
point tensor，也不得把不同候选的 Hessian 或 gradient 相加。

### 3.4 特征提取

继续调用：

```python
features_ref, scales_ref = dense_feature_extraction(ref_image)
features_query, scales_query = dense_feature_extraction(query_image)
```

在每个 feature level，根据固定原始 reference pixels缓存：

```text
f_ref_fixed_j^l = F_ref^l(p_ref_obs_j^l)
c_ref_fixed_j^l = C_ref^l(p_ref_obs_j^l)
```

`p_ref_obs` 和 `f_ref_fixed` 在全部 LM 迭代中保持不变。

### 3.5 联合优化

每个 feature level对保留下来的候选执行彼此独立的 joint LM：

```text
输入：
  current query poses                 [K]
  current candidate point clouds      [K,N,3]
  fixed reference pose
  fixed reference descriptors
  reference/query feature maps
  camera intrinsics

输出：
  refined query poses                 [K]
  refined candidate point clouds      [K,N,3]
  per-candidate feature cost          [K]
```

按当前 PiLoT 顺序 coarse-to-fine。保留现有候选筛选流程；发生 top-k 筛选时，必须用同一组
`topk_indices` 同时索引 pose、point cloud、damping、fail mask和cost。上一层保留候选的
pose和point输出同时作为下一层初始化。

最终先沿用当前 `BaseRefiner` 的 failed/motion-threshold过滤，再在有效候选中选择最终
feature cost最小的索引 `k_best`：

```text
T_refined = T_refined_candidates[k_best]
P_refined = P_refined_candidates[k_best]
```

禁止选择候选 `k_best` 的 pose，却保存另一个候选的 point cloud。

### 3.6 保存结果

不执行 GT reset、Kalman filter、多帧反馈或评估。优化完成后直接保存最优候选的 pose和 point cloud。

## 4. 当前 PiLoT LM 实际做法

### 4.1 实际运行路径

```text
BaseRefiner.refine_query_pose
-> BaseRefiner.refine_pose_using_features
-> LearnedOptimizer._run
-> direct_abs_cost_cuda.residual_jacobian_batch_quat_cuda
-> direct_abs_cost_cuda.optimizer_step_cuda
```

`LearnedOptimizer._init()` 明确把 cost设为 CUDA extension，不是 Python `DirectAbsoluteCost2` 备用实现。

### 4.2 当前 residual

CUDA kernel 对固定点 `P_j` 执行：

```text
p_ref_pred_j   = pi(K_ref, T_ref, P_j)
f_ref_dynamic  = F_ref(p_ref_pred_j)

p_query_pred_j = pi(K_query, T_query, P_j)
f_query        = F_query(p_query_pred_j)

r_j = normalize(f_query) - normalize(f_ref_dynamic)
```

reference feature是根据当前 point重投影位置动态采样的。原代码中 point固定，所以这是合理的；当 point也成为变量时，它会改变原始 reference对应关系，不能原样保留。

### 4.3 当前只计算 pose Jacobian

当前 kernel只计算 query pose Jacobian：

```text
J_pose_j = J_feature J_projection J_SE3     [C,6]
```

然后对全部 points执行：

```text
g_pose += J_pose^T W r             [6]
H_pose += J_pose^T W J_pose        [6,6]
```

CUDA 中通过 `atomicAdd` 把所有 point贡献直接累加到一个 pose system。它没有保存：

```text
J_point
g_point
H_point_point
H_pose_point
```

### 4.4 当前 LM update

当前 optimizer解：

```text
(H_pose + damping) Delta_pose = -g_pose
```

并执行：

```python
dw, dt = delta.split([3,3])
T_delta = Pose.from_aa(dw, dt)
T = T @ T_delta
```

points始终不更新。因此当前 PiLoT是 featuremetric pose refinement，不是 pose-point BA。

## 5. PixelSfM 的 Pose-Point Feature-Reference BA

### 5.1 Fixed feature reference

入口：

```text
pixsfm/bundle_adjustment/main.py::FeatureReferenceBundleAdjuster
```

PixelSfM先通过 `ReferenceExtractor` 为每个 3D point生成 fixed descriptor：

```text
f_ref_j
```

之后对点 `P_j` 在图像 `i` 中的观测定义：

```text
r_ij = F_i(pi(K_i, T_i, P_j)) - f_ref_j
```

fixed descriptor在 BA过程中不随当前 point/pose改变。

### 5.2 Pose和point属于同一个 residual block

`feature_reference_bundle_optimizer.h::AddResiduals()` 把以下参数同时交给 Ceres：

```text
qvec          [4]
tvec          [3]
point3D XYZ   [3]
camera params
```

`FeatureReferenceCostFunctor` 执行：

```text
point3D
-> WorldToPixel(camera, pose, point3D)
-> feature interpolation
-> subtract fixed descriptor
```

Ceres AutoDiff同时得到 residual 对 pose和point的 Jacobian。

### 5.3 Jacobian

```text
X_ij = R_i P_j + t_i
p_ij = pi(K_i, X_ij)
r_ij = F_i(p_ij) - f_ref_j
```

```text
J_pose_ij
  = dF_i/dp · dp/dX · dX/dPose      [C,6]

J_point_ij
  = dF_i/dp · dp/dX · R_i           [C,3]
```

### 5.4 Schur和gauge

PixelSfM/Ceres构造 pose-point block Hessian，并使用：

```text
DENSE_SCHUR / SPARSE_SCHUR / ITERATIVE_SCHUR
```

默认 problem setup：

```text
固定第一台相机pose
固定第二台相机tvec的一个分量
```

这是消除全局坐标和尺度 gauge，不是额外观测。

### 5.5 本任务借鉴什么

不直接调用 PixelSfM C++，但必须等价实现：

```text
fixed feature reference
pose [6] + point XYZ [3] joint residual
pose-point cross Hessian
block LM damping
Schur elimination
whole-step accept/reject
gauge fixing
```

继续使用 PiLoT 的 feature network、confidence、Camera、Pose、局部 ECEF 和 coarse-to-fine。

## 6. 修改后的 Joint LM

### 6.1 优化变量和固定量

固定：

```text
T_ref = reference GT pose
K_ref, K_query
feature maps
p_ref_obs
f_ref_fixed
```

优化：

```text
T_query_k             6DoF pose，k=1...K
P_kj                  3DoF local-ECEF XYZ，k=1...K，j=1...N
```

输入 noisy depth只负责生成一份共同的 `P_initial`。初始化时将它复制给K个候选，之后
每个 `P_kj` 都是该候选私有的完整 XYZ变量，不是只优化depth。

K个候选是K个互斥的初始化假设，不是同一个 BA 中的K台query相机。实现可以使用 batch
并行，但数学上必须求解K个互不耦合的问题：

```text
min_{T_query_k, P_k} E_k,  k=1...K
```

### 6.2 Residual

对每个候选 `k` 定义：

```text
p_ref_pred_kj
  = pi(K_ref, T_ref, P_kj)

p_query_pred_kj
  = pi(K_query, T_query_k, P_kj)
```

残差：

```text
r_ref_kj
  = normalize(F_ref(p_ref_pred_kj))
    - normalize(f_ref_fixed_j)

r_query_kj
  = normalize(F_query(p_query_pred_kj))
    - normalize(f_ref_fixed_j)
```

不能继续使用当前动态 pairwise target：

```text
F_query(p_query_pred_j) - F_ref(p_ref_pred_j)
```

因为它没有保留反投影时的原始 reference观测。

由于每个候选的 `P_initial` 都来自同一 `p_ref_obs` 的 noisy depth，初始化时通常满足：

```text
p_ref_pred(P_initial) == p_ref_obs
r_ref(P_initial) ≈ 0
```

这是正确现象：reference单视图不能从同一条ray中判断depth是否正确。query视图的 parallax提供depth修正信息；reference residual在 point离开原ray时约束横向分量。

### 6.3 Residual weighting和valid mask

继续使用 PiLoT 当前 robust loss和confidence，但分别为每个候选和point计算：

```text
valid_ref_kj
valid_query_kj
```

每个 valid条件包括：

```text
camera Z > 0
projection在feature map有效插值区域
feature/confidence为有限值
```

第一版 joint BA只激活：

```text
active_kj = valid_ref_kj & valid_query_kj
```

任一图像无效时，该候选的该 point本轮不进入 joint pose-point blocks，避免用单视图和 noisy point影响 pose。

### 6.4 Joint Jacobian

Reference observation：

```text
J_point_ref_kj
  = J_feature_ref J_project_ref R_ref       [C,3]

J_pose_ref_kj = 0
```

Query observation：

```text
J_point_query_kj
  = J_feature_query J_project_query R_query_k [C,3]

J_pose_query_kj
  = J_feature_query J_project_query J_SE3   [C,6]
```

现有 CUDA kernel只有 query feature gradient。新 cost还必须计算 reference feature gradient，才能形成 `J_point_ref`。

### 6.5 Normal-equation blocks

对每个候选 `k` 独立建立一套 system，并对它的每个 active point `j` 累积：

```text
A_k    = H_pose_pose_k       [6,6]
B_kj   = H_pose_point_kj     [6,3]
C_kj   = H_point_point_kj    [3,3]
g_Tk   = pose gradient_k     [6]
g_Pkj  = point gradient_kj   [3]
```

其中：

```text
A_k += J_pose_query_kj^T W_query_kj J_pose_query_kj

B_kj += J_pose_query_kj^T W_query_kj J_point_query_kj

C_kj += J_point_ref_kj^T   W_ref_kj   J_point_ref_kj
      + J_point_query_kj^T W_query_kj J_point_query_kj

g_Tk += J_pose_query_kj^T W_query_kj r_query_kj

g_Pkj += J_point_ref_kj^T   W_ref_kj   r_ref_kj
       + J_point_query_kj^T W_query_kj r_query_kj
```

不同 `k` 之间不存在 `H_pose_k_pose_l`、`H_point_k_point_l` 或任何交叉项。

### 6.6 C_kj病态处理

32维 feature不保证 `C_kj` 满秩，因为单幅图像的 `J_point` 最高秩为2。必须在未加 damping的 `C_kj` 上检查：

```text
两个观测均有效
lambda_min / lambda_max > rank_threshold
condition_number < condition_threshold
feature-gradient energy > energy_threshold
```

处理顺序：

```text
通过检查
-> 加LM damping
-> Cholesky solve

不通过或Cholesky失败
-> 只冻结候选k中的该point，本轮Delta_P_kj=0
-> 不加入其Schur项
```

禁止显式计算 `C_kj^-1`；使用 `torch.linalg.cholesky_ex/cholesky_solve`。第一版不使用伪逆。

### 6.7 LM damping和Schur

对 blocks加 damping：

```text
A_k_lm   = A_k   + lambda_k D_Ak
C_kj_lm  = C_kj  + lambda_k D_Ckj
```

Schur消去 point blocks：

```text
S_k = A_k_lm - sum_j B_kj C_kj_lm^-1 B_kj^T

b_k = -(g_Tk - sum_j B_kj C_kj_lm^-1 g_Pkj)

Delta_T_k = solve(S_k, b_k)

Delta_P_kj
  = -C_kj_lm^-1 (g_Pkj + B_kj^T Delta_T_k)
```

所有 `C^-1 x` 均通过 Cholesky solve实现。每个候选维护自己的 `lambda_k`、接受状态和失败状态。

### 6.8 Gauge确定方案

只有 reference + query 两个视角，同时优化 query translation和全部points时存在尺度 gauge。第一版严格参照 PixelSfM：

```text
固定reference pose
对每个候选，固定query local w2c translation的第0个分量为该候选初始值
```

实现时从 pose update中移除该一个标量自由度。其余旋转、平移和所有point XYZ正常更新。

当前阶段不添加以候选 initialization为中心的 pose/point priors。固定的一个 translation分量只选择 gauge，不提供新的测量信息。

### 6.9 每个候选内部的 LM trial update和接受规则

```text
T_query_k_trial
  = T_query_k @ Exp(Delta_T_k)

P_kj_trial
  = P_kj + Delta_P_kj
```

候选 `k` 重新计算其全部 active residual的真实 cost：

```text
cost_k下降：同时接受T_query_k和P_k，减小lambda_k
cost_k不下降：同时拒绝T_query_k和P_k，增大lambda_k后重解
```

禁止先接受 pose再决定points，或把二者交替更新；它们必须属于同一个 linearization和同一个 LM step。
一个候选的接受/拒绝不能改变其他候选的状态。

### 6.10 Coarse-to-fine

每一层：

```text
按该层scale转换p_ref_obs
-> 采样fixed reference descriptors
-> 对当前K个候选执行独立joint LM
-> 同时输出每个候选的pose和points
-> 若触发现有top-k，使用相同indices裁剪全部候选状态
-> 传给下一层
```

### 6.11 最终候选选择

现有代码在候选优化后先应用 failed、平移变化阈值和旋转变化阈值，然后对剩余候选的
`overall_loss` 取 `argmin`。联合优化继续保留这个外层顺序，但候选分数必须按有效观测数
归一化，并设置最小有效point数量，避免把point移出图像的候选因为残差项更少而获胜：

```text
score_k = weighted_robust_cost_k / valid_observation_count_k
k_best  = argmin score_k among valid candidates
```

现有最低分辨率层第二次迭代后的 top-32 筛选继续保留。筛选和最终 `k_best` 选择都必须
同步索引 `(T_query_k, P_k, lambda_k, fail_k, score_k)`。

## 7. 代码修改清单

### 7.1 `main.py`

新增单对 external-reference 模式：

- 读取四个输入文件：ref image、ref noisy depth、ref GT pose、query image；
- 校验 depth dtype/shape/value；
- 不启动 `rendering_worker`；
- 直接进入一次 localization；
- 把 ref GT pose同时传给reference几何和现有query候选生成逻辑；
- 不读取或构造 query noisy pose；
- 不执行 GT reset、KF和下一帧反馈；
- 保存最优候选的pose和point cloud后退出。

普通在线路径保持不变。

### 7.2 `pixloc/utils/get_depth.py`

新增/扩展单对 backprojection helper，返回：

```text
p_ref_obs
sampled_noisy_depth_m
P_initial_local
T_ref_local_w2c
T_query_initial_candidates_local_w2c   [K]
origin
dd
mul
```

单对入口给候选生成器传入 reference GT euler/translation作为base，继续复用当前角度网格和
随机平移逻辑。扩展仅负责返回 `p_ref_obs` 和深度等联合优化所需数据，不重写候选规则。

### 7.3 `pixloc/localization/localizer.py`

将 `p_ref_obs`、共同初始point cloud和query pose candidates传给 refiner。普通 `run_query()`
接口保持兼容，单对模式使用显式 experiment数据结构。

### 7.4 `pixloc/localization/base_refiner.py`

在现有 feature extraction之后：

- 用 `p_ref_obs` 缓存每层 fixed descriptors/confidence；
- 将共同 `P_initial` 复制成 `[K,N,3]` 的独立候选point states；
- 调用 batched-independent joint optimizer；
- coarse-to-fine和top-k筛选时同步传递/索引poses与points；
- 用最终 `k_best` 同时提取 refined pose和refined points。

### 7.5 `pixloc/pixlib/geometry/costs.py`

先实现 PyTorch reference版本，输出：

```text
g_pose                  [K,6]
H_pose_pose             [K,6,6]
g_point                 [K,N,3]
H_point_point           [K,N,3,3]
H_pose_point            [K,N,6,3]
cost                    [K]
valid masks             [K,N]
```

复用现有 projection、interpolation、robust loss和confidence，新增 reference feature gradient和完整 point Jacobian。

### 7.6 Joint optimizer

新增 PiLoT 内部 `FeatureMetricBundleLM`：

- block damping；
- point可观性检查；
- 每个候选独立的Schur solve；
- 每个候选独立的gauge约束和lambda；
- pose/point whole-step acceptance；
- coarse-to-fine state传递；
- top-k同步筛选和最终同索引pose/point选择。

普通 pose-only `LearnedOptimizer` 不删除。

### 7.7 CUDA

PyTorch版本通过有限差分和小规模完整系统验证后，再新增/修改 CUDA kernel。最终 CUDA必须保留每点：

```text
g_point       [K,N,3]
H_point_point [K,N,3,3]
H_pose_point  [K,N,6,3]
```

不能在保存这些 blocks之前把 point贡献全部 atomicAdd到 pose `6x6` system，也不能跨候选
累加任何 block。

## 8. 输出文件

```text
OUTPUT_DIR/
├── input_manifest.yaml
├── reference/
│   ├── ref_image.png
│   ├── ref_noisy_depth.npy
│   └── ref_gt_pose.txt
├── query/
│   └── query_image.png
├── initialization/
│   ├── ref_pixels_observed.npy       # [N,2], [u,v]
│   ├── sampled_noisy_depth_m.npy     # [N]
│   ├── points_initial_local.npy      # [N,3]
│   ├── points_initial_ecef_m.npy     # [N,3]
│   ├── points_initial_wgs84.npy      # [N,3], lon/lat/alt
│   └── query_pose_candidates_initial.txt  # [K]，均以ref pose为中心生成
├── refined/
│   ├── query_pose_refined.txt
│   ├── points_refined_local.npy
│   ├── points_refined_ecef_m.npy
│   ├── points_refined_wgs84.npy
│   └── points_refined_local.ply
└── optimization/
    ├── iterations.csv
    ├── candidates_final.csv
    └── status.json
```

Pose输出格式：

```text
image_name lon_deg lat_deg alt_m roll_deg pitch_deg yaw_deg
```

`query_pose_refined.txt` 只写 `k_best` 对应的最终 query pose。
`query_pose_candidates_initial.txt` 额外在每行首列写入 `candidate_id`。

Point输出定义：

```text
points_refined_local.npy
  PiLoT LM内部局部ECEF坐标

points_refined_ecef_m.npy
  全局ECEF XYZ，单位米

points_refined_wgs84.npy
  [lon_deg, lat_deg, alt_m]

points_refined_local.ply
  便于普通点云软件可视化的局部坐标点云
```

`iterations.csv` 至少保存：

```text
candidate_id
level
iteration
total/ref/query cost
valid point count
frozen point count
damping
pose step norm
point step mean/max norm
step accepted
```

`candidates_final.csv` 至少保存每个最终保留候选的：

```text
candidate_id
failed
valid_point_count
normalized_feature_score
selected
```

所有 `points_refined_*` 都来自 `selected=true` 的同一候选。

当前阶段不输出 GT error metrics。

## 9. 实施前和实现后的验证

这些检查不需要 GT，只检查代码和数学自洽。

### 9.1 输入验证

```text
depth为float32 HxW
depth与REF_IMAGE同shape
depth有限
无效值为0
有效值>0且单位米
图像/depth/K像素对应一致
```

### 9.2 几何闭环

对 sampled point验证：

```text
p_ref_obs + noisy depth
-> backproject P_initial
-> 使用T_ref_gt重投影
-> p_ref_pred

p_ref_pred ≈ p_ref_obs
```

该检查验证 depth convention、图像方向、内参和 pose转换一致。

### 9.3 Fixed-reference检查

确认：

```text
p_ref_obs在全部迭代中不变
f_ref_fixed在每个feature level的LM内部不变
joint cost没有使用动态F_ref(p_ref_pred)作为target
```

### 9.4 候选生成和状态隔离检查

确认：

```text
候选base euler/trans等于ref GT pose
当前活动角度网格生成K=144
没有读取query noisy/GT pose
P_initial在复制时每个候选数值相同
一次LM更新后不同候选的P_k互不覆盖
top-k前后T_k和P_k的candidate_id始终对应
最终pose和point cloud来自同一个k_best
```

固定 PyTorch、NumPy 和 CUDA random seed，验证随机像素采样及候选随机平移可复现；
seed写入 `input_manifest.yaml`，不需要额外输入文件。

### 9.5 Jacobian检查

使用中心有限差分分别验证：

```text
dr_ref / dP_xyz
dr_query / dP_xyz
dr_query / dPose_6d
```

### 9.6 Schur检查

用少量points构造完整联合 Hessian，验证：

```text
Schur解 == 直接完整系统解
```

并检查：

```text
A/C blocks对称
病态point被正确冻结
accepted step真实cost下降
rejected step不改变pose和points
候选k的更新不改变候选l的pose、points或lambda
```

### 9.7 候选分数检查

构造有效point数量不同的候选，确认分数按有效观测数归一化，并且低于最小有效point
阈值的候选不能因残差项更少而被选中。

### 9.8 坐标保存检查

验证：

```text
local -> ECEF -> WGS84
WGS84 -> ECEF -> local
```

往返后 points和pose在数值容差内一致。

## 10. 实施顺序

```text
1. 增加external depth读取和严格格式校验
2. 增加单对模式，绕过render worker
3. 拆出ref反投影，并以ref GT pose复用现有多候选生成
4. 返回并固定p_ref_obs
5. 保存初始point cloud
6. 缓存多尺度fixed reference descriptors
7. 为每个pose candidate复制独立point state
8. 实现batched-independent PyTorch joint residual和J_pose/J_point
9. 实现每候选block Hessian、病态point处理和gauge
10. 实现每候选Schur LM及whole-step acceptance
11. 同步实现top-k pose/point筛选和最终k_best选择
12. 完成几何/候选隔离/Jacobian/Schur自洽验证
13. 保存k_best的refined pose和local/ECEF/WGS84 point cloud
14. 正确性稳定后实现CUDA版本
```
