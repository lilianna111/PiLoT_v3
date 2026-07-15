# 联合 Featuremetric BA 技术方法

## 输入 / 输出

### 输入
| 项目 | 说明 |
|---|---|
| ref 图像 | 序列第一帧（`0_0.png`），用于渲染 + 反投影 |
| ref GT pose | WGS84（lon, lat, alt, roll, pitch, yaw），驱动渲染器 |
| K 张 query 图像 | `1_0.png` ~ `4_0.png`，待定位帧 |
| config | `configs/feicuiwan_m4t.yaml`（相机内参、渲染服务器地址等）|

### 输出
| 项目 | 说明 |
|---|---|
| `<query>_pose.txt` | 每张 query 优化后 WGS84 位姿（K 个文件）|
| `points_refined.npy` | 优化后共享点云 [M,3]（主要输出）|
| `points_clean.npy` | GT 点云 [M,3]（评估用，与 refined 对比）|
| `points_noisy.npy` | 加噪初值点云 [M,3]（评估用，baseline）|

---

## 流程

```
ref GT pose
    │
    ▼
渲染器（OSG）→ ref 彩色图 + 深度图
    │
    ▼
反投影深度图 → GT 点云 P_clean [M,3]  ──────────────────────────────┐
    │                                                                │
    ├─ 保存 points_clean.npy（GT，用于最后评估）                      │
    │                                                                │
    ▼                                                                │
用 GT 点云投影到 ref 图 → 采样固定参考特征 f_ref_fixed [M,C]          │
（此后不再对 ref 投影，f_ref_fixed 固定不变）                         │
    │                                                                │
    ▼                                                                │
P_clean + ±2m ECEF 噪声 → P_noisy [M,3]                             │
    │                                                                │
    ▼                                                                │
K 张 query 各自提取特征图 F_q [1,C,H,W]                              │
    │                                                                │
    ▼                                                                │
联合 LM 优化（Schur 消元）                                            │
  变量：K 个 pose（各 6DoF）+ 1 份点云（M×3DoF）                      │
  残差：r_kj = F_qk(π(T_qk, P_j)) - f_ref_fixed_j                   │
  迭代 20 次，LM 阻尼自适应                                           │
    │                                                                │
    ▼                                                                │
T_opt [K]，P_refined [M,3]                                           │
    │                                                                │
    ├─ 写 K 个 pose txt（WGS84）                                      │
    ├─ 保存 points_refined.npy                                        │
    └─ 与 points_clean.npy 对比评估点云误差 ◄────────────────────────┘
```

---

## 与 PixelSfM 的对比

| 维度 | PixelSfM | 本方法（改进版 PiLoT）|
|---|---|---|
| 点云来源 | 多视图三角化（需要视差）| ref 渲染深度反投影（无需视差）|
| 位姿先验 | 无（纯 SfM bootstrap）| ref GT pose（渲染几何）|
| 参考特征 | 从三角化点云采样，固定 | 从 GT 点云采样，固定（同 PixelSfM 思路）|
| 优化变量 | 单张 query pose + 点云 | K 张 query pose + 共享点云（联合）|
| 求解器 | Schur 消元 LM | Schur 消元 LM（同结构）|
| 低视差鲁棒性 | ❌ 三角化失败，无法重建 | ✅ 有先验，位姿仍可收敛 |
| 点云可观测性 | 需要视差 | 需要视差（同样限制）|

### 本方法相对 PixelSfM 的改进

1. **先验几何**：用渲染深度直接得到 GT 点云，不依赖三角化，低视差场景不崩溃。
2. **多 query 联合优化**：K 张 query 共享同一份点云，Schur 消元同时解 6K 个位姿自由度 + M×3 个点自由度，比逐帧独立优化信息量更大。
3. **绝对坐标系**：输出 WGS84 绝对位姿，PixelSfM 输出任意尺度的相对坐标系。

### 本方法相对原始 PiLoT 的改进

原始 PiLoT：固定点云，只优化单张 query 位姿（featuremetric 精修）。

本方法：点云 + 位姿联合优化，K 张 query 共享点云，参考特征从 GT 点云采样固定（PixelSfM 的 feature-reference BA 思路）。

---

## 关键实现文件

| 文件 | 作用 |
|---|---|
| `main.py` → `DualProcessTask.joint_worker` | 编排：渲染→反投影→加噪→提特征→联合BA→输出 |
| `pixloc/localization/featuremetric_ba.py` → `JointFeatureMetricBA` | 联合BA核心：Schur消元LM，固定参考特征 |
| `run_feicuiwan.sh` | 运行入口（加 `--joint` 标志）|
