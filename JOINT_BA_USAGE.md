# Joint Featuremetric BA 使用文档

在 PiLoT 框架内实现 PixelSfM 式的联合优化：**同时优化 query 位姿和参考点云**。

---

## 1. 功能概述

- **输入**：1 张 reference（序列第一帧）+ K 张 query，reference 的 GT pose，config。
- **点云**：定位线程用 reference 渲染深度反投影得到 GT 点云（无噪声），再人工加 ±2m ECEF 噪声，作为待优化的共享点云。
- **优化**：K 张 query 共享同一份噪声点云，联合优化 K 个位姿 + 点云（Schur 消元 LM）。
- **参考特征固定**：reference 描述子在优化前从**干净点云**采样并固定（PixelSfM 的 feature-reference 思路），query 侧用**噪声点云**投影算残差。
- **输出**：每张 query 优化后的 WGS84 位姿（各一个 txt）+ 优化后点云（npy）。

与原始 PiLoT 的区别：只改了 LM 优化这一步——从"固定点云、只优化位姿"变成"位姿+点云联合优化"，其余（渲染、反投影、特征提取、坐标变换）完全沿用 PiLoT。

---

## 2. 运行方式

先激活环境，再跑脚本：

```bash
conda activate FPVLoc
cd /home/amax/Documents/code/pilot_ral/PiLoT_origin
./run_feicuiwan.sh
```

`run_feicuiwan.sh` 里对目标序列调用 `main.py` 时加了 `--joint` 标志，即走联合 BA 流程。不加 `--joint` 则是原始 PiLoT 序列定位。

### 手动命令行

```bash
conda activate FPVLoc
python main.py \
  --config configs/feicuiwan_m4t.yaml \
  --name DJI_20250612182732_0001_V_test \
  --joint
```

- `--joint`：启用联合 BA（1 ref + K query）。去掉则是普通 PiLoT。
- `--name`：序列名，决定读哪个图像文件夹和 pose 文件。

---

## 3. 数据组织

由 config (`configs/feicuiwan_m4t.yaml`) 里的 `dataset_path` + `--name` 决定：

```
<dataset_path>/images/<name>/          # 图像文件夹
    0_0.png    <- reference（序列第一张，img_list 排序后第一个）
    1_0.png    <- query 1
    2_0.png    <- query 2
    ...

<dataset_path>/poses/<name>.txt        # 位姿文件
    0_0.png lon lat alt roll pitch yaw  <- 第一行 = reference 的 GT pose（驱动渲染）
    1_0.png ...                          <- query 的 GT（仅用于最后评估）
    ...
```

- `dataset_path`：当前为 `/media/amax/AE0E2AFD0E2ABE69/datasets/`
- **reference** = 图像列表排序后的第一张（`img_list[0]`）；它的 pose 取自 pose 文件第一行，用来渲染 + 反投影得点云。
- **query** = 其余所有图像（`img_list[1:]`）。query 的 GT pose 只用于事后评估，不进入优化。
- pose 格式与 PiLoT 一致：`image_name lon lat alt roll pitch yaw`。

---

## 4. 输出

输出目录：`/media/amax/PS2000/ral/ya/<name>/`

| 文件 | 内容 |
|---|---|
| `<query>_pose.txt` | 每张 query 优化后位姿（WGS84：`name lon lat alt roll pitch yaw`）|
| `points_clean.npy` | GT 点云（反投影，无噪声）[M,3] 局部 ECEF |
| `points_noisy.npy` | 加噪后点云（优化初值）[M,3] |
| `points_refined.npy` | 优化后点云 [M,3] |

终端日志会打印：
- `per ... joint BA cost: A -> B (valid pts N)`：优化前后 feature cost 和有效点数
- `[joint] <query>: lon=... lat=... alt=... yaw=...`：每张 query 的优化位姿

### 评估示例（点云）

```python
import numpy as np
d = '/media/amax/PS2000/ral/ya/DJI_20250612182732_0001_V_test'
clean = np.load(d+'/points_clean.npy')
noisy = np.load(d+'/points_noisy.npy')
ref   = np.load(d+'/points_refined.npy')
mul = 0.001  # 局部坐标 -> 米
en = np.linalg.norm(noisy-clean, axis=1)/mul
er = np.linalg.norm(ref-clean,   axis=1)/mul
print(f'点云误差(米) noisy  mean={en.mean():.3f} max={en.max():.3f}')
print(f'点云误差(米) refined mean={er.mean():.3f} max={er.max():.3f}')
```

位姿评估：把 `<query>_pose.txt` 里的 alt/yaw 与 pose 文件里对应 query 的 GT 对比。

---

## 5. 关键参数

### 点云噪声（`main.py` → `joint_worker`）

```python
noise_m = 2.0                          # 每轴 ±2m（ECEF）
gen.manual_seed(0)                      # 固定种子，可复现
```

### 联合 BA 超参（`main.py` → `joint_worker`）

```python
ba = JointFeatureMetricBA(
    num_iters=20,           # LM 迭代次数
    lam_init=1e-2,          # LM 初始阻尼
    use_ref_anchor=True,    # 把 reference 作为观测相机，锚定点云（防止发散）
    point_prior=0.3,        # 点云软先验 ||P - P_init||^2 权重
    max_disp=4.0*self.mul,  # 信赖域：点位移不超过 4m（利用已知 ±2m 噪声界）
)
```

- **use_ref_anchor**：reference 图也作为一个观测视角约束点云在图像平面上，避免点云横向漂移。
- **point_prior / max_disp**：约束点云深度方向漂移。零视差时深度不可观测，这两项防止点云发散。

---

## 6. 实现文件

| 文件 | 作用 |
|---|---|
| `main.py` → `DualProcessTask.joint_worker` / `run_joint` | 编排：渲染 ref → 反投影 GT 点云 → 加噪 → 提特征 → 联合 BA → 输出 |
| `pixloc/localization/featuremetric_ba.py` → `JointFeatureMetricBA` | 联合 BA 核心：多 query 共享点云，Schur 消元 LM，reference anchor，信赖域 |
| `run_feicuiwan.sh` | 运行脚本（目标序列加 `--joint`）|

原始 PiLoT 流程（不加 `--joint`）不受影响。

---

## 7. 重要限制：视差与可观测性

点云能否被优化取决于 **query 之间是否有视差**：

- **相邻帧（视角几乎相同）**：位姿能从 ref 先验收敛，但点云深度方向**不可观测**（无视差），联合 BA 无法改善点云，只能靠信赖域约束使其不发散。
- **视角有差异的帧**：点云可观测，联合 BA 能改善点云；但此时 query 位姿离 ref 太远，**ref pose 当先验会失效**（featuremetric 是局部优化，无法跨越大角度），需要给每张 query 各自的先验位姿（GPS/IMU 或上一帧结果）。

当前实现假设 **query 靠近 reference**（序列相邻帧），用 ref pose 当所有 query 的初值。若要处理视角差异大的 query，需改为每张 query 用自己的先验位姿初始化。

---

## 8. 与 PixelSfM 的对比脚本

`~/Documents/code/pixelsfm/run_compare.py`（环境 `pixelsfm`）用同一批图跑完整 PixelSfM（SfM + KA + BA），输出位姿和点云用于对比。运行：

```bash
conda activate pixelsfm
cd ~/Documents/code/pixelsfm
python run_compare.py
```

注意：PixelSfM 是纯 SfM，需要图像间视差三角化；零视差数据会重建失败（`Could not reconstruct any model!`）。PiLoT 有 reference 先验和渲染几何，不依赖三角化，因此在低视差下更稳健。
