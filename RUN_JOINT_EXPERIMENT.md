# Joint Featuremetric BA 实验运行说明

## 输入文件准备

| 文件 | 格式 | 说明 |
|------|------|------|
| `QUERY_IMAGE` | `.png` / `.jpg` | query 图像 |
| `QUERY_POSE_TXT` | 见下 | query GT pose（用于评估，不进入优化） |
| `REFERENCE_POSE_TXT` | 见下 | reference GT pose |
| `NOISY_DEPTH_NPY` | `.npy` shape `[H,W]` | reference 加噪深度图 |
| `REFERENCE_IMAGE` | `.png` | reference 图像，路径 = `NOISY_DEPTH_NPY` 同名但后缀改 `.png` |

pose TXT 每行格式（与现有 PiLoT 一致）：
```
image_name lon_deg lat_deg alt_m roll_deg pitch_deg yaw_deg
```
示例：
```
query_001.png 113.123456 28.654321 350.0 0.1 -85.0 45.0
```

## 运行方式

在 `PiLoT_origin` 目录下执行：

```python
from main import run_joint_experiment

euler_refined, trans_refined, p3d_refined = run_joint_experiment(
    config_file        = "configs/default.yaml",
    query_image_path   = "/path/to/query.png",
    query_pose_txt     = "/path/to/query_pose_gt.txt",
    reference_pose_txt = "/path/to/reference_pose_gt.txt",
    noisy_depth_path   = "/path/to/reference_depth_noisy.npy",   # 同目录下需有同名 .png
    output_dir         = "/path/to/output",
    seed               = 42,
)
```

或者写一个脚本 `run_joint.py`：

```python
import sys
sys.path.insert(0, "/home/amax/Documents/code/pilot_ral/PiLoT_origin")
from main import run_joint_experiment

run_joint_experiment(
    config_file        = "configs/default.yaml",
    query_image_path   = "/your/query.png",
    query_pose_txt     = "/your/query_gt.txt",
    reference_pose_txt = "/your/ref_gt.txt",
    noisy_depth_path   = "/your/ref_depth_noisy.npy",
    output_dir         = "/your/output_dir",
    seed               = 42,
)
```

然后运行：
```bash
cd /home/amax/Documents/code/pilot_ral/PiLoT_origin
python run_joint.py
```

## 输出文件

```
output_dir/
├── points_gt_local.npy          # GT 3D 点（反投影后，加噪前）
├── points_refined_local.npy     # 优化后 3D 点
├── query_pose_noise.json        # 实际注入的噪声值
├── query_pose_refined.txt       # 优化后 query pose（同 PiLoT 格式）
└── iterations.json              # 每轮 feature cost 和 accept/reject
```

## 噪声说明

| 变量 | 分布 | 说明 |
|------|------|------|
| query altitude 噪声 | N(0, 10²) m | 加在 query GT alt 上 |
| query yaw 噪声 | N(0, 10²) deg | 加在 query GT yaw 上 |
| 点云噪声 | 由外部 noisy depth 决定 | 直接用带噪深度图反投影 |

实际噪声值保存在 `query_pose_noise.json`。

## 评估

优化完成后对比：

```python
import numpy as np

p3d_gt      = np.load("output_dir/points_gt_local.npy")       # [N,3]
p3d_refined = np.load("output_dir/points_refined_local.npy")  # [N,3]

err = np.linalg.norm(p3d_refined - p3d_gt, axis=-1)
print(f"Point 3D RMSE: {np.sqrt((err**2).mean()):.4f} (local units)")
print(f"Point 3D MAE:  {err.mean():.4f}")
print(f"Point 3D max:  {err.max():.4f}")
```

pose 误差对比 `query_pose_refined.txt` 与 `query_pose_gt.txt` 中的 alt 和 yaw。

## 修改的文件

| 文件 | 改动 |
|------|------|
| `pixloc/pixlib/geometry/costs.py` | 新增 `JointFeatureCost` 类 |
| `pixloc/pixlib/models/bundle_lm.py` | 新文件，Schur LM 联合优化器 |
| `main.py` | 新增 `run_joint_experiment` 函数 |

原有定位流程（`DualProcessTask.run()`）未修改。
