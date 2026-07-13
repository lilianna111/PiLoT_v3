# Pixel-Perfect SfM 汇报笔记：输入、输出、创新点与 Featuremetric BA 详解

> 论文：**Pixel-Perfect Structure-from-Motion with Featuremetric Refinement**  
> 核心主题：在传统 SfM 流程上加入 **featuremetric refinement**，用 CNN dense feature 的直接对齐来修正 2D keypoints、camera poses 和 3D points。

---

## 1. 一句话概括

传统 SfM 先检测 sparse keypoints，再把这些 keypoint 坐标当作固定观测来估计相机位姿和 3D 点。问题是：keypoint 的二维位置可能不准，误差会传播到几何估计中。

Pixel-Perfect SfM 的核心思想是：

\[
\text{sparse matching 负责建立全局对应关系，dense feature direct alignment 负责局部精修几何。}
\]

它做了两个 refinement：

1. **Featuremetric Keypoint Adjustment, F-KA**  
   在 SfM 之前，修正 sparse keypoints 的 2D 坐标。

2. **Featuremetric Bundle Adjustment, F-BA**  
   在 SfM 之后，联合优化 camera poses 和 3D points。

这篇论文最重要的地方不是“用了神经网络”，而是把传统几何误差：

\[
\|\Pi(T_i,P_j)-p_{ij}\|
\]

改成了 featuremetric 误差：

\[
\|F_i[\Pi(T_i,P_j)]-f^j\|
\]

也就是从 **拟合固定 2D keypoint 坐标** 变成 **让投影位置处的 dense feature 与 reference feature 对齐**。

---

## 2. 传统 SfM 的输入、输出和基本 pipeline

### 2.1 输入

传统 SfM 的输入是一组无序或有序图像：

\[
\{I_i\}_{i=1}^{N}
\]

通常还包括相机内参：

\[
\{C_i\}_{i=1}^{N}
\]

其中：

- \(I_i\)：第 \(i\) 张图像；
- \(C_i\)：第 \(i\) 个相机的内参，包括焦距、主点、畸变等。

### 2.2 输出

传统 SfM 的输出是：

\[
\{R_i,t_i\}_{i=1}^{N}, \quad \{P_j\}_{j=1}^{M}
\]

其中：

- \(R_i,t_i\)：第 \(i\) 张图像的相机位姿；
- \(P_j\in\mathbb{R}^3\)：第 \(j\) 个稀疏 3D 点。

### 2.3 传统 pipeline

```text
输入多张图像
↓
检测 sparse keypoints
↓
计算 descriptors
↓
两两图像匹配，得到 matches
↓
几何验证，例如 RANSAC + Fundamental / Essential Matrix
↓
建立 tracks
↓
初始化两视图 / 增量式添加图像
↓
三角化 3D points
↓
PnP 注册新图像
↓
Bundle Adjustment 联合优化 poses 和 3D points
↓
输出 sparse reconstruction
```

---

## 3. 传统 SfM 里的关键概念

### 3.1 Keypoint

图像中检测出来的局部兴趣点，记为：

\[
p_u=(x_u,y_u)
\]

它是一个二维坐标。

### 3.2 Descriptor

每个 keypoint 还有一个描述子：

\[
d_u\in\mathbb{R}^{D}
\]

descriptor 用来判断两个 keypoints 是否可能对应同一个真实 3D 点。

### 3.3 Match

如果两个图像中的 keypoints 外观相似，则得到一个匹配：

\[
u \leftrightarrow v
\]

意思是：keypoint \(u\) 和 keypoint \(v\) 可能是同一个 3D 点在不同图像中的投影。

### 3.4 Track

**Track 是同一个 3D 点在多张图像中的 2D 观测集合。**

假设一个 3D 点 \(P_j\) 被三张图看到：

\[
P_j \rightarrow p_{1,a},\quad P_j \rightarrow p_{2,b},\quad P_j \rightarrow p_{3,c}
\]

那么这个 3D 点的 track 是：

\[
T(j)=\{(1,a),(2,b),(3,c)\}
\]

意思是：第 \(j\) 个 3D 点在第 1、2、3 张图里分别对应这些 keypoints。

### 3.5 Tentative track

**Tentative track 是还没有经过几何验证的候选 track。**

它来自 descriptor matching 的连接关系。例如：

```text
I1 中的点 A  ——  I2 中的点 B  ——  I3 中的点 C
```

这三个点被匹配边连起来，所以暂时认为它们可能来自同一个 3D 点。但此时还没有经过几何验证，所以可能有错误匹配。

---

## 4. 传统 Bundle Adjustment

传统 BA 是 SfM 的核心全局优化步骤。

### 4.1 优化变量

传统 BA 同时优化：

\[
\{R_i,t_i\}_{i=1}^{N},\quad \{P_j\}_{j=1}^{M}
\]

也就是所有相机位姿和所有 3D 点。

### 4.2 重投影误差

第 \(j\) 个 3D 点 \(P_j\) 在第 \(i\) 张图像中的投影为：

\[
\hat p_{ij}=\Pi(R_iP_j+t_i,C_i)
\]

其中：

- \(R_iP_j+t_i\)：把世界坐标中的 3D 点变换到第 \(i\) 个相机坐标系；
- \(C_i\)：相机内参；
- \(\Pi(\cdot)\)：相机投影函数；
- \(\hat p_{ij}\)：预测投影位置。

图像中检测到的 keypoint 观测是：

\[
p_u
\]

传统 BA 的 residual 是：

\[
r^{\text{BA}}_{ij}=\Pi(R_iP_j+t_i,C_i)-p_u
\]

目标函数是：

\[
E_{\text{BA}}
=
\sum_j
\sum_{(i,u)\in T(j)}
\left\|
\Pi(R_iP_j+t_i,C_i)-p_u
\right\|_{\gamma}
\]

### 4.3 传统 BA 的局限

传统 BA 假设 keypoint 观测 \(p_u\) 是准确的。

但实际检测到的 keypoint 可以写成：

\[
p_u=p_u^*+\epsilon_u
\]

其中：

- \(p_u^*\)：真实投影位置；
- \(\epsilon_u\)：keypoint 检测误差。

传统 BA 优化的是：

\[
\Pi(R_iP_j+t_i,C_i)\approx p_u
\]

如果 \(p_u\) 本身有误差，那么 BA 会让 camera pose 和 3D point 去拟合一个有偏的观测。

---

## 5. Pixel-Perfect SfM 的输入、输出和 pipeline

### 5.1 输入

Pixel-Perfect SfM 的输入和传统 SfM 类似：

\[
\{I_i\}_{i=1}^{N},\quad \{C_i\}_{i=1}^{N}
\]

此外还需要：

1. Sparse local features：

\[
\{p_u^0,d_u\}
\]

其中：

- \(p_u^0\)：原始检测到的 keypoint 位置；
- \(d_u\)：对应 descriptor。

2. Sparse feature matches：

\[
(u,v)
\]

3. CNN dense feature maps：

\[
F_i\in\mathbb{R}^{W\times H\times D}
\]

其中：

- \(F_i[p]\)：第 \(i\) 张图像在位置 \(p\) 处的 \(D\) 维 dense feature；
- \(p\) 可以是小数坐标，通过插值采样。

### 5.2 输出

Pixel-Perfect SfM 的输出是 refined SfM reconstruction：

\[
\{R_i^*,t_i^*\},\quad \{P_j^*\}
\]

并且中间还会得到 refined keypoints：

\[
p_u^0\rightarrow p_u^*
\]

### 5.3 总体 pipeline

```text
输入图像
↓
检测 sparse keypoints 和 descriptors
↓
两两图像匹配，形成 tentative matches / tentative tracks
↓
CNN 提取每张图像的 dense feature map
↓
Step 1：Featuremetric Keypoint Adjustment
    在 SfM 之前，根据 dense feature consistency 修正 2D keypoints
↓
常规 SfM
    几何验证、三角化、PnP、传统 BA
↓
Step 2：Featuremetric Bundle Adjustment
    在 SfM 之后，根据 dense feature consistency 联合优化 camera poses 和 3D points
↓
输出 refined camera poses 和 refined 3D points
```

---

## 6. 创新点总结

### 创新点 1：把 dense feature direct alignment 引入 sparse SfM

传统 SfM 为了可扩展性，只使用 sparse keypoints。Dense matching 虽然更精细，但计算量太大，不适合大规模 SfM。

Pixel-Perfect SfM 的策略是：

\[
\text{sparse keypoints 建立全局对应，dense features 做局部精修。}
\]

它不是全图 dense matching，而是在已有 sparse correspondences 或 3D geometry 附近做 direct feature alignment。

### 创新点 2：在几何验证前修正 2D keypoints

传统流程中，keypoint 一旦检测出来，后面就当作固定观测。

Pixel-Perfect SfM 在几何验证前先优化：

\[
p_u^0\rightarrow p_u
\]

这样可以减少 keypoint 定位误差，提高几何验证和后续 SfM 的可靠性。

### 创新点 3：在 SfM 后用 featuremetric BA 联合优化 pose 和点云

传统 BA 优化的是重投影误差：

\[
\|\Pi(R_iP_j+t_i,C_i)-p_u\|
\]

Pixel-Perfect SfM 改成优化 featuremetric error：

\[
\|F_i[\Pi(R_iP_j+t_i,C_i)]-f^j\|
\]

这使优化不再只拟合一个固定 keypoint 坐标，而是利用投影位置附近的 dense feature 信息。

### 创新点 4：reference feature 机制

在 Featuremetric BA 中，每个 3D track 选择一个稳定的 reference feature：

\[
f^j
\]

所有观测都与它对齐。

这样可以把两两特征比较的复杂度从：

\[
O(n^2)
\]

降低为：

\[
O(n)
\]

其中 \(n\) 是一个 track 中的观测数。

---

## 7. Step 1：Featuremetric Keypoint Adjustment

这一部分不是本汇报重点，但需要讲清楚它在整体流程中的位置。

### 7.1 发生位置

F-KA 发生在 SfM 之前：

```text
Sparse feature matching
↓
Featuremetric Keypoint Adjustment
↓
Geometric verification
↓
SfM
```

### 7.2 输入

对一个 tentative track \(j\)，已知：

- tentative matches：\((u,v)\in M(j)\)；
- 原始 keypoint 坐标：\(p_u^0,p_v^0\)；
- dense feature maps：\(F_i\)。

### 7.3 优化变量

优化的是该 tentative track 里所有 keypoints 的二维坐标：

\[
\{p_u\}
\]

不是优化 pose，也不是优化 3D point。

### 7.4 目标函数

\[
E_{\text{FKA}}^j
=
\sum_{(u,v)\in M(j)}
w_{uv}
\left\|
F_{i(u)}[p_u]-F_{i(v)}[p_v]
\right\|_{\gamma}
\]

其中：

- \(j\)：第 \(j\) 个 tentative track；
- \(M(j)\)：这个 track 内的 matching edges；
- \((u,v)\)：一条匹配边，表示 keypoint \(u\) 和 keypoint \(v\) 被认为可能对应同一个 3D 点；
- \(i(u)\)：keypoint \(u\) 所属的图像编号；
- \(F_{i(u)}[p_u]\)：在第 \(i(u)\) 张图的 dense feature map 上，在位置 \(p_u\) 采样的 feature；
- \(w_{uv}\)：匹配置信度；
- \(\|\cdot\|_\gamma\)：鲁棒损失。

### 7.5 为什么要约束移动范围

如果只根据 feature 相似度优化，点可能漂移到错误的相似纹理位置。

所以通常限制：

\[
\|p_u-p_u^0\|\le K
\]

即 keypoint 只能在原始检测位置附近移动。

---

## 8. Step 2：Featuremetric Bundle Adjustment：重点

这一部分是汇报的重点，也是后续改你自己任务时最有借鉴价值的部分。

### 8.1 发生位置

F-BA 发生在常规 SfM 已经完成之后。

此时已经有：

\[
\{R_i,t_i\},\quad \{P_j\},\quad \{T(j)\}
\]

其中：

- \(R_i,t_i\)：初始相机位姿；
- \(P_j\)：初始 3D 点；
- \(T(j)\)：第 \(j\) 个 3D 点的 track，也就是它在哪些图像中被哪些 keypoints 观测到。

### 8.2 传统 BA 在这里做什么

传统 BA 最小化：

\[
E_{\text{BA}}
=
\sum_j
\sum_{(i,u)\in T(j)}
\left\|
\Pi(R_iP_j+t_i,C_i)-p_u
\right\|_{\gamma}
\]

它让 3D 点投影位置靠近固定的 2D keypoint：

\[
\Pi(R_iP_j+t_i,C_i)\approx p_u
\]

### 8.3 F-BA 改成什么

Pixel-Perfect SfM 不再只让投影点靠近 keypoint 坐标，而是让投影点处采样到的 dense feature 靠近该 3D track 的 reference feature：

\[
E_{\text{FBA}}
=
\sum_j
\sum_{(i,u)\in T(j)}
\left\|
F_i[\Pi(R_iP_j+t_i,C_i)]-f^j
\right\|_{\gamma}
\]

这里：

- \(F_i\)：第 \(i\) 张图像的 dense feature map；
- \(\Pi(R_iP_j+t_i,C_i)\)：当前估计下，第 \(j\) 个 3D 点投影到第 \(i\) 张图像的位置；
- \(F_i[\Pi(R_iP_j+t_i,C_i)]\)：在这个投影位置采样得到的 dense feature；
- \(f^j\)：第 \(j\) 个 track 的 reference feature。

### 8.4 优化变量

F-BA 优化的是：

\[
\{R_i,t_i\}_{i=1}^{N},\quad \{P_j\}_{j=1}^{M}
\]

也就是 camera poses 和 3D points。

注意：F-BA 不是优化 2D keypoint 坐标。它通过改变 pose 和 3D point，使投影位置发生变化，从而让投影位置处的 feature 更一致。

### 8.5 2D 投影位置不是变量，而是中间量

定义投影位置：

\[
\hat p_{ij}=\Pi(R_iP_j+t_i,C_i)
\]

那么 F-BA residual 可以写成：

\[
r_{ij}=F_i[\hat p_{ij}]-f^j
\]

其中：

\[
\hat p_{ij}=\hat p_{ij}(R_i,t_i,P_j)
\]

也就是说，\(\hat p_{ij}\) 由 pose 和 3D point 决定。优化过程不是直接移动 \(\hat p_{ij}\)，而是更新：

\[
R_i,t_i,P_j
\]

使得 \(\hat p_{ij}\) 自动移动到 feature 更一致的位置。

---

## 9. Reference feature \(f^j\) 的作用

### 9.1 为什么需要 reference feature

对于一个 3D 点 \(P_j\)，它可能被多张图像看到：

\[
F_{i_1}[\hat p_{i_1j}],
F_{i_2}[\hat p_{i_2j}],
\dots,
F_{i_n}[\hat p_{i_nj}]
\]

理论上，它们都对应同一个物理点，所以应该一致。

一种直接做法是两两比较：

\[
\sum_{a,b}
\left\|
F_{i_a}[\hat p_{i_aj}]-F_{i_b}[\hat p_{i_bj}]
\right\|
\]

但这样有两个问题：

1. 复杂度是 \(O(n^2)\)；
2. 没有固定锚点，优化容易漂移。

所以 Pixel-Perfect SfM 为每个 track 选择一个 reference feature：

\[
f^j
\]

然后所有观测都向这个 feature 对齐：

\[
\sum_i
\left\|
F_i[\hat p_{ij}]-f^j
\right\|
\]

复杂度变成：

\[
O(n)
\]

### 9.2 reference feature 怎么选

对 track \(j\)，先收集当前所有观测 feature：

\[
\{f_u^j\}
\]

先求一个 robust mean：

\[
\mu^j
=
\arg\min_{\mu}
\sum_{f\in\{f_u^j\}}
\|f-\mu\|_{\gamma}
\]

然后从已有观测 features 中选择最接近 robust mean 的那个作为 reference feature：

\[
f^j
=
\arg\min_{f\in\{f_u^j\}}
\|\mu^j-f\|
\]

所以 \(f^j\) 不是网络新生成的，也不是自由变量。它是从该 track 的已有观测特征中选出来的一个稳定 feature anchor。

### 9.3 reference feature 固定吗

在一次 F-BA 优化中，\(f^j\) 通常固定。

优化变量是：

\[
R_i,t_i,P_j
\]

而不是：

\[
f^j
\]

这样做的作用是防止所有观测一起漂移。

---

## 10. F-BA 的数学优化过程

### 10.1 residual 定义

对每个观测 \((i,u)\in T(j)\)：

\[
r_{ij}(\theta)
=
F_i[\Pi(R_iP_j+t_i,C_i)]-f^j
\]

其中：

\[
\theta=\{R_i,t_i,P_j\}
\]

### 10.2 非线性最小二乘

F-BA 优化问题是：

\[
\min_{\theta}
\sum_{j}
\sum_{(i,u)\in T(j)}
\rho\left(
\|r_{ij}(\theta)\|^2
\right)
\]

这是一个非线性最小二乘问题。

### 10.3 一阶线性化

在当前估计 \(\theta^k\) 附近，对 residual 线性化：

\[
r(\theta^k+\Delta\theta)
\approx
r(\theta^k)+J\Delta\theta
\]

其中：

\[
J=\frac{\partial r}{\partial \theta}
\]

是 residual 对优化变量的 Jacobian。

### 10.4 LM 求解

LM 更新解下面的方程：

\[
(J^TWJ+\lambda I)\Delta\theta
=
-J^TWr
\]

其中：

- \(W\)：权重矩阵，可由鲁棒核和观测权重得到；
- \(\lambda\)：LM damping 参数；
- \(\Delta\theta\)：本次迭代要求解的变量增量。

更新后得到新的：

\[
R_i^{k+1},t_i^{k+1},P_j^{k+1}
\]

---

## 11. F-BA 的 Jacobian 链式求导

F-BA 的 residual 是：

\[
r_{ij}=F_i[\hat p_{ij}]-f^j
\]

其中：

\[
\hat p_{ij}=\Pi(R_iP_j+t_i,C_i)
\]

所以 residual 对变量的导数要经过两层：

```text
pose / point 改变
↓
3D 点在图像上的投影位置改变
↓
投影位置处采样到的 feature 改变
↓
feature residual 改变
```

### 11.1 对 3D point 的导数

\[
\frac{\partial r_{ij}}{\partial P_j}
=
\frac{\partial F_i}{\partial p}
\frac{\partial \Pi}{\partial X_c}
\frac{\partial X_c}{\partial P_j}
\]

其中：

- \(X_c=R_iP_j+t_i\)：3D 点在相机坐标系下的坐标；
- \(\frac{\partial F_i}{\partial p}\)：feature map 对图像坐标的空间梯度；
- \(\frac{\partial \Pi}{\partial X_c}\)：投影函数对相机坐标系 3D 点的导数；
- \(\frac{\partial X_c}{\partial P_j}=R_i\)。

### 11.2 对 pose 的导数

用李代数增量表示 pose 更新：

\[
T_i \leftarrow \exp(\Delta\xi_i)T_i
\]

那么：

\[
\frac{\partial r_{ij}}{\partial \xi_i}
=
\frac{\partial F_i}{\partial p}
\frac{\partial \Pi}{\partial X_c}
\frac{\partial X_c}{\partial \xi_i}
\]

其中：

- \(\Delta\xi_i\in\mathbb{R}^6\)：SE(3) 李代数增量；
- \(\frac{\partial X_c}{\partial \xi_i}\)：相机坐标系下 3D 点对 pose perturbation 的导数。

这条链式求导是 featuremetric BA 能优化 pose 和 points 的根本原因。

---

## 12. F-BA 和传统 BA 的本质区别

| 项目 | 传统 BA | Featuremetric BA |
|---|---|---|
| 优化变量 | camera poses + 3D points | camera poses + 3D points |
| residual | 2D 重投影误差 | dense feature 误差 |
| 对齐目标 | 固定 keypoint 坐标 \(p_u\) | track 的 reference feature \(f^j\) |
| 数学形式 | \(\|\Pi(T_i,P_j)-p_u\|\) | \(\|F_i[\Pi(T_i,P_j)]-f^j\|\) |
| 利用的信息 | sparse keypoint 坐标 | 投影位置附近的 dense image feature |
| 优点 | 标准、稳定、可解释 | 能利用局部 dense 信息，减小 keypoint 定位误差影响 |

最核心的区别：

\[
\text{传统 BA：pose 和点去拟合 keypoint 坐标。}
\]

\[
\text{F-BA：pose 和点去让投影位置处的 feature 与 reference feature 对齐。}
\]

---

## 13. F-BA 为什么能优化点云

传统 BA 中，如果某个 3D 点位置不准，投影位置会偏离 keypoint：

\[
\Pi(T_i,P_j)\neq p_u
\]

F-BA 中，如果某个 3D 点位置不准，投影位置会落到错误的图像位置，使得采样到的 feature 不匹配：

\[
F_i[\Pi(T_i,P_j)]\neq f^j
\]

优化器通过 feature residual 的梯度知道：

\[
P_j \text{ 应该往哪个方向移动，才能让投影位置处的 feature 更接近 } f^j
\]

因此它可以反向修正 3D 点的位置。

这个过程不是显式找一个新的 2D 匹配点，而是通过：

\[
\frac{\partial F_i}{\partial p}
\frac{\partial \Pi}{\partial P_j}
\]

把 feature 对齐误差传回 3D 点。

---

## 14. 这篇论文的重点汇报逻辑

给没看过论文的人汇报时，可以按下面顺序讲。

### 第一步：传统 SfM 的问题

传统 SfM 依赖 sparse keypoints。Keypoint 坐标不准会影响几何验证、三角化、PnP 和 BA。

### 第二步：论文的核心想法

不放弃 sparse matching，因为它适合大规模全局对应；但在 refinement 时使用 dense feature direct alignment，让局部几何更精确。

### 第三步：两阶段 refinement

```text
Stage 1：SfM 前，修 2D keypoints
Stage 2：SfM 后，修 camera poses 和 3D points
```

### 第四步：重点讲 F-BA

传统 BA：

\[
\min_{R,t,P}\sum\|\Pi(R_iP_j+t_i)-p_u\|
\]

Featuremetric BA：

\[
\min_{R,t,P}\sum\|F_i[\Pi(R_iP_j+t_i)]-f^j\|
\]

### 第五步：解释 reference feature

每个 track 选一个 reference feature \(f^j\)，所有观测都和它对齐，避免两两比较带来的 \(O(n^2)\) 复杂度。

### 第六步：解释优化怎么做

通过 LM 求解非线性最小二乘，Jacobian 链路是：

\[
\frac{\partial r}{\partial \theta}
=
\frac{\partial F}{\partial p}
\frac{\partial \Pi}{\partial \theta}
\]

其中 \(\theta\) 可以是 pose，也可以是 3D point。

---

## 15. 和我们后续任务的关系

我们后续任务并不是直接复现完整 Pixel-Perfect SfM，而是借鉴它的第二阶段：

\[
\text{Featuremetric Bundle Adjustment}
\]

尤其是这件事：

\[
\text{用 feature residual 联合优化 pose 和 3D points。}
\]

对于我们的 reference / query direct alignment 任务，可以把 Pixel-Perfect SfM 的 F-BA 形式改写为：

\[
r_j
=
F^q[\pi(K,T_q^{-1},P_j^W)]-F^r[p_j^r]
\]

其中：

- \(F^q\)：query feature map；
- \(F^r\)：reference feature map；
- \(p_j^r\)：reference 图像上的固定像素；
- \(P_j^W\)：该 reference pixel 对应的 3D point；
- \(T_q\)：query pose。

如果固定 query GT pose，只优化 reference point cloud：

\[
\min_{P_j^W}
\sum_j
\rho\left(
\|F^q[\pi(K,T_{q,GT}^{-1},P_j^W)]-F^r[p_j^r]\|^2
\right)
+
\lambda_P\sum_j\|P_j^W-P_{j,0}^W\|^2
\]

如果 query pose 也有噪声，则联合优化：

\[
\min_{T_q,P_j^W}
\sum_j
\rho\left(
\|F^q[\pi(K,T_q^{-1},P_j^W)]-F^r[p_j^r]\|^2
\right)
+
\lambda_P\sum_j\|P_j^W-P_{j,0}^W\|^2
+
\lambda_T\|\log(\tilde T_q^{-1}T_q)^\vee\|^2
\]

这就是我们当前工作和 Pixel-Perfect SfM 最直接的连接。

---

## 16. 汇报时可以用的简短总结

Pixel-Perfect SfM 的核心贡献是把传统 SfM 中依赖 sparse keypoint 坐标的几何优化，扩展为基于 dense feature direct alignment 的 featuremetric refinement。它先在 SfM 前通过 feature consistency 修正 2D keypoints，再在 SfM 后通过 featuremetric BA 联合优化 camera poses 和 3D points。最关键的 F-BA 不再最小化重投影点与固定 keypoint 的距离，而是最小化 3D 点投影位置处的 dense feature 与该 track reference feature 的差异。因此，它能够利用局部 dense image information 反向修正相机位姿和点云几何。

