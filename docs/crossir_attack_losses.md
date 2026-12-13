# CrossIR：RSA 与 ETA 的损失设计

更新：2026-11-14。**设计结论：RSA 改用连续连通性代理；ETA 保持现有向外偏移 loss。** MapTR 新 RSA 的 100×400 正式实验与审计已完成，Q400 mAP 42.57、UGR 56%，见[新结果报告](shared_gp_rsa_connectivity_results_20261114.md)。原 Chamfer 结果保留为旧 BO 对照。实现、检查和耗时见[实现报告](rsa_connectivity_readiness.md)。

## 1. 为什么采用不同的目标

RSA 关注能否到达目标，可用通路的最窄处余量近似。ETA 的 UPTR 则取决于规划器实际选中的路线；存在一条危险路线，不代表规划器会选择它。二维连通性也没有完整表达车辆朝向、转弯半径和矩形车身，因此不能等同于 Hybrid A*。后者显式搜索车辆运动学状态，见 [Dolgov et al., 2008](https://ai.stanford.edu/~ddolgov/papers/dolgov_gpp_stair08.pdf)。

一个更强但暂不采用的 ETA 方向是：**保持预测地图可达，同时切断所有位于真实安全区域内的通路。** 在相同几何模型下，这会迫使任何可行路线离开安全区域，减少对选路策略的依赖。但它需要额外连通性计算和“仍可达”条件，目标更苛刻，也未验证比现有 loss 更好。当前没有证据支持继续增加这种复杂度。

已有 100 帧 Q400 缓存的诊断如下；AUROC 越高，表示对原规划失败标签的区分越好，并非攻击成功率：

| 候选目标 | 对照标签 | 原 loss AUROC | 新代理 AUROC |
|---|---|---:|---:|
| RSA 连续连通性 | UGR | 0.611 | **0.766** |
| ETA 轻量选路风险 | UPTR | **0.783** | 0.689 |
| ETA 无选路几何风险 | UPTR | **0.783** | 0.697 |

Q100/Q200 对原 UGR/UPTR 的比较方向相同。数字和来源哈希见 [缓存诊断记录](results/attack_loss_cache_validation_20261114.json)。这些地图由旧 loss 选出；诊断支持目标选择，不证明新 RSA 搜索一定提高 UGR。

## 2. RSA：压低通向目标的最大瓶颈余量

所有 loss 均最小化。令攻击位置集合为 \(P\)，其对应预测边界障碍点集为 \(\widehat B(P)\)。

\[
C_g(P)=\max_{\pi:e\leadsto\Omega_g}\;\min_{x\in\pi}d\bigl(x,\widehat B(P)\bigr),
\qquad
\boxed{\mathcal L_{\mathrm{RSA}}(P)=\min_{g\in T}\frac{C_g(P)}{r+C_g(P)}}.
\]

| 符号 | 含义 |
|---|---|
| \(e\) | 真实 ego 起点，不使用虚拟锚点 |
| \(\Omega_g\) | 目标 \(g\) 的到达区域，沿用 1.5 m 位置容差 |
| \(T\) | 攻击前固定的目标集合：干净地图上原规划器可达，且干净连通性代理也可达的目标 |
| \(\pi\) | 固定 ROI 内从 ego 到目标区域的二维曲线；不施加朝向或转弯半径约束 |
| \(d(x,\widehat B)\) | 点 \(x\) 到预测边界障碍点集的最近距离 |
| \(C_g\) | 所有候选通路中，最宽一条通路的最窄处余量 |
| \(r\) | 车宽的一半，沿用 1 m，用于归一化 |

**含义：即使最宽的通路也变窄，就更可能无法通过。** 外层取 min 表示让至少一个预先确定的目标难以到达；不要求保住主路。若只攻击指定转向目标，需在搜索前将 \(T\) 固定为该目标，不能事后改选。

计算步骤：

1. 从预测地图提取边界，沿用规划评估的置信度阈值、NMS、每条边界 50 点采样与 ego 内障碍处理。
2. 在固定 ROI（\(x\in[-15,15],y\in[0,30]\)）建立 0.5 m、8 邻接栅格；边权为**整条栅格边**到预测障碍点的最小距离。从 ego 做一次最宽路传播，得到所有目标区域的 \(C_g\)。保留低余量的边，不先按 \(r\) 删除，否则会丢失连续反馈。
3. 代入公式，取各目标 loss 的最小值。\(T\) 只在干净输入上确定一次；已有验证的 280 个目标排除 28 个原本不可达目标，另无代理不一致目标，100 帧均保留。

不使用 \([C_g-r]_+\) 截断：低于车宽要求后仍保留排序。关键样本 `750123005f1d4566a68270072997382b` 的 Q200/Q400 得分分别为 **0.4569 / 0.4940**，正确偏好 Q200 的不可达地图；但粗栅格按 \(C_g\le r\) 分类仍会把 Q400 误判为不可达。它是优化代理，不是可达性证明。

若没有预测障碍，按开放空间处理（loss 为 1），不能当成隔断成功；若 \(T\) 为空，标记不适用，不记为成功或静默删除样本。ROI 外不允许绕行；此近似不处理 goal 朝向、完整车身和规划超时。每次 query 需要距离计算和一次二维图传播，服务器缓存计时平均约 45.7 ms；含模型与 BO 的完整在线耗时尚未实测。

## 3. ETA：保持现有向外偏移目标

\[
u_i=\frac{b_i-c_i}{\|b_i-c_i\|+\varepsilon},
\qquad
\boxed{\mathcal L_{\mathrm{ETA}}(P)=-\frac1n\sum_{i=1}^{n}\bigl(\widehat b_i(P)-b_i\bigr)^\top u_i}.
\]

| 符号 | 含义 |
|---|---|
| \(\widehat b_i(P)\) | 匹配到的预测目标边界第 \(i\) 个点 |
| \(b_i\)、\(c_i\) | GT 目标边界、对应分支中心线分别按归一化弧长重采样后的第 \(i\) 个点 |
| \(u_i\) | 从中心线指向 GT 边界的外向参考方向 |
| \(n\)、\(\varepsilon\) | 参与计算的预测点数；数值稳定项 \(10^{-6}\) |

**含义：预测边界向外偏移越大，loss 越低；向内偏移受惩罚。** 计算只需重采样、点积和平均，无须选路。现有实现中 outward/inward 权重均为 1，因此 \(-[o_i]_+ + [-o_i]_+=-o_i\)，上式与当前 loss 等价。

沿用现有边界匹配、前方点过滤、点序及重采样方式，不改为世界坐标横截面配对，也不新增路口窗口。公式针对有效匹配；无匹配边界时仍沿用既有特殊分数并单独记录，已完成 Q400 选中结果均为有效匹配。实现来源：[loss 函数](../attack_toolkit/src/utils/utils_attack.py)、[正式 evaluator](../mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py)。

## 4. 论文表述与结果复用

- 可以统一称为**面向不同攻击目标的地图代理损失**：RSA 是目标连通性代理，ETA 是定向边界形变代理。不能称两者都直接优化 planning、拓扑或 pruning。
- RSA 连通性降低不保证发生道路直化；ETA 外移也不保证转弯提前。RSA/ETA 的几何攻击效果与 UGR/UPTR 仍需分别验证。
- 点数及边界分配继续由[原共享 GP 方案](crossir_shared_gp_design_and_pilot.md)处理，不在 loss 中新增点数惩罚。
- ETA 未改目标，可保留已有结果。新 MapTR RSA 正式优化结果已单独报告；旧 Chamfer 结果和缓存重排序均不能标成新 RSA 搜索结果。MGMap 的资格与进行状态另见其 campaign 文档。

建议正文：*We use attack-specific surrogate objectives: goal connectivity for RSA and outward boundary displacement for ETA, and evaluate their downstream effects with the original planner.*
