# RSA 连通性 loss：实现检查与耗时

**后续正式运行已完成**，见[100 帧正式结果](shared_gp_rsa_connectivity_results_20261114.md)。以下保留正式运行前的实现检查记录，不能用这些缓存测试代替后续实测结果。

状态（2026-11-14）：**已实现并通过缓存/模拟接口检查；正式搜索 NOT RUN。** ETA 保持原 loss 和结果。本次没有调用真实模型或 Hybrid A*，服务器验证使用独立临时副本。

## 实现范围

- [连通性 loss](../attack_toolkit/src/search/rsa_connectivity.py)：从真实 ego 出发，对全部预测边界计算整条栅格边的余量，一次最宽路传播覆盖全部 goal，再取连续 loss 的最小值。不加主路保通限制。
- [缓存预检查](../attack_toolkit/src/search/rsa_connectivity_inputs.py)：只读取已有 clean 地图、clean 轨迹和固定 goals，核对文件哈希、模型/数据指纹及车辆参数，冻结目标集合。缺失或不适用样本会明确停止，不替换或删除样本。
- [evaluator](../mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py)：增加独立 RSA 分支与耗时日志。旧 ETA/Chamfer 评分分支保持原样。第一次真实 clean 调用仍计入 400 次预算，并校验预测边界是否与 clean 缓存一致。
- [新 RSA 入口](../scripts/run_shared_gp_rsa_connectivity.sh)：显式使用 `rsa_loss=ego_connectivity_v1` 和新 tag `shared_gp_k3_q400_rsa_connectivity_v1`，仅运行 RSA。`K_max=3`、400 次总调用、Q100/Q200/Q400、seed=0 和部署域均沿用原方案；四例兼容域仍显式使用 `legacy`。

原 `run_shared_gp_maptr.sh` 保留作旧实验复现；没有把其默认 loss 静默换掉。新版本检查输出 manifest 和状态版本，拒绝续跑旧 Chamfer 状态。新入口的 `--eval chamfer` 是地图 mAP 的评估选项，搜索 loss 由 `rsa_loss` 决定。

边距离计算使用 KD-tree 排除不可能更近的障碍点，随后计算精确的点到线段距离：若某点能改进当前上界 \(U\)，它到边中点的距离必不超过 \(U+\text{半边长}\)。因此加速不改变距离定义，也没有用端点采样替代整条边检查。无需新增依赖。

## 已完成的检查

- 本机与服务器环境的 **21 项测试通过**，覆盖精确距离、窄通路连续排序、多个固定目标、取消主路保护、空地图、缓存损坏、旧状态拒绝、模拟 evaluator 的调用计费/异常持久化以及 ETA 分支。
- 100 张 clean 地图及 Q100/Q200/Q400 的 300 张攻击缓存全部通过。服务器新 loss 与此前独立诊断的最大差异为 `1.11e-16`，余量最大差异 `3.55e-15`。
- 100 帧均有有效目标：280 个 goals 排除 28 个原本不可达目标，保留 252 个，无新增代理不一致目标。目标集合不随攻击地图更新。
- 关键样本的 Q200/Q400 loss 为 **0.4569 / 0.4940**，仍正确偏好 Q200 的不可达地图。
- 原 ETA loss 函数、Shared-GP 搜索模块、历史 launcher 字节内容不变；legacy 评分分支 AST 与提交 `7f95f9d` 一致。原 RSA/ETA 两次 clean 缓存的 100 帧障碍点也完全相同。
- Python 3.8 语法、shell 语法和 diff 空白检查通过。正式模型前向与端到端搜索未运行；模拟接口检查不替代真实模型烟测。

## 计算耗时

在原服务器环境，用官方顺序前 20 帧的三个检查点（60 张不同地图）重复 5 次，得到 300 次纯 CPU loss 计时；文件读取和一次性目标准备不计入每次 loss。

| 项目 | 实测 / 估算 |
|---|---:|
| 全部 100 帧 clean 预检查与目标准备 | 6.53 s，单次准备 |
| 每张图 loss 平均值 | **45.68 ms** |
| 每张图 loss 中位数 / P95 | 43.75 / 60.23 ms |
| 每帧 400 次的额外耗时 | **约 18.3 s** |
| 100 帧 × 400 次的额外串行耗时 | **约 30.5 min** |

平均耗时由预处理 1.12 ms、距离计算 30.19 ms、图传播 14.35 ms 等组成。旧 RSA 日志的渲染、推理、旧 loss 和调用前状态保存平均约 501 ms/次；新 loss 约相当于这一阶段的 **9.1%**，不是整个实验耗时增加比例。

估算保守地加入完整新 loss 时间，没有扣除旧 Chamfer 时间。它不包含 BO 提议、其余状态保存、最终完整 planning，也不保证新搜索下的所有地图有相同耗时。实现规模和 CPU 开销目前没有发现阻止提交的问题；不据此承诺整轮完成时间或 UGR 提升。

来源：[服务器计时摘要](results/rsa_connectivity_readiness_20261114.json)。原始报告及旧缓存保持不变，保存于本地 ignored outputs；摘要含其 SHA256 和实现哈希。

## 复核与后续运行

只复核缓存、不运行模型或规划器：

```bash
python tools/check_rsa_connectivity.py \
  --reference-root dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400 \
  --timing-frames 20 --repeats 5 --output /tmp/rsa_connectivity_new_check.json
```

该工具拒绝覆盖已有报告；可用 `--expected-diagnostic` 指定原连续 loss 诊断 JSON，核对全部 300 张攻击地图。正式运行前需把此分支同步到服务器并激活原 MapTR 环境，再显式调用新 RSA 入口。本次未执行该入口，ETA 不需重跑。
