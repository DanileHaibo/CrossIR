# MapTR K_max 消融契约与执行记录

Experiment mode: `ablation`。Execution style: `standard_controlled`。2026-11-14 用户授权今晚启动；仅本地维护表格，不修改 Overleaf。外层 project 目录属于 TrustedSOP，因此本契约沿用 TwinIR 代码仓的 docs 记录约定。

## 问题与冻结范围

在相同总查询预算下，提高可部署光源数量的上限，能否改善地图与规划影响？这是能力上限的消融，不是固定使用恰好 K 个源。每次允许 `1 <= k <= K_max`，两条边界之间的分配和位置共同搜索。

| K_max | RSA | ETA |
|---:|---|---|
| 1 | 新跑，100×400 | 新跑，100×400 |
| 2 | 新跑，100×400 | 新跑，100×400 |
| 3 | 复用已审计结果，mAP 42.57 / UGR 56% | 复用已审计结果，mAP 42.03 / UPTR 34% |
| 4 | 新跑，100×400 | 新跑，100×400 |

- 新增六组，模型调用上限 **240,000**；每组 100 个原官方 token、seed=0、每帧总计400次，含1 clean、36初始化和363 BO。保存同一轨迹的 q100/q200/q400，不重开预算。
- RSA 使用 `ego_connectivity_v1`、原冻结 clean 目标资格；ETA 保持已有 outward loss。原模型/权重、infos、GT/goals、renderer、power=3000、beam=40°、z=-1.84、RSA间距3 m / ETA间距1e-3 m、NMS/阈值与原规划器/超时不变。
- 只扩展 GP 槽数与候选上限。K 个槽对应3K维；不同 K 是独立实验，不在它们之间免费共享已优化的观测。保留每 allocation 128 个候选及原局部32个扰动规则。
- 初始化固定36次，按原循环适配 K；K=1/2/4 的名义点数分层初始化分别36/18/9次。不可行分配沿用原 fallback；因此不能宣称纯粹只改变最后实际使用的源数。
- K=1 也允许选择 target 或 compensation，不等同于论文的单点 Blind。K_max=3 轨迹中取 best<=1/2 不能代替本次独立 K=1/2 搜索。
- 单 seed、有限预算下 K 越大不保证效果单调，不能依据结果改预算、增 seed 或调整 loss。

## 实现与验收

可编辑：`shared_gp.py` 的可变槽/ARD长度、evaluator 的 max_points 配置/保存、campaign 参数和队列。只读：模型、数据、loss 数学定义、规划实现、已完成K3原始结果、Overleaf。

成功条件：K3 默认提案与原实现相同；K1/2/4 不产生超额源，特征维度正确；每组实际400次/帧、399攻击观测、完整三个检查点；mAP/UGR/UPTR从原缓存评估并经 full audit 重算一致。每帧记录实际源数和边界分配，展示 source-count histogram。

新入口 `run_shared_gp_ablation.sh`，队列 `tools/run_k_ablation_queue.py`，顺序 K1→K2→K4，每个 K 下 RSA/ETA。最多同时两组；每组固定2个模型CPU和3个规划CPU，共10核，避开MGMap当前16–19号4核。GPU须有余量，真实门控占每组首帧q1/q2，不额外增加查询。

每组独立 log root 和 tag，保留失败，不自动重试。单组失败不抹除其他组，队列继续独立条件，最终状态需明确哪些失败。新的独立运行时目录避免覆盖正在运行的 MGMap/原 MapTR runtime。只用已有 GT/clean 规划缓存，不重复 clean planning。

停止标准：六组都完成指定预算及审计，或某组异常后保留其状态供核查。六组搜索与1800个规划case可能超过一晚；今晚的目标是通过真实接入并启动有界队列，不承诺当晚全部完成。

## 指标与产物

主指标：RSA UGR、ETA UPTR（原sample-level百分率，越高攻击影响越大）；辅指标：map mAP（越低地图精度越差）、各类AP、实际源数、耗时、异常和合法timeout。比较K=1/2/3/4的Q400，并保留Q100/Q200预算曲线。不能把UGR称为新攻击成功率或真实碰撞率。

结果源：每组 `full_audit.json`、`search_manifest.json`、逐查询日志、状态及快照、300份planning case与输入签名。实测值才填入 `docs/local_k_ablation_results.md`，队列状态不是完成证据。

Execution state: **RUNNING / QUEUE STARTED**。

- 独立服务器目录 `/root/TwinIR-K-ablation`；原 MapTR/MGMap runtime 未被覆盖，原 `shared_gp.py` 仍保持 K≤3 版本。
- Runtime overlay `19378c3c5956fda1c782b57f6ff982b74455152f`；基底为已验证的 MapTR runtime `2c52ad3`，基底记录和逐文件哈希保存在 `runtime_base.json` / `ablation_deployment.json`。
- 香港时间 2026-11-14 23:40 启动，队列 PID `116479`。入口：`/root/maptr-env/bin/python -u tools/run_k_ablation_queue.py`，工作目录为上述独立目录。
- 首批 RSA K1 / ETA K1 均已通过正式 q1/q2 真实门控并继续搜索；K2 和 K4 各两组排队。尚无这些新条件的完整结果。
- 状态：`logs/k_ablation/queue_status.json`；逐组日志与 `full_audit.json` 在 `logs/k_ablation/{rsa,eta}_k{1,2,4}/`；输出根 `outputs/k_ablation/maptr/`，各条件 tag 独立。
- 28 项本机测试及服务器 K-cap 检查通过；默认K3与旧实现44次提案/观测/RNG严格一致。该兼容检查没有新增真实模型调用。
- 正式完成以各组 full audit 为准，队列 RUNNING 和真实门控 PASS 不等同于消融结果已完成。

## 2026-11-15 完成结果更新

K1、K2 的 RSA/ETA 四组均已完成：每组100帧、40,000模型调用、全部300组规划和三个检查点，full audit及底层规划率重算均通过。全部clean mAP为47.10，权重/infos/annotations哈希与K3一致。没有重新运行模型或planning来补表，直接核验已生成的完整指标。

Q400：RSA K1 `45.74 / 41%`、K2 `43.72 / 49%`，对照K3 `42.57 / 56%`（mAP / UGR）；ETA K1 `45.23 / 23%`、K2 `44.28 / 35%`，对照K3 `42.03 / 34%`（mAP / UPTR）。ETA K2与K3只有1帧差异，不认定稳定优越或强制单调。

本次快照中K4两组各完成23/100帧，仍运行，完整指标留空。实时状态仍以服务器queue/status为准。结果及Q100/Q200/Q400明细已填[本地消融表](local_k_ablation_results.md)，可复核数据在 `docs/results/k_max_ablation_progress_20261115.json`，原审计包SHA256为 `5a8a3388b1394217e98b60c7938c244f33c49d5192dd5aec0852633fb4668cda`。
