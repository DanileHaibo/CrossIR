# CrossIR：共享 GP 的可变点数搜索与最小实验方案

状态：**COMPLETE / FULL-PANEL AUDIT PASSED**

设计日期：2026-11-13；执行状态更新：2026-11-14

代码基准：`f0d9271`（`main`）

工作分支：`design/shared-gp-k3-pilot`

本文保留算法与实验契约。RSA/ETA 均已完成原 100 样本的 400 次调用及三个检查点评估，全量审计通过。实测对比见 [shared_gp_results_20261114.md](shared_gp_results_20261114.md)；执行记录、兼容性修复和恢复路径见 [shared_gp_execution.md](shared_gp_execution.md)。实验属于 `standard_controlled`，不属于 autoresearch loop。

**后续 loss 修订（2026-11-14）：** [RSA/ETA 损失说明](crossir_attack_losses.md)确定 RSA 采用连续目标连通性代理、ETA 保持现有向外偏移 loss。新 MapTR RSA 的 100×400 实验与审计已完成，见[新结果报告](shared_gp_rsa_connectivity_results_20261114.md)；本文原 COMPLETE 状态与旧 RSA 结果仍对应 Chamfer 协议，不能混用。

**当前冻结范围：MapTR + Shared-GP-BO，仅 RSA、ETA 两条实验流程；官方 100 个样本，seed=0，`K_max=3`，每样本每个 objective 总共最多 400 次模型调用。保存累计第 100、200、400 次调用时的结果。全矩阵预算上限 80,000 次调用。** 本范围替代初版的三方法、两个 K-cap、10 样本矩阵。

## 1. 本轮要回答什么

**MapTR 上，共享 GP 在每样本总共 400 次模型调用、最多三个攻击源的限制下，能取得怎样的地图与规划影响，实际使用多少个源？与可核实的历史 Blind/TwinIR 结果相比表现如何？**

- 仅执行一个搜索方法：`Shared-GP-BO`，分别处理 RSA、ETA；不新增 Greedy-Q 或联合随机对照。
- 唯一点数上限为 `K_max=3`；不单独运行 `K_max=1` 或 `K_max=2` 实验。
- `K_max` 是上限，不是强制使用的点数；输出允许一个、两个或三个点。
- 400 是单个样本、单个 objective 的总模型调用预算，单点、双点、三点候选共同消耗；不是各 400 次。
- 第 100、200、400 次的结果来自同一条搜索轨迹，不分别重跑。
- 不重新运行旧版 Blind/TwinIR 的完整历史实验；论文和仓库旧数字保留为历史参考。
- 本轮不隔离 BO、联合位置搜索和额外光源各自的贡献；不能宣称已证明同 K/Q 下优于贪心或随机搜索。严格公平对照留作另行决定的后续工作。

所有“更好、更省查询、共享 GP 有益”的表述目前都是待检验假设。

## 2. 现有代码与可复用证据

### 2.1 已核查的执行路径

| 组件 | 当前行为 | 对新实验的影响 |
|---|---|---|
| [主实验入口](../scripts/run_full_tables_pipeline.sh) | MapTR 先跑 Blind，再向 Dual 传入对应的最佳位置文件 | 不能把取得这些位置的查询当作免费信息 |
| [Blind 搜索](../mmdetection3d/mmdet3d/apis/train_blind_attack.py) | 沿目标边及附近生成位置，按几何评分保留至多 400 个候选；存在提前退出 | `total_locs=400` 不是完整、统一的模型调用计数 |
| [Dual 搜索](../mmdetection3d/mmdet3d/apis/train_invisible_dual_attack.py) | 固定 Blind 主点，评价约 400 个第二点；RSA 可追加扩展轮次；只在 loss 改善时保留第二点 | 历史“双点 400”不是端到端总共 400 次查询 |
| [候选与损失工具](../attack_toolkit/src/utils/utils_attack.py) | RSA 依赖直化目标接触的边，并可能回退至直化目标线；ETA 使用整条 reference edge | 新搜索使用预先冻结的域；与历史候选域的差异必须披露 |
| [数字光效](../attack_toolkit/src/utils/utils_invisible_dual_attack.py) | `generate_invisible_light_blind` 复用 Blind lens-flare 实现 | 不将旧说明文档的紫色光效当作当前执行事实 |
| [规划器](../attack_toolkit/src/planners/HybridAStar_planner.py) | 统计未规划成功或轨迹违反 GT 边界条件的样本，并按 sample token 去重 | UGR/UPTR 按现有样本口径报告，不改称真实车辆碰撞率 |

本轮只研究 MapTR；不触碰 MGMap/DAMap 的独立实现。

### 2.2 历史数字：不重跑，但分开标注

下表是已有陈述，不是本分支的新测量值。论文来源为本地 TwinIR CVPR 稿提交 `de8b204` 中 `CVPR/sections/method.tex` 和 `CVPR/sections/experiments.tex`；代码文档来源为本仓库 `f0d9271`。

| 来源 / MapTR 条件 | Clean mAP | Attack mAP | 规划指标 Clean → Attack |
|---|---:|---:|---|
| 论文 Blind RSA | 47.10 | 40.11 | UGR 27% → 44% |
| 论文 TwinIR RSA | 47.10 | 38.14 | UGR 27% → **55%** |
| [仓库 RSA 复现说明](REPRO_RSA_DUAL.md)中的 Dual | 47.10 | 38.14 | UGR 27% → **50%** |
| 论文 Blind ETA | 47.10 | 44.43 | UPTR 10% → 27% |
| 论文 TwinIR ETA | 47.10 | 42.08 | UPTR 10% → 30% |

必须保留 `50% / 55%` 分歧，不能挑一个充当已核实基线。追溯时优先查运行机器上的 `summary.json`、样本列表、模型/规划配置和代码版本。

当前 clone 没有跟踪 `mAPs.json`、`summary.json`、`best_attack_locs.json` 或逐查询结果；这些输出被 `.gitignore` 排除。仓库包含官方 100-token 清单，但 `scenes_asymmetric/` 中有 134 个 JSON，不能直接把整个目录当作 100-frame 面板。当前本机也未放置 MapTR checkpoint 和 nuScenes 图像。

历史结果复用规则：

1. **只有汇总数字**：作历史参考行，不用于逐样本配对统计，不填入 `Q=400` 公平对照表。
2. **有逐样本预测**：匹配相同 token、模型、数据和评估器后，可以重算匹配面板的结果；仍不证明查询预算一致。
3. **有逐查询日志**：只有候选域、渲染、loss、初始化和所有成本都与本协议一致时，才能回放截至第 400 次调用的历史轨迹作预算匹配比较；本轮不为缺失日志重新运行旧方法。
4. 缓存的最佳点可以用作未来 warm start，但其取得成本必须计入；本轮默认不使用历史优化后的 warm start。

## 3. 新算法的 formulation

### 3.1 三个固定位置槽

对每个场景、攻击目标和受害模型，定义：

\[
x=(b_1,s_1,b_2,s_2,b_3,s_3),\qquad
b_i\in\{\mathrm{off},t,c\},\quad s_i\in[0,1].
\]

`off` 表示不启用；`t/c` 表示所属边界；`s_i` 表示沿该边界可部署位置的归一化弧长。其他光源参数在本轮固定，不随 BO 候选或查询检查点变化。

\[
N_t(x)=\sum_i\mathbf1[b_i=t],\qquad
N_c(x)=\sum_i\mathbf1[b_i=c],\qquad
k(x)=N_t(x)+N_c(x).
\]

\[
\mathcal P(x)=\{\gamma_{b_i}(s_i):b_i\ne\mathrm{off}\}.
\]

- 允许单边配置；本轮 `1 <= k(x) <= K_max=3`，共 9 种点数与边界分配。
- 统一按边界类型、同边弧长排序，关闭槽置后；关闭槽的坐标恒为零。
- 可行性检查排除重复光源并执行统一的部署约束，所以集合大小与启用槽数一致。
- guiding boundary 不作为候选域；这不等于证明其图像线索完全不受光斑影响。

### 3.2 同时考虑攻击效果与点数

\[
f_o(x)=\mathcal L_o\bigl(M(\mathcal T(\mathcal I;\mathcal P(x))),T_o\bigr).
\]

\[
\underset{x\in\mathcal X_{\rm feasible}}{\operatorname{minimize}}
\bigl(f_o(x),k(x)\bigr),\qquad 1\le k(x)\le K_{\max}\le3.
\]

这是 Pareto 双目标问题，不是 minimax，也不设“攻击成功 loss 阈值”。配置 A 若点数不更多、loss 不更高，且至少一项严格更好，就支配配置 B。输出是已评价配置中的非支配集合，至多为每个点数保留一个代表配置。

本轮没有全局最优或全局最少点数保证，也不声称 K>3 无进一步收益。

### 3.3 一个 GP 使用全部历史观测

每个样本 × objective 的运行维护独立数据集（本轮统一 `K_max=3`、seed=0）：

\[
\mathcal D=\{(x_j,f_o(x_j))\}_{j=1}^{q}.
\]

该运行内的所有点数和分配共同训练一个 GP，并连续推进到第 400 次模型调用。不能把不同样本或 RSA/ETA 的数据免费合并，也不能在第 100、200 次检查点清空或重建为独立预算运行。

每个槽采用：

\[
\phi_i(x)=(\mathbf1[b_i=t],\mathbf1[b_i=c],
\mathbf1[b_i\ne\mathrm{off}]s_i),\qquad \phi(x)\in\mathbb R^9.
\]

这一固定长度编码区分关闭状态与有效零位置，并避免类别的任意数值顺序。采用规范排序后的 Matérn-5/2 ARD GP 作为首版候选；输出标准化使用该运行的全部观测，不能按点数分别标准化。共享 GP 可以利用跨点数相关性，但是否有益仍需实验验证。

点数是已知成本，不训练第二个 GP。原单点 loss 只作为单点观测，不能复制成双点或三点标签；新组合必须实际评价。

### 3.4 选择下一组配置：已知点数成本的 EHVI

用期望超体积改进（EHVI）同时考虑 loss 与点数，避免只追求最低预测 loss 而总选三点。对每种允许的 `(N_t,N_c)`，用同一 GP 搜索候选完整位置向量，再跨分配比较 acquisition。

本轮可利用“只有一个不确定目标、点数为整数”的结构，简化 EHVI。参考点固定为 `(K_max+1, ell_ref)`，初版取 `ell_ref = clean_loss + 1.0`，记录原始 loss 单位；它是采集函数的参考点，不是攻击成功阈值。该选择会影响偏好，首轮冻结，不按结果调参。

令：

\[
c_m=\min\left(\ell_{\rm ref},\min_{j:k(x_j)\le m}f_o(x_j)\right),
\]

没有对应观测时取 `c_m=ell_ref`。对于点数为 `k` 的新配置，采用：

\[
\alpha(x)=\sum_{m=k}^{K_{\max}}\mathbb E[(c_m-F_o(x))_+\mid\mathcal D].
\]

这是成本坐标取单位间隔时的二维 EHVI。GP 正态预测下，每项可通过标准 EI 闭式公式计算。无需为确定的点数拟合代理模型，也无需第一版就引入复杂多输出 BO 依赖。

每轮先生成每种分配的 128 个可行空间填充候选，并加入最多 32 个对当前 archive 完整向量的局部扰动候选，再用 acquisition 排序。所有激活位置均允许改变。这里是有限候选集上的 acquisition 近似最大化，不宣称连续域内精确求解。

首次初始化 36 个配置，覆盖允许的点数和分配，全部包含在 399 次候选评价内。初版每新增 10 个观测重新拟合超参数，中间也更新 GP 的观测/后验；每次只查询一组完整配置。为数值稳定设置正的 nugget 并记录拟合失败，不把优化器异常伪装成模型攻击成功。

### 3.5 伪代码

```text
SharedGP(I, M, objective, domains, Kmax=3, Q=400):
    query clean input once; remaining candidate budget = 399
    create canonical fixed-length configurations with 1 <= k <= Kmax
    evaluate 36 initial configurations; store ALL observations in D
    build the nondominated observed archive R

    while total model calls < 400:
        update one GP from all observations in D
        for each admissible boundary allocation a:
            generate new feasible complete configurations for a
            score them with the shared-GP acquisition
            retain the highest-scoring candidate xa
        choose xnext with largest acquisition across allocations
        evaluate all active sources in xnext together through M
        append (xnext, loss, validity flags, prediction, query id) to D
        update R
        if cumulative model calls is 100, 200, or 400:
            save observed archive, selected prediction, loss, and source count
    return R and best observed result under each source-count budget
```

不必严格跑完 k=1 再跑 k=2；初始化后可交替选择不同点数。增点、减点与边界重新分配均表现为新的完整配置。显式删点候选可用于后续增强，本轮不额外加入未计数的减点优化阶段。

## 4. 本轮执行协议：仅 Shared-GP-BO

### 4.1 冻结的部分

- 模型：[MapTR tiny R50 配置](../projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py)和指定 checkpoint；记录 checkpoint SHA256。
- 数据：使用[官方 100-token 清单](../dataset/sample_tokens_asymmetric.txt)的完整面板；冻结图像、场景 JSON、map anns、中心线、goals 的版本或哈希。
- 统一 renderer、图像尺寸约定、归一化、光源参数、边界匹配、置信度阈值和每个 objective 的 loss。复用当前实际白蓝 flare，不依据过时说明另造紫色渲染。
- 原始数据、GT、模型权重、旧结果目录、现有 mainline 脚本均保持只读。新结果写入独立目录。
- 每次从同一干净图像和干净 metadata 重新评价；重置 MapTR 的缓存/时序状态，检查同一配置重复评价的一致性，避免查询顺序改变目标函数。
- 搜索使用预处理几何信息；不宣称只有模型输出访问。历史方法与本协议的输入差异需明确列出。

### 4.2 候选域必须独立于搜索结果

在任何攻击查询前，为每个 sample/objective 一次性固定两条候选曲线；该样本所有查询和检查点共用。

- target 为预处理 `diverge` 边。
- ETA 的 compensation 候选域沿用完整 reference edge。
- RSA 使用直化目标接触的另一条边；调用相关几何 helper 时不传入优化后的 L1，显式优先选择已知 target 作为主边。此域冻结后，不随方法找到的 L1 改变。
- 若无法从元数据确定第二条真实边，标记该 sample/objective 不满足本次 two-boundary 协议；不偷偷回退到虚构直化目标线、不删除 token 或另选样本。保留官方 100-token 目标面板，报告缺失/不适用状态和实际覆盖率；未完成全量前不能生成伪装成 100 样本完整结果的主表。
- 本轮固定所有光源高度；统一使用配置中的 objective-specific 间距限制，并禁止同位置重复源。每源强度和功率规则不因点数或检查点改变。

这是一项新受控协议，不等同于旧代码的全部候选生成逻辑；必须在报告中说明，不能用它产生的结果直接替换旧论文表格。

### 4.3 仅执行一个搜索器

`Shared-GP-BO` 使用三个位置槽、共享 GP 和点数成本的 EHVI，联合调整所有启用位置。初始化对点数均衡，再对同点数分配均衡；几何拒绝采样不消耗模型调用，但计入壁钟时间。

`Greedy-Q`、`Joint-Random`、独立 GP 和独立 K=2 搜索均从本轮实现与运行清单中移除。它们只作为未来隔离优化器收益时可能需要的对照，需另行决定，不能在本轮自动追加。

### 4.4 查询计数与缓存

- **400 是每样本 × objective 的总 MapTR 调用数；本轮方法为 Shared-GP-BO，K_max=3、seed=0。不是每个点、每种分配或每个检查点各 400 次。**
- 计数包含 1 次 clean reference 和最多 399 次完整配置评价。初始化、重评价和任何模型重试均计数。
- 一次调用是对一组完整六路图像进行一次 MapTR 前向推理。单点、双点、三点配置各评价一次都算一次；GP 拟合和 acquisition 不计模型调用，但记录耗时。
- 每次提交模型推理前检查预算，提交即计数；失败/无边界/提前结束均保留状态。遇到运行异常时暂停该条件，不能用静默重试补满“有效调用”。
- 第 100、200、400 次检查点来自同一条不断累积的运行，不能重启搜索、重复收费或重新赠送预算；不额外运行 K=1/K=2。
- 同一次运行的完全相同配置可缓存命中，但不产生新观测或虚增查询数；优化器必须提出新配置。饱和或提前终止要如实记录实际调用数。
- RSA 与 ETA 不免费共享优化后的观测。若工程缓存避免重复推理，必须保留对应的逻辑查询收费，不能隐去初始化或历史信息的取得成本。
- 最终 mAP/规划使用已缓存预测；若为导出结果重新调用模型，必须单列额外 evaluation 调用，不能隐去成本。

## 5. 当前冻结的两条实验流程（已完成）

### 5.1 面板与随机性

- 使用官方清单中**全部 100 个唯一 token**，顺序与清单一致；不再抽取 10/5-token 小面板，也不从目录中另选样本补齐。
- 按输入的真实粒度称为 100 个样本/帧；未经核实不宣称是 100 个独立驾驶场景。RSA、ETA 使用同一目标面板，记录各自输入和候选域资格问题。
- 本轮固定 seed=0，不因运行有余量自动增加 seeds。单 seed 结果不能支撑稳定优越性结论。
- 若样本缺输入、域不成立或运行中断，保留 token 及原因，报告实际覆盖率；不得把剩余样本汇总伪装为完整 100 样本结果。

| 实验 | 模型 / 方法 | K-cap | 样本数 | seeds | 每样本总调用预算 | 调用上限 |
|---|---|---:|---:|---:|---:|---:|
| RSA | MapTR / Shared-GP-BO | 3 | 100 | 1 | 400 | 40,000 |
| ETA | MapTR / Shared-GP-BO | 3 | 100 | 1 | 400 | 40,000 |
| 合计 | — | — | — | — | — | **80,000** |

轨迹检查点只有累计调用 **100/200/400**，从同一次搜索中保存；不是三个独立预算实验。每个检查点保存该时刻已评价的 archive、按预定规则选出的配置及其缓存地图预测、loss、点数和计时。后续 mAP/规划从缓存预测计算，不重复跑位置搜索。

同一次搜索还可提取 `best observed loss with <=1 / <=2 / <=3 sources`，但必须标注为**K_max=3 运行内的分层观察结果**，不能冒充独立的 K=1/K=2 优化实验。

### 5.2 时间估计与续跑

目前缺少实际渲染、MapTR forward 和 GP 耗时。以下只是 80,000 次调用的算术估计，不是测量：

| 平均渲染+模型调用耗时 | 80,000 次所需时间，不含 GP/规划/加载 |
|---:|---:|
| 0.2 s | 4.44 h |
| 0.5 s | 11.11 h |
| 1.0 s | 22.22 h |

不能承诺两个完整实验在一晚内结束。后续执行获准且实现完成后，使用正式查询流的早期样本记录耗时，并在接近 400 个观测时核实 GP 开销；这些调用计入各自运行预算，不清零重跑。若需独立的模型预检或计时调用，单独记录其费用，不隐藏在 80,000 次矩阵之外。

时间不足时保留日志、GP 数据、随机状态和检查点，之后按累计预算续跑；不自动减少官方面板、缩短到 Q=100、追加方法或改变 K-cap。尚未到达的检查点标为 `NOT REACHED`，已经运行过的部分不重复搜索。

以上原为设计阶段的执行限制；用户随后已授权实现、环境准备及两条正式实验，当前进度见执行记录。预算和面板保持上述契约。

## 6. 看什么结果，怎样判断方法是否有价值

### 6.1 首要结果：同一次搜索中的预算进展

- RSA/ETA 分开画 `query count → best observed attack loss`，展示 Q=100/200/400 的损失分布及同 token 的变化。
- 同时报告各检查点选出的实际点数分布，以及 `best observed loss with <=1 / <=2 / <=3 sources`；缺少对应观测时标记缺失，不填虚构值。
- 画 Q=400 下的“部署点数—攻击损失”观察前沿；这只是 K_max=3 搜索得到的候选，不证明独立低点数优化的效果。
- 与历史方法只做标明数据/预算来源的参考比较。只有取得协议匹配的逐样本证据，才报告配对差值和 win/tie/loss；只有进一步核实查询成本，才作查询效率比较。
- 记录随机种子；本轮不做多 seed 验证，不能把每次 query 当作独立统计样本。

### 6.2 下游效果与选择规则

- 在各查询检查点，取该运行已观察到的最低原始 loss 配置；数值容差内并列时取更少点，再取更早查询。不能事后按 mAP 或规划效果挑配置。
- 对每个检查点选择出的缓存预测计算原有 AP/mAP、RSA UGR、ETA UPTR。仅在官方 100 样本均完成该检查点且评估口径匹配时，才能展示完整面板指标；不完整时明确分母和覆盖率，不能直接与历史完整面板作排名。
- UGR/UPTR 沿用现有 sample-level 分母；保存每个 `(sample_token, goal_id)` 的底层状态，避免把样本率误称轨迹率或真实碰撞率。
- 分别报告点数分布，以及 loss 改善是否伴随规划影响改善；仅 loss 降低不能证明驾驶后果更强。

### 6.3 必须保留的诊断

- 当前 ETA loss 是相对输入边界/中心线的向外位移代理，不直接测转弯提前。代码对未匹配到预测边界使用特殊分数；本轮使用已声明的既有 loss 口径并记录 `matched_boundary / no_boundary / empty_after_front_filter / evaluation_error`。
- 首轮不静默修改上述 loss 或特殊分数；将“无边界”现象单列。若新方法优势主要来自特殊分数，不声称 ETA 几何目标更好。后续修订 evaluator 时应另立协议，不能混用旧结果。
- 保留配对几何可视化，但不只展示 BO 成功案例；按 token 或预定规则抽查。
- 报告总时间，以及 rendering、model forward、GP fitting、acquisition、planning 的分项时间。节省查询不等于运行更快。
- 本轮没有新的贪心、随机或独立 GP 对照，因此不能隔离 BO、共享 GP、联合位置调整及增加点数各自的贡献。

### 6.4 结论边界

| 观察结果 | 可以支持 | 不能自动支持 |
|---|---|---|
| 从第 100 次到第 400 次最佳 loss 降低 | 此运行中更多查询找到了更好配置 | 优于其他搜索器 |
| K_max=3 的 archive 中三点配置更强 | 本次观测中三点方案有额外收益 | 三点必要或独立 K=2 搜索一定失败 |
| 所选配置仅用一两个点 | 在最多三点的搜索中找到较少源的配置 | 已证明全局最少点数 |
| 超过历史表中的 mAP/规划影响 | 口径核实后的历史参考比较 | 同候选域、同查询数下 BO 公平胜出 |
| 达到相同历史效果且取得成本可核实更低 | 该设置下整体方法的查询成本更低 | 提升必然来自 GP，或总运行时间更短 |

本轮结果：ETA Q400 UPTR 为 34%，高于论文原 TwinIR 的 30%；RSA Q400 UGR 为 41%，低于原 TwinIR 的 55%（仓库另记 50%）。最终选中配置均匹配到边界，未由消失特殊分数选出。不能宣称新 BO 全面优越或隔离其因果贡献；点数、分配和完整预算进展见实测报告。未追加公平对照或多 seed。

## 7. 原实施计划与当前实现映射

下表保留原计划。实际配置编码和 GP 合并在 `attack_toolkit/src/search/shared_gp.py`；MapTR evaluator 位于 `mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py`；运行入口为 `run_shared_gp_maptr.sh`，汇总工具为 `tools/summarize_shared_gp.py`。精确查询计费和缓存检查点已有实现及五项轻量测试；原计划中更细的计时拆分尚未全部实现，不得把合并耗时当作逐模块测量。

| 拟新增/修改 | 内容 | 边界 |
|---|---|---|
| 新增 `attack_toolkit/src/search/configuration.py` | 三槽编码、canonicalization、点数/分配、可行性过滤、固定曲线域 | 不修改场景原始 JSON |
| 新增 `attack_toolkit/src/search/evaluator.py` | 包装现有 renderer、matching、loss；状态重置、硬 query counter、缓存预测、耗时与异常记录 | BO 唯一的模型调用入口；不改模型权重/核心 loss |
| 新增 `attack_toolkit/src/search/shared_gp.py` | 共享 GP、条件编码、EI/EHVI、有限 acquisition 候选池 | 首版不引入额外 surrogate 神经网络 |
| 新增 `attack_toolkit/configs/search_pilot.yaml` | Q=400、K_max=3、seed=0、官方 100-token 面板、约束、GP 参数、100/200/400 检查点 | 与现有 mainline YAML 分开 |
| 小改 `tools/attack.py` + 新增 runner | 可选新模式，复用模型/数据加载；精确 token 过滤 | 原始模式行为保持不变 |
| 新增 `tools/summarize_search_pilot.py` | 从 query traces 重建曲线、archive、检查点与历史参考表 | 不与旧 `build_paper_tables.py` 输出混写 |
| 新增轻量测试 | budget 包含初始化/失败调用、编码排列不变性、关闭槽、EHVI 非负、缓存计费、重放一致性 | 用 mock objective 测逻辑，不冒充真实 MapTR 结果 |

执行环境为 Python 3.8 / PyTorch 1.9.1，BO 使用 scikit-learn/SciPy 的 GP + 正态 EI 公式。服务器的依赖固定与 CUDA 兼容设置见执行记录；没有为 BO 升级整个 MapTR 栈，也未引入 BoTorch。

不在本轮新增 Greedy-Q、Joint-Random、独立 GP 或独立 K=2 的实现/运行入口；旧方法代码保持不变。

## 8. 日志与产物契约

未来运行输出建议隔离为 `outputs/shared_gp_pilot/<run_id>/`（已被根 `.gitignore` 排除），不覆盖历史目录。每个 sample/objective 记录固定的 K_max=3、Shared-GP-BO、seed=0，以及：

- `manifest.json`：代码 SHA、配置、checkpoint/数据/面板哈希、环境、seed、开始结束状态。
- `queries.jsonl`：追加写，含 query id、候选配置/来源、k、边界分配、原始 loss、异常/有效性标志、缓存命中、逻辑/实际调用、分项时间。
- `archive.json`：从日志导出的已评价 Pareto archive，不把 GP 预测当实测结果。
- `checkpoint_predictions/`：累计 Q=100/200/400 时预定选择规则对应的配置、点数、loss、计时和缓存地图预测。
- `map_metrics.json`、`planning_summary.json`：只由匹配面板与缓存预测生成。
- `search_curves`、`historical_reference`：原始表和图；未运行项标记 `NOT RUN`，中断而未达到的检查点标记 `NOT REACHED`。

恢复运行必须核对 manifest 和历史计数，不重新赠送 400 次预算。异常中断保留已有数据，不能删掉失败样本后重新开始计数。

## 9. 实现前的检查清单

- [x] GPU 机器已具备匹配版本的数据、MapTR checkpoint 和可用环境，真实 forward 已通过。
- [ ] 两种 objective 使用官方完整 100-token 面板，候选域已冻结；缺失/不适用样本保留并报告，不另选样本替代。
- [ ] 唯一方法为 Shared-GP-BO，唯一 K-cap 为 3、seed 为 0，仅 RSA/ETA 两条流程。
- [ ] 单次模型评价无时序/metadata 污染；所有查询共用同一 evaluator。
- [ ] Q=400 硬上限覆盖初始化、clean 和失败调用；最终预测可从缓存导出。
- [ ] 第 100、200、400 次检查点来自同一条轨迹，无额外重跑；总矩阵上限为 80,000 次调用。
- [ ] 历史 50%/55% UGR 分歧已记录；未核实前只作参考。
- [ ] 正式运行记录计时和可恢复状态；时间不足时续跑而不静默缩减矩阵。当前没有测量支持“一晚一定跑完”。
- [x] 七项轻量检查、真实暂停状态的 RNG/候选等价性检查及完整面板审计通过，两条实验和三个预算检查点已完成。

## 10. 方法参考

- [BoTorch：多目标 BO / EHVI](https://botorch.org/docs/v0.17.0/multi_objective)
- [Differentiable Expected Hypervolume Improvement, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/6fec24eac8f18ed793f5eaad3dd7977c-Abstract.html)
- [条件参数空间的 GP / 跨维度信息共享](https://arxiv.org/abs/1409.4011)

上述文献支持方法选择，不证明本任务上的性能；新方案的创新性与收益仍需受控实验验证。
