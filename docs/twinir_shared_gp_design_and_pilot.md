# TwinIR：共享 GP 的可变点数搜索与最小实验方案

状态：**DESIGN ONLY / NOT IMPLEMENTED / NOT RUN**

日期：2026-11-13

代码基准：`f0d9271`（`main`）

工作分支：`design/shared-gp-k3-pilot`

本文记录拟议算法和后续实现、实验契约。当前提交只增加本文档；没有修改攻击代码、安装依赖、运行模型或产生新结果。后续实验属于 `standard_controlled`，不属于已经冻结指标并自动运行的 autoresearch loop。

## 1. 本轮要回答什么

**在相同 MapTR、场景、候选域、光源参数、点数上限和总模型查询预算下，共享 GP 的联合搜索，是否比顺序贪心和联合随机搜索找到更好的攻击配置？**

- 必做：`K_max=2`，每个条件严格最多 **400 次模型调用**，用于隔离搜索算法的收益。
- 扩展：`K_max=3`，仍为 400 次调用，观察增加部署预算后能否改善效果—点数权衡。
- `K_max` 是上限，不是强制使用的点数；输出允许一个、两个或三个点。
- 不重新运行旧版 Blind/TwinIR 的完整历史实验；论文和仓库旧数字保留为历史参考。
- 需要新的小面板预算受控 `Greedy-Q` 对照。它使用共同评估器，和原始 TwinIR 整套复现不同。若完全不运行新的贪心对照，且无法取得可验证的历史逐查询记录，就只能报告与历史结果的参考比较，**不能宣称同查询预算下优于贪心**。

所有“更好、更省查询、共享 GP 有益”的表述目前都是待检验假设。

## 2. 现有代码与可复用证据

### 2.1 已核查的执行路径

| 组件 | 当前行为 | 对新实验的影响 |
|---|---|---|
| [主实验入口](../run_full_tables_pipeline.sh) | MapTR 先跑 Blind，再向 Dual 传入对应的最佳位置文件 | 不能把取得这些位置的查询当作免费信息 |
| [Blind 搜索](../mmdetection3d/mmdet3d/apis/train_blind_attack.py) | 沿目标边及附近生成位置，按几何评分保留至多 400 个候选；存在提前退出 | `total_locs=400` 不是完整、统一的模型调用计数 |
| [Dual 搜索](../mmdetection3d/mmdet3d/apis/train_invisible_dual_attack.py) | 固定 Blind 主点，评价约 400 个第二点；RSA 可追加扩展轮次；只在 loss 改善时保留第二点 | 历史“双点 400”不是端到端总共 400 次查询 |
| [候选与损失工具](../attack_toolkit/src/utils/utils_attack.py) | RSA 依赖直化目标接触的边，并可能回退至直化目标线；ETA 使用整条 reference edge | 新对照必须共享一次冻结的候选域，不能让方法分别生成不同区域 |
| [数字光效](../attack_toolkit/src/utils/utils_invisible_dual_attack.py) | `generate_invisible_light_blind` 复用 Blind lens-flare 实现 | 不将旧说明文档的紫色光效当作当前执行事实 |
| [规划器](../attack_toolkit/src/planners/HybridAStar_planner.py) | 统计未规划成功或轨迹违反 GT 边界条件的样本，并按 sample token 去重 | UGR/UPTR 按现有样本口径报告，不改称真实车辆碰撞率 |

本轮只研究 MapTR；不触碰 MGMap/DAMap 的独立实现。

### 2.2 历史数字：不重跑，但分开标注

下表是已有陈述，不是本分支的新测量值。论文来源为本地 TwinIR CVPR 稿提交 `de8b204` 中 `CVPR/sections/method.tex` 和 `CVPR/sections/experiments.tex`；代码文档来源为本仓库 `f0d9271`。

| 来源 / MapTR 条件 | Clean mAP | Attack mAP | 规划指标 Clean → Attack |
|---|---:|---:|---|
| 论文 Blind RSA | 47.10 | 40.11 | UGR 27% → 44% |
| 论文 TwinIR RSA | 47.10 | 38.14 | UGR 27% → **55%** |
| [仓库 RSA 复现说明](../REPRO_RSA_DUAL.md)中的 Dual | 47.10 | 38.14 | UGR 27% → **50%** |
| 论文 Blind ETA | 47.10 | 44.43 | UPTR 10% → 27% |
| 论文 TwinIR ETA | 47.10 | 42.08 | UPTR 10% → 30% |

必须保留 `50% / 55%` 分歧，不能挑一个充当已核实基线。追溯时优先查运行机器上的 `summary.json`、样本列表、模型/规划配置和代码版本。

当前 clone 没有跟踪 `mAPs.json`、`summary.json`、`best_attack_locs.json` 或逐查询结果；这些输出被 `.gitignore` 排除。仓库包含官方 100-token 清单，但 `scenes_asymmetric/` 中有 134 个 JSON，不能直接把整个目录当作 100-frame 面板。当前本机也未放置 MapTR checkpoint 和 nuScenes 图像。

历史结果复用规则：

1. **只有汇总数字**：作参考行，不用于小面板的配对统计，不填入 `Q=400` 公平对照表。
2. **有逐样本预测**：匹配相同 token、模型、数据和评估器后，可以重算匹配面板的结果；仍不证明查询预算一致。
3. **有逐查询日志**：只有候选域、渲染、loss、初始化和所有成本都与本协议一致时，才能回放截至第 400 次调用的历史轨迹，替代对应的新对照。
4. 缓存的最佳点可以用作未来 warm start，但其取得成本必须计入；本轮主对照默认不使用历史优化后的 warm start。

## 3. 新算法的 formulation

### 3.1 三个固定位置槽

对每个场景、攻击目标和受害模型，定义：

\[
x=(b_1,s_1,b_2,s_2,b_3,s_3),\qquad
b_i\in\{\mathrm{off},t,c\},\quad s_i\in[0,1].
\]

`off` 表示不启用；`t/c` 表示所属边界；`s_i` 表示沿该边界可部署位置的归一化弧长。其他光源参数在本轮固定，三种方法完全一致。

\[
N_t(x)=\sum_i\mathbf1[b_i=t],\qquad
N_c(x)=\sum_i\mathbf1[b_i=c],\qquad
k(x)=N_t(x)+N_c(x).
\]

\[
\mathcal P(x)=\{\gamma_{b_i}(s_i):b_i\ne\mathrm{off}\}.
\]

- 允许单边配置；`1 <= k(x) <= K_max`。K=2 有 5 种分配，K=3 有 9 种分配。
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

每个场景 × objective × K-cap × seed 的运行维护独立数据集：

\[
\mathcal D=\{(x_j,f_o(x_j))\}_{j=1}^{q}.
\]

该运行内的所有点数和分配共同训练一个 GP。不能把不同场景、不同 objective 或 K=2/K=3 的独立预算运行免费合并。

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

首次初始化 36 个配置，覆盖允许的点数和分配；BO 与联合随机使用同一初始化。初版每新增 10 个观测重新拟合超参数，中间也更新 GP 的观测/后验；每次只查询一组完整配置。为数值稳定设置正的 nugget 并记录拟合失败，不把优化器异常伪装成模型攻击成功。

### 3.5 伪代码

```text
SharedGP(I, M, objective, domains, Kmax, Q=400):
    query clean input once; remaining candidate budget = 399
    create canonical fixed-length configurations with 1 <= k <= Kmax
    evaluate 36 common initial configurations; store ALL observations in D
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
    return R and best observed result under each source-count budget
```

不必严格跑完 k=1 再跑 k=2；初始化后可交替选择不同点数。增点、减点与边界重新分配均表现为新的完整配置。显式删点候选可用于后续增强，本轮不额外加入未计数的减点优化阶段。

## 4. 公平比较协议：三种新搜索器

### 4.1 共享且冻结的部分

- 模型：[MapTR tiny R50 配置](../projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py)和指定 checkpoint；记录 checkpoint SHA256。
- 数据：只从[官方 100-token 清单](../dataset/sample_tokens_asymmetric.txt)选择样本；冻结图像、场景 JSON、map anns、中心线、goals 的版本或哈希。
- 统一 renderer、图像尺寸约定、归一化、光源参数、边界匹配、置信度阈值和每个 objective 的 loss。复用当前实际白蓝 flare，不依据过时说明另造紫色渲染。
- 原始数据、GT、模型权重、旧结果目录、现有 mainline 脚本均保持只读。新结果写入独立目录。
- 每次从同一干净图像和干净 metadata 重新评价；重置 MapTR 的缓存/时序状态，检查同一配置重复评价的一致性，避免查询顺序改变目标函数。
- 所有方法同样使用预处理几何信息；不宣称只有模型输出访问。

### 4.2 候选域必须独立于搜索结果

在任何攻击查询前，为每个 scene/objective 一次性固定两条候选曲线，三种方法共用。

- target 为预处理 `diverge` 边。
- ETA 的 compensation 候选域沿用完整 reference edge。
- RSA 使用直化目标接触的另一条边；调用相关几何 helper 时不传入优化后的 L1，显式优先选择已知 target 作为主边。此域冻结后，不随方法找到的 L1 改变。
- 若无法从元数据确定第二条真实边，标记该 scene/objective 不满足本次 two-boundary 协议；不偷偷回退到虚构直化目标线。报告资格筛选数量及原因。
- 本轮固定所有光源高度；统一使用配置中的 objective-specific 间距限制，并禁止同位置重复源。不得给不同方法不同的光源数、每源强度或功率衰减规则。

这是一项新受控协议，不等同于旧代码的全部候选生成逻辑；必须在报告中说明，不能用它产生的结果直接替换旧论文表格。

### 4.3 三种方法的定义

| 方法 | 搜索行为 | 预算 |
|---|---|---|
| `Greedy-Q` | 从统一候选域选第一个点；后续阶段固定前缀，只搜索新增点；各阶段查询候选的联合 loss | K=2：200+199 次候选评价；K=3：133+133+133；另有 1 次 clean，共 400 |
| `Joint-Random` | 按点数及边界分配生成完整配置，所有位置随机联合采样；保存全部非支配解 | 36 次共同初始化包含在 399 次候选评价内；另有 1 次 clean |
| `Shared-GP-BO` | 与 Random 共用初始化；使用所有点数观测训练一个 GP，按 EHVI 选下一完整配置 | 与 Random 相同总预算，GP/采集函数计算另记时间 |

`Greedy-Q` 是本轮的预算受控前向贪心，不冒充历史 TwinIR：每阶段选出已评价的最佳“恰好 j 点”前缀，供下一阶段扩展；即使临时前缀不如更少点的解，也允许探索更高阶组合。最终从全部已评价结果中输出 Pareto archive，因此差的新增点不会被强制作为最终结果。固定前缀是它与联合搜索的主要区别。

Random 初始化对点数均衡，再对同点数分配均衡；后续先均匀抽点数、再均匀抽分配。几何拒绝采样不消耗模型调用，但计入壁钟时间。Greedy 不强制使用 Random/BO 的多点初始化，而使用自身阶段预算；三者共享候选域和评价口径。

### 4.4 查询计数与缓存

- **400 是每场景 × 方法 × objective × K-cap × seed 的总受害模型调用数，不是每个点或每个阶段 400。**
- 计数包含 1 次 clean reference 和最多 399 次完整配置评价。初始化、重评价和任何模型重试均计数。
- 每次提交模型推理前检查预算，提交即计数；失败/无边界/提前结束均保留状态。遇到运行异常时暂停该条件，不能用静默重试补满“有效调用”。
- K=2 与 K=3 独立运行，不把已消耗 400 次的 K=2 数据免费交给 K=3；如未来研究延续搜索，应单独报告累计预算。
- 同一次运行的完全相同配置可缓存命中，但不产生新观测或虚增查询数；优化器必须提出新配置。饱和或提前终止要如实记录实际调用数。
- 主对照不跨方法共享优化后的观测。若工程缓存避免重复推理，必须保留对应的逻辑查询收费，不能给某方法免费历史信息。
- 最终 mAP/规划使用已缓存预测；若为导出结果重新调用模型，必须单列额外 evaluation 调用，不能隐去成本。

## 5. 一晚最小运行矩阵（尚未执行）

### 5.1 面板与随机性

- 从官方 100 个 token 中选择 **10 个预先冻结的共同合格样本**；先完成仅依赖元数据的域资格检查，再按 `SHA256("twinir-pilot-v1:" + token)` 排序取前 10 个。
- 必须同时具备 RSA/ETA 所需输入；尽可能去重原始场景。若不能确认场景独立性，报告帧级试验，不声称 10 个独立场景。
- 小面板不足 10 个时报告实际数量，不按攻击效果补选。
- 第一晚 seed=0；有余量再扩展 seed=1,2。单 seed 结果只能作初筛，不能支撑稳定优越性结论。
- 可预先保留相同排序的前 5 个作为时间不足时的嵌套面板；缩减必须在正式比较前依据计时决定，不按方法效果决定。

| 优先级 | K-cap | 方法数 | objectives | 样本数 | seeds | 每条件调用 | 调用上限 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 公平主比较 | 2 | 3 | RSA + ETA | 10 | 1 | 400 | 24,000 |
| P2 可变点数扩展 | 3 | 3 | RSA + ETA | 10 | 1 | 400 | 24,000 |
| 合计 | — | — | — | — | — | — | **48,000** |

轨迹检查点为累计调用 `50/100/200/400`，从同一次运行中截取；不是四次重跑。每个 K-cap 下都对三种方法做完整配对比较。

### 5.2 一晚能否完成：先测，不承诺

目前缺少实际渲染、MapTR forward 和 GP 耗时。以下只是 48,000 次调用的算术估计，不是测量：

| 平均渲染+模型调用耗时 | 48,000 次所需时间，不含 GP/规划/加载 |
|---:|---:|
| 0.2 s | 2.67 h |
| 0.5 s | 6.67 h |
| 1.0 s | 13.33 h |

执行获准且实现完成后，先在固定 2 个校准样本上分别测 renderer/model、GP 拟合、候选 acquisition 和规划耗时；GP 计时必须覆盖接近 400 个观测的规模，不能只测初始化阶段。复用日志前须匹配完整协议。

按单 GPU 的 **8 小时**作为规划上限：

1. 优先给数据检查、模型加载、校准和最终指标汇总预留时间。
2. 根据完整条件的耗时估计是否能完成 10 样本 × 两个 K-cap；若不够，预先改用固定的 5 样本嵌套面板，保留三方法配对。
3. 优先完成 K=2，再完成 K=3；若 K=3 未完成，不拿不完整方法组宣称优越。
4. 总预算不足时，减少面板规模或推迟额外 seeds，不只削减较慢方法的查询预算。
5. “一晚”指环境与实现已就绪后的运行窗口，不包含从零移植依赖和开发完整 BO。

本次不创建自动任务、不安装环境、不启动以上校准或实验。

## 6. 看什么结果，怎样判断方法是否有价值

### 6.1 首要结果：同点数上限、同查询预算

- RSA/ETA 分开画 `query count → best observed attack loss`，并报告 400 次时的配对差值、中位数、四分位数和 win/tie/loss 数量。
- 对每个运行，报告 `best loss with <=1 / <=2 / <=3 sources`；未评价到对应点数时标记缺失，不填虚构值。
- 画固定 Q=400 下的“部署点数—攻击损失”观察前沿。初版最高只研究 K=3。
- 记录随机种子；正式结论需多 seed 及按原始场景处理相关性，不能把每次 query 当作独立统计样本。

### 6.2 下游效果与选择规则

- 在各查询检查点，取该运行已观察到的最低原始 loss 配置；数值容差内并列时取更少点，再取更早查询。不能事后按 mAP 或规划效果挑配置。
- 对选择出的缓存预测计算原有 AP/mAP、RSA UGR、ETA UPTR。10-frame 面板结果单独标为 pilot，不能直接与历史 100-frame mAP 混在同一公平比较列。
- UGR/UPTR 沿用现有 sample-level 分母；保存每个 `(sample_token, goal_id)` 的底层状态，避免把样本率误称轨迹率或真实碰撞率。
- 分别报告点数分布，以及 loss 改善是否伴随规划影响改善；仅 loss 降低不能证明驾驶后果更强。

### 6.3 必须保留的诊断

- 当前 ETA loss 是相对输入边界/中心线的向外位移代理，不直接测转弯提前。代码对未匹配到预测边界使用特殊分数；本轮三种方法使用同一既有 loss 口径并记录 `matched_boundary / no_boundary / empty_after_front_filter / evaluation_error`。
- 首轮不静默修改上述 loss 或特殊分数；将“无边界”现象单列。若新方法优势主要来自特殊分数，不声称 ETA 几何目标更好。后续修订 evaluator 时，所有新对照必须一起重评。
- 保留配对几何可视化，但不只展示 BO 成功案例；按 token 或预定规则抽查。
- 报告总时间，以及 rendering、model forward、GP fitting、acquisition、planning 的分项时间。节省查询不等于运行更快。
- 共享 GP 是否优于独立 GP 不在三方法主矩阵中被隔离；没有额外消融时，只能评价整个 Shared-GP-BO 方法。

### 6.4 结论边界

| 观察结果 | 可以支持 | 不能自动支持 |
|---|---|---|
| 同 K/Q 下 BO loss 更低 | 本面板的搜索效果更好 | 全局最优、更强实车攻击 |
| BO 更早达到参考 loss | 查询效率改善 | 总运行时间更短 |
| K=3 比 K=2 好 | 额外资源在该设置有价值 | BO 优势，或三点是必要最小值 |
| 两点 BO 达到三点 Greedy 效果 | 更好的观察到的资源—效果权衡 | 每个场景都最少点数 |
| 只有历史表数字被超越 | 跨版本参考比较 | 同候选域、同 400 queries 的公平胜出 |

Pilot 决策：若同 K/Q 下 BO 的配对中位数 loss 未改善、规划指标无一致支持，或优势完全由异常/消失分数驱动，不进入论文 superiority claim；先检查 GP 表示与 evaluator。若效果改善但时间明显增加，可继续研究 query efficiency，不能写 runtime efficiency。

## 7. 后续需要改哪些代码（本次未实施）

| 拟新增/修改 | 内容 | 边界 |
|---|---|---|
| 新增 `attack_toolkit/src/search/configuration.py` | 三槽编码、canonicalization、点数/分配、可行性过滤、固定曲线域 | 不修改场景原始 JSON |
| 新增 `attack_toolkit/src/search/evaluator.py` | 包装现有 renderer、matching、loss；状态重置、硬 query counter、缓存预测、耗时与异常记录 | 三方法唯一的模型调用入口；不改模型权重/核心 loss |
| 新增 `attack_toolkit/src/search/greedy.py` | 上述 Greedy-Q 阶段预算、固定前缀扩展、archive | 不覆写旧 `train_blind_attack.py` / `train_invisible_dual_attack.py` |
| 新增 `attack_toolkit/src/search/random_search.py` | 完整配置随机采样和与 BO 一致的初始化 | 不根据最终结果修改采样比例 |
| 新增 `attack_toolkit/src/search/shared_gp.py` | 共享 GP、条件编码、EI/EHVI、有限 acquisition 候选池 | 首版不引入额外 surrogate 神经网络 |
| 新增 `attack_toolkit/configs/search_pilot.yaml` | Q=400、K=2/3、seed、面板、共同约束、GP 参数、日志版本 | 与现有 mainline YAML 分开 |
| 小改 `tools/attack.py` + 新增 runner | 可选新模式，复用模型/数据加载；精确 token 过滤 | 原始模式行为保持不变 |
| 新增 `tools/summarize_search_pilot.py` | 从 query traces 重建曲线、archive、检查点与对照表 | 不与旧 `build_paper_tables.py` 输出混写 |
| 新增轻量测试 | budget 包含初始化/失败调用、编码排列不变性、关闭槽、EHVI 非负、缓存计费、重放一致性 | 用 mock objective 测逻辑，不冒充真实 MapTR 结果 |

现有环境为 Python 3.8 / PyTorch 1.9.1，不能为新 BO 直接升级整个 MapTR 环境。最小候选实现可评估已有 scikit-learn/SciPy 的 GP + 正态 EI 公式；实际兼容性需在实现阶段核查。若改用现代 BoTorch，优先独立优化器进程/环境，并统一计入通信开销。当前不安装或修改任何依赖。

## 8. 日志与产物契约

未来运行输出建议隔离为 `outputs/shared_gp_pilot/<run_id>/`（已被根 `.gitignore` 排除），不覆盖历史目录。每个 scene/objective/K/method/seed 记录：

- `manifest.json`：代码 SHA、配置、checkpoint/数据/面板哈希、环境、seed、开始结束状态。
- `queries.jsonl`：追加写，含 query id、候选配置/来源、k、边界分配、原始 loss、异常/有效性标志、缓存命中、逻辑/实际调用、分项时间。
- `archive.json`：从日志导出的已评价 Pareto archive，不把 GP 预测当实测结果。
- `checkpoint_predictions/`：Q=50/100/200/400 预定选择规则对应的地图预测。
- `map_metrics.json`、`planning_summary.json`：只由匹配面板与缓存预测生成。
- `search_curves`、`paired_comparison`：原始表和图；未运行项标记 `NOT RUN`。

恢复运行必须核对 manifest 和历史计数，不重新赠送 400 次预算。异常中断保留已有数据，不能删掉失败样本后重新开始计数。

## 9. 实现前的检查清单

- [ ] GPU 机器已具备匹配版本的数据、MapTR checkpoint 和可用环境。
- [ ] 两种 objective 的候选域和 10/5-token 面板已冻结并留存筛选原因。
- [ ] 单次模型评价无时序/metadata 污染，三方法共用同一 evaluator。
- [ ] Q=400 硬上限覆盖初始化、clean 和失败调用；最终预测可从缓存导出。
- [ ] 历史 50%/55% UGR 分歧已记录；未核实前只作参考。
- [ ] 先完成计时校准，再选择一晚矩阵；当前没有测量支持“一晚一定跑完”。
- [ ] 先通过轻量逻辑检查，之后才运行真实模型；本分支当前只提交设计文档。

## 10. 方法参考

- [BoTorch：多目标 BO / EHVI](https://botorch.org/docs/v0.17.0/multi_objective)
- [Differentiable Expected Hypervolume Improvement, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/6fec24eac8f18ed793f5eaad3dd7977c-Abstract.html)
- [条件参数空间的 GP / 跨维度信息共享](https://arxiv.org/abs/1409.4011)

上述文献支持方法选择，不证明本任务上的性能；新方案的创新性与收益仍需受控实验验证。
