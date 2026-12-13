# Shared-GP 跨模型复现实验交接

本文供 MapTR、MGMap、DAMap 等模型的实验负责人共用。目标是让各模型运行**同一优化协议**，并把模型适配、参考缓存准备和正式攻击成本分开记录。

协议日期：2026-11-14。实现基线：`2c52ad3`，分支：`design/shared-gp-k3-pilot`。本文档提交晚于实现基线；后续适配须另记实际 commit、配置和文件哈希。**本文只规定交接和验收，没有新增算法、配置文件或模型实验。** 执行模式为 `standard_controlled`，不是自动调参循环。

## 1. 先确认接手的是哪项实验

| 实验 | 搜索 loss | BO 与预算 | 与历史结果的关系 |
|---|---|---|---|
| 新 RSA | `ego_connectivity_v1`：ego 到固定 goal 的连续瓶颈净空 | 共享 GP，最多 3 个源，每样本总计 400 次调用 | 新目标；不能接续旧 Chamfer 的 GP 状态，也不能把旧结果改名为新结果 |
| ETA | 保留现有向外偏移 loss | 同一共享 GP 和预算 | 目标没有变化；已有合格结果可以保留 |
| 旧 RSA | 默认 `chamfer`：匹配边界到预设直化边界的距离 | 旧 Shared-GP 400 次协议 | 仅作旧目标复现或明确标注的对照 |
| 原 Blind / Invisible Dual | 旧候选搜索与分阶段双点实现 | 不是本表的共享 400 次预算 | README 中旧三模型主表入口仍属于这一类 |

问题是：在相同样本、部署约束、查询上限和评分定义下，新目标与共享 GP 能取得什么地图及规划影响。不能仅凭跨模型结果宣称 BO、第三个源或补偿机制的独立贡献。

### 当前支持范围

| 模型 | 当前代码事实 | 接手后首先完成什么 |
|---|---|---|
| MapTR | 已有 Shared-GP evaluator、新 RSA 入口、真实调用门控和完整 campaign 控制器 | 核对自己的环境、权重及 clean 引用包，再通过真实集成门控 |
| MGMap | `tools/attack.py` 仍优先进入旧攻击分支；另有独立适配器完成真实 clean 与 mAP 核对，正式 RSA 门控/全量资格尚待通过 | 见 [MGMap campaign 状态与独立入口](mgmap_rsa_campaign.md)，不能仅设置 `shared_gp.enabled=True` 冒充已接入 |
| DAMap | 存在模型加载入口，但新 Shared-GP / 新 RSA 的跨模型链路尚未验收 | 核对模型输出、infos、时序状态和 evaluator 假设，不把“能加载”当作“支持新方法” |
| 其他模型 | 没有通用适配保证 | 按第 4 节实现模型适配后再验收 |

**不能把下方 MapTR 脚本仅替换模型文件名后，直接当成其他模型的新方法实验。** 当前支持状态以这里列出的接入范围为准，不以旧 README 的三模型覆盖范围推断。

## 2. 必须统一的实验设定

这些值是协议，不是给每个模型单独调优的范围。当前参数分散在启动参数和源码常量中；不存在一份已经通用于所有模型的 YAML。

| 项目 | 统一设定 / 来源 |
|---|---|
| 样本面板 | `dataset/sample_tokens_asymmetric.txt` 的 100 个唯一 token；不使用 `scenes_asymmetric/` 整个目录代替清单 |
| GT 与 goals | 沿用本仓库 asymmetric 几何、地图标注和 `dataset/goal_states_asymmetric_lanelet2/`；记录实际文件哈希 |
| 随机性 | `seed=0`；每帧种子按现有代码由 token 的 SHA256 前 8 个十六进制字符派生；不自行改为 Python `hash()` |
| 攻击区域 | target 与 objective 对应的 compensation 候选曲线；guiding 不作为源位置候选 |
| 点数与分配 | `1 <= N_t+N_c <= 3`；允许单边配置，不强制两边各有一点；坐标为曲线归一化弧长 `[0,1]` |
| 规范化 | 按边界类型及同边弧长排序；三个槽，每槽 target/compensation 标记及位置，合计 9 维；关闭槽全零 |
| 光效 | 复用 `generate_invisible_light_blind` 对应的既有 lens-flare renderer；每源 `power=3000`、`beam_angle=40°`，不得为某模型另加强度 |
| 源位置高度 | canonical LiDAR 坐标 `z=-1.84 m`；不新增高度或边界邻域偏移搜索 |
| 源间最小距离 | Shared-GP evaluator 中 RSA 为 `3 m`，ETA 为 `1e-3 m`；不要复制旧 Dual YAML 的 ETA `0.0` 代替新 evaluator 的值 |
| RSA 候选域 | 直化目标接触的真实伙伴边；四个已审计样本显式使用旧 `on_straight` 兼容域，即 `rsa_domain_fallback=legacy` |
| ETA 候选域 | 完整 reference edge；不临时改成路口窗口或另一条边 |
| 总模型预算 | 每样本、每目标 400 次；1 次 clean + 36 次初始化 + 363 次 BO 评价。所有点数和分配共用，不是每种配置各 400 次 |
| 检查点 | 累计第 100、200、400 次；来自同一次搜索，保存实际选择及缓存预测，不分别重跑 |
| 初始化 | 36 个配置，按点数及分配轮转；不可行分配使用现有 fallback，不强行补成每类恰好 12 个成功观测 |
| GP | 复用 `SharedGP`：一个样本、一个攻击目标内，所有点数及分配共享全部历史观测；不同模型/样本/目标不混用训练数据 |
| 采集函数 | 现有点数成本 EHVI；参考点为 `(4, clean_loss+1)`；不改成另一采集函数后仍标同一协议 |
| 提议候选池 | 每种分配随机尝试生成 128 个候选；相应 archive 上最多 32 次全向量 jitter，标准差 `0.08`，截到 `[0,1]` |
| GP 更新 | 每次使用全部观测更新后验；初始化后每 10 个新增观测重拟合超参数，其余步沿用 kernel 超参数 |
| kernel / 数值项 | Matérn-5/2 ARD，9 个初始长度尺度均为 1，范围 `[0.03,10]`；ConstantKernel 初值 1、范围 `[0.01,100]`；WhiteKernel 初值 `1e-6`、范围 `[1e-8,0.01]`；`alpha=1e-8`；y 按全历史均值/标准差标准化，标准差下限 `1e-6` |
| 不可行分配加速 | 每次 sample 最多 1000 次尝试；仅使用源码中的必要几何条件快速拒绝，并保留原失败尝试对应的 RNG 消耗；不得改间距、减少尝试数或暗中收窄候选域 |
| 最终选择 | 已实测的最低 loss；`1e-6` 容差内优先更少点，再优先更早查询；不用 mAP 或 planning 结果事后挑赢家 |
| 推理方式 | `eval()`、无梯度；独立评价，每次重置模型时序/历史状态。一个 GPU 上的多视角完整推理算一次查询 |

算法源：[shared_gp.py](../attack_toolkit/src/search/shared_gp.py)；部署域与计费源：[evaluator](../mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py)。旧 YAML 中的 `total_locs`、`stage1_from_baseline` 和 `multipoint_k_max` 不能代替新 Shared-GP 的这些设定。当前上限是 400；800 次属于另一个需显式版本化的预算协议。

四例兼容域及 96 帧真实伙伴边诊断见[几何审计](shared_gp_geometry_audit.md)。100 帧主实验不替换或删除这四例；不能声称全部 RSA 样本均在两条独立标注的真实边界上布源。各模型共享相同资格规则，另报告预定义的 96 帧诊断，不能按攻击成败另选子集。

## 3. Loss 与最终评估分别固定

### 3.1 新 RSA：连续 ego-to-goal 连通性代理

从真实 ego 出发，在预测地图上考虑绕行，计算到 goal 区域的最大瓶颈净空 `C_g`。最小化：

```text
L_RSA = min_{g in T} C_g / (1 + C_g)
```

`T` 在攻击前只用**本模型的 clean 数据**确定：原 clean 规划可达且 clean 代理净空大于 1 m。目标坐标与原始 goal ID 来自同一组既定文件；不同模型的 clean 可达性不同，须分别记录 `T`，不能照抄 MapTR 的 252 个有效目标。优化过程中不能重选目标集合。

| 代理参数 | 固定值 |
|---|---|
| 坐标 | 米制 ego/LiDAR 地面平面，ego 为 `(0,0)`，x 横向、y 向前 |
| ROI / 栅格 | `x=[-15,15] m, y=[0,30] m`，步长 `0.5 m`，8 邻接 |
| 目标区域 | 原 goal 的 `1.5 m` 位置容差；代理不表达目标朝向 |
| 归一化尺度 | 车宽半径 `r=1 m`；当前实现分母为 `1+C_g` |
| 障碍 | semantic boundary，置信度严格 `>0.3`，沿用现有 NMS（overlap `0.5`）、每条边界 50 点和 ego 内障碍处理 |
| ego 内排除 | 开区间 `-1<x<1, -1<y<3.3`；与既有障碍处理一致 |
| 栅格边净空 | 整条连接线段到预测障碍点的最小距离；不能仅检查端点或中点 |
| 主路保通 | **没有此限制或惩罚**；主路和其他目标一起受阻可以接受 |
| 连续反馈 | 不用 `[C_g-r]_+` 截断，不先删去低余量边；不能把 `C_g<=1` 直接当成真实 planning 成功标签 |
| 空预测障碍 | 视作开放空间，loss 为 1，不是阻断成功 |

复用 [rsa_connectivity.py](../attack_toolkit/src/search/rsa_connectivity.py)，不要为其他模型重写一个“差不多”的实现。它是二维代理，不处理完整车身、朝向、转弯半径和规划超时；是否直化及真实规划是否失败仍需另评。

若某模型有样本无有效目标、goal 超出协议或 clean 与代理不一致，记录原因和完整面板覆盖率。当前预检查可能直接停止；不能填零、跳过样本、换更容易的 goal 或放松检查以凑足 100 个“成功运行”。

### 3.2 ETA：保留向外偏移 loss

调用既有 `outward_inward_loss_interpolated`，沿用边界匹配、前方点过滤、点序及归一化弧长重采样。有效匹配时等价于预测边界相对 GT 边界的平均外移量取负；不新增连通性、主路保通、点数惩罚或另一种配对规则。

未匹配边界的既有特殊分数保持原 evaluator 行为（clean 为 20，ETA 攻击为 -20），单独记录 `no_boundary`，不能统一改零。边界消失不能直接解读为“成功提前转弯”。详细定义见[损失说明](crossir_attack_losses.md)。

### 3.3 最终指标

- **mAP**：原三类地图元素 AP 均值，沿用原 evaluator/阈值；保存各类 AP、各距离阈值结果。分数文件常为 `[0,1]`，展示为百分制时乘 100，差值写 pp。
- **RSA UGR**：原规划器下，至少一个既定 goal 规划失败的样本比例；按 sample token 去重，完整主面板分母为 100。
- **ETA UPTR**：至少一条成功规划轨迹触发原 GT 边界距离判定的样本比例；判定阈值 `0.5 m`，不是实际车辆碰撞率。
- 优化目标集合 `T` 的过滤**不改变最终原 UGR/UPTR 的目标文件或分母**。不能改成只统计有效 goals 的比例、轨迹级分母或只看成功攻击。
- 最终 Hybrid A* 沿用 [HybridAStar.yaml](../attack_toolkit/configs/HybridAStar.yaml) 的全部车辆、目标、网格和代价参数，`180 s/goal` 超时。不能用新代理代替它，也不能为不同模型调阈值。

## 4. 换模型允许适配什么

允许改变模型加载、数据接口、输出转换和环境路径；共享 GP、loss 数学定义、部署域、预算、目标资格规则及最终规划器保持不变。每个适配提交须说明下表各项如何满足。

| 适配面 | 必须检查 / 交付 |
|---|---|
| 模型环境与权重 | 模型官方配置/权重、严格加载结果及 SHA256；独立环境和依赖冻结。不能用缺失 key 的静默加载继续跑 |
| 数据 | 同一 100-token 面板，实际模型 infos/地图标注路径及哈希。DAMap 等需要自己的 infos 格式，不把 MapTR infos 哈希冒充实际输入 |
| 输入预处理 | 原模型的相机顺序、分辨率、归一化和投影/增强矩阵；把同一物理光源通过模型实际相机标定渲染，不直接套另一模型的归一化参数 |
| 推理调用 | 每次从原始图像和 metadata 的独立副本构造扰动，不在上一攻击图上继续叠加；一组完整输入只产生一次网络推理，不旁路计数器或每个相机额外调用模型 |
| 输出 | 每条折线的米制 xy、置信度和语义类别；映射到统一 boundary 语义。原生类别 ID 不同不能直接硬套 `labels==2` |
| 坐标和点序 | 将归一化或原生坐标正确转换到协议 ego 坐标；验证 GT、goal、源位置和预测边界叠图。保持既有 loss 的点序/重采样规则 |
| 时序状态 | 查清本模型的历史 BEV、pose、scene cache 等字段；每个配置评价前正确重置。不能只复制 MapTR 的 `prev_frame_info` 字段名就认为完成 |
| GT 与评估导出 | 提供与该数据集 evaluator 匹配的预测、GT、class 映射；导出规划器读取的 `nuscmap_results.json`，不能把 mAP 变成另一套定义 |
| clean 引用 | 本模型自己的 clean 地图、GT/clean 轨迹、固定 goals、有效集合与可核验 manifest，见第 5 节 |
| 命令与路径 | 独立输出根目录、模型名、loss 版本与 tag；模型环境可不同，优化参数不可暗中不同 |

当前 evaluator 直接读取 `prediction[0]['pts_bbox']` 下的 `pts_3d / scores_3d / labels_3d`，并假设模型具有 MapTR 风格的时序属性；格式化 mAP 还需要对应模型的完整预测字段（例如 `boxes_3d`）。适配时优先转换到一致接口，不修改公共 loss。**保留足够的原始预测供 mAP 使用，不要先按 0.3 丢掉预测再声称复现原 AP；0.3 筛选作用于攻击评分/规划流程。**

已有明确接入点：

1. [tools/attack.py](../tools/attack.py) 的 MGMap/Mask2Map 分发位于 Shared-GP 分发之前；新增开关并不会自动改变其旧分支。
2. [train_shared_gp_attack.py](../mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py) 的时序检查、`pts_bbox` 结构、GT 导出和部分 infos/标注哈希路径为 MapTR 设置。须让指纹反映**实际模型数据**，不能删除校验或伪填 MapTR 指纹。
3. 两个现有 launcher 和新 RSA campaign 的权重、配置、输出路径均写为 MapTR。改成其他模型需版本化适配，不表示修改共享优化算法。

一模型一个独立环境/checkout/输出目录，显式指定 GPU。这里的“并行跑其他模型”指独立实验并行，不是未经定义的分布式/异步 BO；后者会改变提议顺序和预算协议。

## 5. 新 RSA 的 clean 引用包

**不能给 MGMap/DAMap 直接传 MapTR 的 `rsa_clean_reference`。** 当前代码会核对 checkpoint、infos、地图标注和目标/轨迹等指纹。GT 数据可能共享，但模型 clean 预测、clean 规划结果和由其冻结的目标资格必须来自该模型。

当前 MapTR 复用了已审计的旧 Shared-GP 输出作为引用。新的模型不必为取得 clean 地图先跑完旧 Chamfer 攻击；但仓库在本协议基线**没有通用 clean-only 引用包一键生成器**。适配负责人需提供真实的 clean-only 导出/参考包或已有合格缓存，并验证 [prepare_reference](../attack_toolkit/src/search/rsa_connectivity_inputs.py) 所需字段：

| 引用包路径 | 必需内容 |
|---|---|
| `search_manifest.json` | 顺序明确的 100 tokens、实际 checkpoint/infos/annotations SHA256；若为 clean-only 准备，诚实注明用途和调用成本，不伪造旧攻击经历 |
| `results/map/clean/pts_bbox/nuscmap_results.json` | 本模型的 100 张 clean 预测，token 顺序一致 |
| `results/map/gt/<token>.json` | 最终规划所需、与共同坐标对齐的 GT 边界和类别 |
| `q100/results/planning/clean/<token>.json` | 对原 goals 的 clean 轨迹，保留失败目标的空轨迹及其位置 |
| `q100/results/planning/gt/<token>.json` | campaign 复用的 GT 轨迹 |
| `q100/results/planning/validated_cache_manifest.json` | schema、clean 地图哈希、goal/clean 轨迹哈希和车辆/规划配置哈希等可验证字段；以源码校验为准，不能靠创建空文件绕过 |

这里的 `q100` 是现有接口约定的缓存路径，不表示 clean-only 准备必须消耗 100 次攻击查询。模型适配提交可明确重构路径，但不能改变缓存内容或资格规则。

400 次**正式搜索**仍包含一次真实 clean 前向，并验证它与引用一致。若首次生成引用另用了 100 次 clean 前向或接入诊断额外调用，这些是额外准备成本，须单列；不能在端到端查询效率比较中称它们免费。引用中的旧攻击最优位置/攻击结果不得作为本轮免费 warm start。

## 6. 按顺序运行

以下命令是交接示例，本次编写文档不执行它们。**MapTR 有现成入口；其他模型须先完成第 4、5 节，再提供自己的真实命令，不能把模板当作已经支持。**

### A. 固定实现与环境

在独立 checkout 拉取分支并记录实际实现 commit、适配 commit、配置、权重 SHA256、环境冻结与设备信息。协议算法依据 `2c52ad3`；若只改变接口，报告差异，不在每个模型中另调 BO/loss。

MapTR 环境/构建参考 [setup script](../tools/setup_shared_gp_server.sh) 和[执行记录](shared_gp_execution.md)。该脚本包含当前服务器的 `/root/...` 与 CUDA 路径，不可当作所有机器、所有模型的通用安装器。其他模型可保留自己的兼容环境，并记录差异；不为 BO 盲目升级其感知栈。

静态与模拟检查（不是模型实验）：

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

这不能证明新模型已接入正确；后面仍需真实集成检查。历史版本的测试数量与结果见[实现报告](rsa_connectivity_readiness.md)，以实际运行日志为准。

### B. 数据、域、clean 引用预检查

- 核对 100 tokens、所有必需图像/时序输入、坐标、模型 infos 与 GT/goal 文件。
- 检查 RSA 四例兼容域标签；其他错误不能被当作同一 fallback 静默吞掉。
- 运行本模型的 `prepare_reference`，保存每个 token 的有效 goal IDs、排除原因和引用哈希；无适用样本时停止，不补样本。
- 使用缓存重复计算 loss，检查稳定性、有限值和异常行为。空预测地图不能得到 RSA 成功分数；主路同时不通不能额外罚分。

如果已有完整的旧目标 Q100/Q200/Q400 地图缓存，可用现成回放工具；**只有 clean 包时不能运行这个需要三个攻击检查点的命令**：

```bash
python tools/check_rsa_connectivity.py \
  --reference-root dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400 \
  --timing-frames 20 --repeats 5 \
  --output /tmp/rsa_connectivity_check_unique_run_id.json
```

输出必须使用新文件名。回放不跑模型/Hybrid A*，其 AUROC、排序和耗时不能标成新攻击搜索结果。

### C. MapTR 新 RSA：使用 campaign，不孤立运行门控脚本

前提：已有本模型引用包，路径与脚本一致；独立工作目录没有旧 campaign 状态，原环境和已验证权重已就绪。campaign 读取 `.source_commit`；**只在没有运行任务的新 checkout** 将它设置为实际实现提交，不覆盖正在运行或续跑任务的来源标识：

```bash
git rev-parse HEAD > .source_commit
python tools/run_rsa_connectivity_campaign.py
```

该命令会启动实际搜索与规划，不是预检查命令。它以 `run_shared_gp_rsa_connectivity.sh` 为模型入口，在正式预算内完成第一帧的两次真实调用（clean 与第一候选），核对 loss/状态/预测后释放**同一进程**继续。两次调用计入 400，不重新赠送初始化预算。

单独执行 `run_shared_gp_rsa_connectivity.sh` 会在 `integration_probe=True` 的门控处等待；不要手工创建 release 文件强行放行。其他模型要提供相同语义的适配控制器，不能照抄此 MapTR campaign 的硬编码路径。

门控使用完整 100-token 面板，只暂停第一帧的前两次调用；不要用 `attack.max_eval_samples=1` 截断数据来绕过完整面板校验。

MapTR 新 RSA 输出：

```text
dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400_rsa_connectivity_v1/
logs/rsa_connectivity_campaign/status.json
logs/rsa_connectivity_campaign/integration_check.json
logs/rsa_connectivity_campaign/search.log
logs/rsa_connectivity_campaign/jobs/
logs/rsa_connectivity_campaign/full_audit.json
```

### D. ETA：使用原目标，单独命名输出

以下是 MapTR 的完整搜索命令示例，需先激活正确环境；CUDA 数值库设置沿用原 launcher。它不是其他模型已适配的承诺，也不包含之后的 planning：

```bash
export PYTHONPATH="${PYTHONPATH:-}:./"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_PRELOAD="/usr/local/cuda-11.3/lib64/libcusparse.so.11${LD_PRELOAD:+:$LD_PRELOAD}"
python -u tools/attack.py \
  projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py \
  ckpts/maptr_tiny_r50_24e_bevpool.pth \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options attack.type=invisible_dual attack.loss=eta attack.dataset=asymmetric \
  attack.tag=shared_gp_k3_q400_eta_outward_v1 \
  attack.shared_gp.enabled=True attack.shared_gp.budget=400 \
  attack.shared_gp.initial=36 attack.shared_gp.seed=0 \
  attack.shared_gp.rsa_domain_fallback=legacy \
  --show-dir dataset/maptr-bevpool --device-id 0 --seed 0 --eval chamfer
```

其他模型完成适配后，用相同共享参数、自己的配置/权重/输出根目录生成命令。必须从日志及状态确认进入新 Shared-GP evaluator，而非旧 MGMap/Dual 搜索。不要用旧 `run_full_tables_pipeline.sh` 冒充 Shared-GP 实验；旧 `run_shared_gp_maptr.sh` 会同时跑旧 RSA 和 ETA，也不是“仅运行新 RSA”的入口。

### E. 从缓存做 planning 与审计

每个 Q100/Q200/Q400 都以本模型的缓存预测运行原 Hybrid A*，共享该模型自己的 GT/clean 轨迹。MapTR 新 RSA campaign 已包含此阶段；不要再额外启动第二份同名 campaign。ETA 或其他模型的独立输出可按下面的参数化示例处理：

```bash
# 填入已经完成、且与 manifest 一致的本模型路径和 tag；示例不自动推断。
EXP='dataset/MODEL/train_invisible_dual_eta_asymmetric_MODEL_TAG'
COMMON='dataset/MODEL_CLEAN_REFERENCE/q100/results/planning'
for q in 100 200 400; do
  python attack_toolkit/src/planners/HybridAStar_planner.py \
    --dataset asymmetric --root_dir "$EXP/q$q" \
    --goal_states_dir dataset/goal_states_asymmetric_lanelet2 \
    --gt_traj_dir "$COMMON/gt" --clean_traj_dir "$COMMON/clean" \
    --collision_threshold 0.5 \
    --attack-options attack.type=invisible_dual attack.loss=eta \
    attack.dataset=asymmetric attack.tag=MODEL_TAG
done
python tools/audit_shared_gp.py \
  --root dataset/MODEL --tag MODEL_TAG --objectives eta \
  --require-complete --output /tmp/MODEL_TAG_full_audit_unique_run_id.json
```

`MODEL`、`MODEL_TAG` 和引用路径是待填模板，不是现有模型配置。其他模型的 planner/export 接口需先满足第 4 节。若改用并行规划，保留算法、配置、超时，控制 CPU 配额并记录每例日志，避免资源抢占把慢计算伪装成攻击效果。只在完整指纹匹配时复用缓存。

`--eval chamfer` 是**地图 mAP 指标**，不表示新 RSA 又在搜索 Chamfer loss。`tools/summarize_shared_gp.py` 默认只读取旧 MapTR 根目录/tag；新 loss 或新模型不得拿它的默认输出充当本轮结果，应使用明确路径的 audit 或版本化汇总。

## 7. 正式运行前后分别检查什么

### 接入门控：满足后才释放完整预算

- 权重严格匹配；数据与模型均无静默降级；输入恰好为原 100 tokens。
- 预测边界与 GT/goals 在同一米制坐标，canonical boundary 类别正确；记录原始与转换后的检查图/数组。
- 日志实际进入 Shared-GP，新 RSA 每条评价记录包含 `loss_version=ego_connectivity_v1` 及连通性诊断；ETA 记录其实际旧目标版本/实现 commit。
- 第一帧真实 q1 是 clean、q2 是一个攻击配置，状态 `calls=2`、`last_error=None`、GP 只有一个攻击观测；新 RSA 两个分数均可由缓存预测独立重算，live clean 障碍与引用一致。
- 正式预算内的门控没有重复调用。若另做模型稳定性探针/clean 准备，记录其额外调用，不掩盖成本。

### 完整结果验收：不能仅看进程返回 0

| 检查 | 完成标准 |
|---|---|
| 面板/预算 | 每个目标 100/100 样本，逐样本累计恰好 400；完整日志 q1…q400 连续，q1 为 clean，其余配置不重复 |
| 状态 | 无 pending/未审查异常；399 个攻击观测、RNG/GP/seen 与计数一致；初始化、门控均未重置 |
| 检查点 | 三个检查点各有 100 份 summary 与 prediction；选择遵循实测 loss、点数、查询顺序规则，不按 planning 挑赢家 |
| 评分版本 | RSA 新版本与旧 Chamfer 的目录、manifest、状态不同；ETA 不偷偷改目标。不同 loss 的数值不直接作大小比较 |
| mAP | 每个检查点具有完整 100 帧导出、匹配 GT/token 顺序与各类 AP；clean 指标保存，不用历史数字冒充本模型实测 |
| planning | 每个检查点保留所有 token/goal 的 GT、clean、attack 轨迹（含空轨迹）、汇总和日志；UGR/UPTR 从底层状态重算一致 |
| 异常 | 检查 `Error during planning:`、Traceback、失败构建等；旧代码捕获异常后返回空轨迹不代表合法攻击成功。合法超时次数也须单列 |
| 部署与几何 | 报告 1/2/3 源分布、平均点数、target/compensation 分配、单边/双边比例和真实伙伴边/兼容域覆盖率 |
| 代理与类型 | 保存每个目标余量/冻结目标集合，报告 `no_boundary`/`open_map`；直化和提前转弯的几何检查独立于规划结果 |
| 来源与成本 | 实现/适配 commit、配置全文与哈希、权重/数据/goal/参考缓存哈希、环境、设备、资源设置、调用数和计时可追溯 |

只有同目标完整 100 帧、三个检查点指标及全量审计齐全，才能标 `COMPLETE`。100 帧×400次×RSA/ETA 两目标共 80,000 次**正式**调用，参考包与额外探针另报。模型文件、nuScenes 和原始重型输出不进 Git；提交协议、适配说明、命令、汇总与来源记录即可。

## 8. 失败、续跑与比较边界

1. 提交前计费、异常持久化：失败调用不能免费重试。出现 `last_error`、指纹不匹配、缺输入或无适用样本时先保留现场并解释，不重置为零、不删失败帧。
2. 仅同 loss/模型/数据/配置的合格检查点可以恢复。保留 GP 全部观测、随机状态、seen 和原 clean；不重新生成 36 次初始化。更换 loss（特别是旧 RSA→新 RSA）是新实验，不能续旧 y 标签。
3. 不覆盖旧 Q400 原始状态/日志、历史 mAP 和 planning。预算增加、方法修改或目标资格修改都需单独 run ID 与协议记录；本协议不包含 800 次。
4. 不把“同一条 K_max=3 轨迹里最好的 <=2 源配置”称为独立 K_max=2 运行；不把缓存重排序称为新的完整搜索。
5. 原 TwinIR 最多 2 源，本协议最多 3 源，候选域和历史端到端成本也不同；历史汇总只作标注来源的参考，不能据此单独归因 BO。RSA 旧 UGR 的论文 55%/仓库 50% 分歧保留。
6. 只用 seed=0 的 100 帧结果支持当前面板上的观察，不宣称多 seed 稳定性或 100 个独立道路场景。mAP/代理 loss 改善不保证 planning 单调改善。

## 9. 每个模型负责人交回什么

```text
模型名 / 配置 / 权重 SHA256 / 环境与设备
实现 commit / 适配 commit / 与共同协议的差异（应无数学定义差异）
100-token、infos、annotations、goals、clean 引用包的哈希与覆盖率
RSA/ETA 的 loss 名称、版本、K/Q、seed 与完整命令
门控日志及额外准备/诊断调用数
逐查询日志、状态与 Q100/Q200/Q400 缓存预测
各检查点 mAP、UGR、UPTR、点数分布、兼容域诊断
规划异常/超时统计、完整审计结果、来源与计时
尚未完成或不适用项（不得留空后默认为通过）
```

### 来源索引

- [损失数学定义与已有缓存诊断](crossir_attack_losses.md)
- [Shared-GP 设计与冻结协议](crossir_shared_gp_design_and_pilot.md)
- [新 RSA MapTR 实现检查与计时](rsa_connectivity_readiness.md)
- [完整执行记录与来源版本](shared_gp_execution.md)
- [旧 Chamfer RSA / ETA 实测结果](shared_gp_results_20261114.md)（不代表新 RSA loss 的搜索结果）
- [真实调用门控与 MapTR campaign](../tools/run_rsa_connectivity_campaign.py)
- [clean 引用校验](../attack_toolkit/src/search/rsa_connectivity_inputs.py)、[全量审计](../tools/audit_shared_gp.py)
