# MGMap 新 RSA 并行准备

2026-11-14 用户追加授权：在 MapTR 继续运行时，准备并行执行 MGMap 的新 RSA。

**当前状态：COMPLETE_FULL_PANEL_CLEAN_RETAINED。2026-11-15用户确认使用完整100帧分母；94帧采用攻击预测，6帧保留clean、不施加攻击。Q400全量mAP为53.844871、UGR为58%。clean mAP为59.595908、UGR为26%。** 下方保留资格停止和独立推进的历史记录；新的统计决定以本段及末节为准。

- 面板、K、预算：相同官方 100 帧，K_max=3，seed=0，每帧累计 400 次，保存 Q100/Q200/Q400；仅 RSA。
- 使用 MGMap Camera/R50/30e 官方 checkpoint。完整文件 630,348,753 字节；原文件保留于本机。为降低传输成本，剥离 optimizer 后的推理文件为 223,904,111 字节，956 个 state_dict 张量已逐项 `torch.equal` 验证，无 dtype 或参数变化。来源和两个文件哈希随 `weight_transfer.json` 保存。
- 独立目录 `/root/MGMap-setup`，复用只读依赖，不向 MapTR 环境安装或升级包。MGMap GKT 独立编译及模型注册已通过；首次打包漏 CUDA 头文件的构建失败日志保留，补齐后构建成功。
- MGMap 主路径预测返回值可兼容现有 Shared-GP。现有通用 `tools/attack.py` 的 MGMap 分支优先级会绕过 Shared-GP，因此使用独立入口，避免修改运行中的 MapTR。
- 必须使用 MGMap 自身 clean 预测/规划来确定目标资格。先取得每帧一次 clean forward，将它记为该帧的第 1 次调用；后续搜索仅在这一位置复用已取得的预测，再进行 399 次真实 forward。总实际模型调用仍是 40,000，非 40,100。
- 先做一帧真实 clean 接入并保留预测，随后完成其余 99 帧 clean。每次 forward 前持久化收费，失败记录阻止静默重试。搜索接入检查仍占首帧累计两次调用，不增加免费样本。
- clean 规划使用原 Hybrid A*、1.57 rad 初始朝向、5 m/s 初始速度及原超时。只有 MGMap GT 与原 GT 文件逐帧完全一致时才复用 GT 轨迹；否则计算其 GT 轨迹一次。clean-only manifest 不伪造 attack 轨迹或 Q100 结果；`q100/results/planning` 仅为现有 reference reader 的目录兼容。
- CPU：MGMap 运行分配 4 个独立 CPU（2 模型/2 规划），原 MapTR CPU 亲和性不动。MapTR 接近最后十帧时不再启动 MGMap 新规划任务；MapTR 全量地图 AP 计算期间暂停 MGMap 模型进程组，避免抢占 CPU。不会暂停正在计时的规划任务。
- 未放宽空目标或不适用规则。MGMap 100 帧 clean 资格预检查通过后才启动正式搜索，遇到不适用样本明确停止核查。

入口：[MGMap 控制器](../tools/start_mgmap_rsa_campaign.py)、[模型与收费适配](../tools/prepare_mgmap_rsa.py)、[clean 规划](../tools/plan_mgmap_clean.py)。24 项本机测试通过，含首次 clean 复用一次、恢复后不复用、非法收费记录停止。

实际接入记录：

- 首帧为 `6e147994a5e3493d86a928a612ff5791`；有效障碍采样点 150，输入 `[1,6,3,480,800]`，CUDA 峰值分配 1,082,384,384 字节。该 forward 已包含在 100 次 acquisition 中。
- 官方 checkpoint 另有固定 `grid_offsets` buffer，而本仓库定义为 nonpersistent。先验证该 buffer 与运行时 15×2 网格逐值相等，再允许严格加载它，未放宽其他参数检查。严格加载失败、首次相对图像路径链接缺失均发生在 forward 前；两份失败记录保留，消耗模型调用均为 0。
- 独立目录的 `data`、`dataset`、`attack_toolkit` 链接到原共享数据/只读工具；没有重复展开 nuScenes。所有 100 帧 GT 文件与原 GT 逐项完全一致，因此复用原 GT 轨迹。
- clean acquisition 的模型配置包含官方 FP16 设置，运行源为 `f31c90f`；未来搜索源为 `dec8b5f`，只增加 clean mAP 缓存保护，不改变模型或 loss。clean mAP 来自缓存的 CPU 评估，新增模型调用为 0，未覆盖冻结地图。
- 准备控制器状态：`/root/MGMap-setup/logs/campaign_status.json`；后续搜索/规划状态：`/root/MGMap-setup/source/logs/rsa_connectivity_campaign/status.json`。原 MapTR runtime 仍为 `2c52ad3`，未同步 MGMap 适配改动到其运行目录。

## 资格停止记录

以下六帧各有两个原目标，两个目标在原 clean Hybrid A* 中均不可达；其 clean 连通性余量也均小于车宽半径 1 m，约 0.29--0.60 m。因此是原本已经阻断，不是仅粗网格误判。其余 94 帧有符合规则的目标。

```text
457185e7311943ec97c79aea2a45df79
e9e1871dddf94ba7ba46a76dcf027bab
bd608be2ea8d4d0bac3a691bdcb20f08
d20f18baff6d46ad9bff2783474d2cf2
99df68e72fe14d91b11c4ba652c55214
f224f2685d184030bb959faeba154abe
```

准备仍只有 100 次实际 clean forward，RSA 搜索调用为 0。现场与 `logs/goal_eligibility_diagnosis.json` 保留，没有删样本或放宽规则。已向用户提出：94 帧各 400 次、6 帧保留 clean 并明确 N/A，同时报告完整 100 帧与适用子集；若获准，总实际调用为 `94*400+6=37,606`。该建议尚未获授权实施，不能当作已启动的实验。

## 独立推进有效帧

6 帧如何纳入最终结果仍待用户决定；其余 94 帧在两种处理方案中都使用相同冻结目标和 400 次预算，且 GP 按帧独立。为继续已授权工作，新增显式 `--defer-ineligible` 执行模式：只推进这 94 帧，保留原 100-token 执行 manifest，并将 6 帧列为 pending。

适配器为 reference reader 构造有父哈希的 94 帧引用视图，未改原 clean 包或任何有效帧的 loss/目标。数据集面板仍为 100，6 帧不产生假查询、预测或“最优解”；完整地图导出在缺失的 pending 快照处等待。该模式不等同于批准将 6 帧当作 clean 结果，更不能标完整 100 帧 COMPLETE。最终汇总、N/A 状态和预算结算须等用户决定后明确记录。

代码：[延后处理适配器](../tools/mgmap_deferred_adapter.py)。26 项测试通过，覆盖保留完整面板、仅延后指定帧以及缺快照时不伪造预测。

实际 partial runtime 为 `86deb238e6f802502b5031740e99a95af6b97ac9`；控制器 PID `91789`、模型 PID `91790`。首帧累计 q1/q2 loss 为 `0.6110854881124476` / `0.6114468403384817`，由缓存独立重算一致，q2 为真实攻击 forward，q1 复用已计费的 clean acquisition。94 帧搜索继续遵循同一 400-call 协议；6 帧没有分配处理规则。完整导出会在这些 pending 快照缺失处等待，而非填入默认预测。

## 2026-11-15：用户确认完整100帧统计

UGR 本来就包含 clean 下的不可达样本。缺少可优化目标不等于不能进入评估分母。用户确认按100帧汇总后，94帧使用对应预算下的攻击预测，6帧在所有检查点保留原clean预测和轨迹，不伪造搜索记录、400次调用或优化结果。

| Q（94个攻击帧） | 完整面板 | mAP | UGR | UPTR |
|---:|---:|---:|---:|---:|
| 100 | 100 | 54.73 | 59% | 10% |
| 200 | 100 | 54.73 | 59% | 10% |
| 400 | 100 | 53.84 | 58% | 12% |

使用原数据集评估器在合并的全部100份地图上重算AP/mAP，不用子集mAP加权；UGR/UPTR从全部轨迹按原规则重算。已核对94帧各400条连续查询、399个唯一攻击配置、所选检查点、状态无pending，以及282个原规划case输入签名。6帧预测逐项匹配clean缓存，所有输出均核对token覆盖与对应来源。新增模型/完整规划调用均为0，总实际模型调用 `94*400+6=37,606`。

结果：[完整100帧评估记录](results/mgmap_rsa_full_panel_20261115.json)。原始报告保存在 `outputs/mgmap_full_panel_20261115/summary.json`，含每帧goal状态和输入哈希。服务器独立结果目录为 `/root/MGMap-setup/full_panel_clean_retained`，原partial搜索目录和历史停止记录保持原样。表中统计口径已统一，但不能宣称全部100帧均进行了400次攻击搜索。
