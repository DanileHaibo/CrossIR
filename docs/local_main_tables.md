# 本地 Table 2–5 主表草稿

更新：2026-11-15。仅维护本地文件，不修改 Overleaf。模型顺序 MapTR → MGMap → DAMap，每组比较 Clean、Blind、CrossIR (Ours)。

**来源：**MapTR/MGMap 的 Clean 为100帧实测；MapTR Ours 为已审计 K_max=3、每帧400次结果（RSA新连通性loss，ETA原outward loss）。所有 Blind 和 DAMap Clean 为论文历史值，以 † 标记。MGMap RSA Ours 使用94帧攻击+6帧保留clean的完整100帧面板。— 表示尚无完整结果。

## Table 2. RSA map 结果

| Model | Setting | Divider AP | Pedestrian AP | Boundary AP | mAP |
|---|---|---:|---:|---:|---:|
| **MapTR** | Clean | 54.18 | 38.17 | 48.95 | 47.10 |
|  | Blind† | 44.12 | 36.06 | 40.16 | 40.11 |
|  | **CrossIR (Ours)** | 49.22 | 35.98 | 42.52 | 42.57 |
| **MGMap** | Clean | 65.89 | 58.49 | 54.41 | 59.60 |
|  | Blind† | 57.75 | 53.74 | 46.40 | 52.63 |
|  | **CrossIR (Ours)** | 60.40 | 56.85 | 44.28 | 53.84 |
| **DAMap** | Clean† | 69.66 | 59.13 | 53.30 | 60.69 |
|  | Blind† | 61.64 | 55.58 | 45.34 | 54.18 |
|  | **CrossIR (Ours)** | 58 | — | — | — |

## Table 3. RSA planning 结果

| Model | Setting | UGR (%) |
|---|---|---:|
| **MapTR** | Clean | 27 |
|  | Blind† | 44 |
|  | **CrossIR (Ours)** | 56 |
| **MGMap** | Clean | 26 |
|  | Blind† | 40 |
|  | **CrossIR (Ours)** | — |
| **DAMap** | Clean† | 26 |
|  | Blind† | 41 |
|  | **CrossIR (Ours)** | — |

## Table 4. ETA map 结果

| Model | Setting | Divider AP | Pedestrian AP | Boundary AP | mAP |
|---|---|---:|---:|---:|---:|
| **MapTR** | Clean | 54.18 | 38.17 | 48.95 | 47.10 |
|  | Blind† | 52.39 | 34.54 | 46.35 | 44.43 |
|  | **CrossIR (Ours)** | 50.30 | 32.36 | 43.44 | 42.03 |
| **MGMap** | Clean | 65.89 | 58.49 | 54.41 | 59.60 |
|  | Blind† | 67.20 | 58.12 | 51.05 | 58.79 |
|  | **CrossIR (Ours)** | — | — | — | — |
| **DAMap** | Clean† | 69.66 | 59.13 | 53.30 | 60.69 |
|  | Blind† | 65.58 | 56.41 | 48.55 | 56.85 |
|  | **CrossIR (Ours)** | — | — | — | — |

## Table 5. ETA planning 结果

| Model | Setting | UPTR (%) |
|---|---|---:|
| **MapTR** | Clean | 10 |
|  | Blind† | 27 |
|  | **CrossIR (Ours)** | 34 |
| **MGMap** | Clean | 13 |
|  | Blind† | 26 |
|  | **CrossIR (Ours)** | — |
| **DAMap** | Clean† | 14 |
|  | Blind† | 25 |
|  | **CrossIR (Ours)** | — |

## 来源与缺项

- [新 MapTR RSA 全量报告](shared_gp_rsa_connectivity_results_20261114.md)；[MapTR ETA 所在的原结果报告](shared_gp_results_20261114.md)。
- [MGMap clean 实测与覆盖率快照](results/mgmap_main_table_snapshot_20261115.json)：已重算原指标，新增模型调用和完整规划调用均为0。
- MGMap RSA 按用户确认的完整100帧统计：94帧采用Q400攻击预测，6帧保留clean、不施加攻击；全量mAP重新计算，UGR分母为100。不是94帧mAP加权。每个攻击帧400次，总实际模型调用37,606次。详见[合并评估记录](results/mgmap_rsa_full_panel_20261115.json)。
- MGMap ETA、DAMap新方案未跑，Ours留空。Blind与DAMap Clean沿用本地CVPR稿的历史值，不用原论文TwinIR填充新Ours。
- 表的原始精度与逐行来源：[JSON](results/local_main_tables.json)。本地排版版本：[LaTeX](local_main_tables.tex)，未同步到Overleaf。
