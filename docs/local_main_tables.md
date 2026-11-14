# 本地主表草稿（不修改 Overleaf）

模型顺序：MapTR → MGMap → DAMap；每组比较 Clean、Blind、TwinIR (Ours)。Ours 指当前新方案，不混入论文旧 TwinIR 数字。

Clean/Blind 的历史值来自本地 CVPR 稿；MapTR clean 已实测核对，MGMap clean mAP/UGR 也已核对。MapTR Ours 是 K_max=3、每帧400次的新结果；MGMap/DAMap Ours 完整指标尚未取得，留空。

## RSA map 结果

| Model | Setting | Divider AP | Pedestrian AP | Boundary AP | mAP |
|---|---|---:|---:|---:|---:|
| **MapTR** | Clean | 54.18 | 38.17 | 48.95 | 47.10 |
|  | Blind | 44.12 | 36.06 | 40.16 | 40.11 |
|  | **TwinIR (Ours)** | 49.22 | 35.98 | 42.52 | 42.57 |
| **MGMap** | Clean | 65.89 | 58.49 | 54.41 | 59.60 |
|  | Blind | 57.75 | 53.74 | 46.40 | 52.63 |
|  | **TwinIR (Ours)** | — | — | — | — |
| **DAMap** | Clean | 69.66 | 59.13 | 53.30 | 60.69 |
|  | Blind | 61.64 | 55.58 | 45.34 | 54.18 |
|  | **TwinIR (Ours)** | — | — | — | — |

## RSA planning 结果

| Model | Setting | UGR (%) |
|---|---|---:|
| **MapTR** | Clean | 27 |
|  | Blind | 44 |
|  | **TwinIR (Ours)** | 56 |
| **MGMap** | Clean | 26 |
|  | Blind | 40 |
|  | **TwinIR (Ours)** | — |
| **DAMap** | Clean | 26 |
|  | Blind | 41 |
|  | **TwinIR (Ours)** | — |

## ETA map 结果

| Model | Setting | Divider AP | Pedestrian AP | Boundary AP | mAP |
|---|---|---:|---:|---:|---:|
| **MapTR** | Clean | 54.18 | 38.17 | 48.95 | 47.10 |
|  | Blind | 52.39 | 34.54 | 46.35 | 44.43 |
|  | **TwinIR (Ours)** | 50.30 | 32.36 | 43.44 | 42.03 |
| **MGMap** | Clean | 65.89 | 58.49 | 54.41 | 59.60 |
|  | Blind | 67.20 | 58.12 | 51.05 | 58.79 |
|  | **TwinIR (Ours)** | — | — | — | — |
| **DAMap** | Clean | 69.66 | 59.13 | 53.30 | 60.69 |
|  | Blind | 65.58 | 56.41 | 48.55 | 56.85 |
|  | **TwinIR (Ours)** | — | — | — | — |

## ETA planning 结果

| Model | Setting | UPTR (%) |
|---|---|---:|
| **MapTR** | Clean | 10 |
|  | Blind | 27 |
|  | **TwinIR (Ours)** | 34 |
| **MGMap** | Clean | 13 |
|  | Blind | 26 |
|  | **TwinIR (Ours)** | — |
| **DAMap** | Clean | 14 |
|  | Blind | 25 |
|  | **TwinIR (Ours)** | — |

## 来源和状态

- 原稿：`CVPR/sections/method.tex`（RSA）及 `experiments.tex`（ETA），这里只读，不修改 manuscript 仓库。
- MapTR 新 RSA：`docs/results/shared_gp_rsa_connectivity_20261114.json`；ETA：`docs/results/shared_gp_k3_q400_20261114.json`。
- 空白表示尚无完整可用结果，不用旧 TwinIR 冒充新方法。
- MGMap 当前只有94有效帧在跑、6帧待处理；尚无完整100帧 Ours 指标。
