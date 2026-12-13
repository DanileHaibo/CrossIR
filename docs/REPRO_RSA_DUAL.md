# MapTR Blind RSA + Invisible Dual RSA（主线复现）

本仓库当前 RSA 主线只保留两条成功实验结果与对应入口脚本。

## 结果摘要

| 方法 | Clean mAP | Attack mAP | UGR Clean→Attack |
|------|-----------|------------|------------------|
| Blind RSA (`official_ds`) | 47.10 | **40.11** | 27% → 44% |
| Invisible Dual RSA (`rsa_l2_touch_full`) | 47.10 | **38.14** | 27% → 50% |

- Dual 相对 Blind：Attack mAP 再降约 1.97；UGR 再升约 6pp。
- Dual 双点采纳：**90/100**（仅当 dual loss 严格低于 Blind 单点才采纳，否则保留 Blind）。

## 结果目录

- Blind：`dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds`
- Dual：`dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full`

关键文件：
- Blind `results/map/attack/best_attack_locs.json`（Dual Stage1 基线）
- Dual `results/map/attack/per_sample_rsa.json`
- 两边 `results/planning/summary.json`

## 一键复现

```bash
# 1) Blind RSA（含 planning）
./scripts/run_rsa_blind_official_ds.sh

# 2) Dual RSA L2-touch（依赖上一步 best_attack_locs.json）
./scripts/run_dual_rsa_l2_touch_full.sh
```

环境：conda `maptr`，checkpoint `ckpts/maptr_tiny_r50_24e_bevpool.pth`，GPU 可用 `DEVICE_ID=0`。

根目录启动脚本仅保留上述两个；其余已打包至 `archive/obsolete_launch_scripts_20260713.tar.gz`。

## Dual 选点逻辑（RSA）

配置见 `attack_toolkit/configs/attack_cfg.yaml`：

- `stage1_from_baseline: True` — L1 固定为 Blind 最优点
- `require_beat_baseline: True` — 仅当 dual loss < Blind 才采纳双点
- `second_light_mode: attack_adaptive` — RSA 走接触边采样

L2 规则（`utils_attack.sample_rsa_l2_from_straight_target`）：

1. 若 RSA 拉直 GT 接触到 ≥2 条边：L2 在**另一条接触边**上采样（通常来自 map_anns，不是 ETA 的 scene reference）
2. 否则：L2 在**拉直 GT 线**上采样

## 依赖数据

- 官方场景：`dataset/scenes_asymmetric/`（勿用 bootstrap 假标注）
- 验证集：`dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl`（100 samples）
- Map anns：`dataset/nuscenes_map_anns_val_asymmetric.json`
- Goal states：`dataset/goal_states_asymmetric_lanelet2/`（planning）

## 可视化

```bash
# 100-case BEV / cam / vis 画廊
PYTHONPATH=./ python figs/draw_rsa_l2_touch_full100_viz.py
# 输出：figs/cases_rsa_l2_touch_full/index.html

# Blind 未拉直、Dual 拉直成功的 case
PYTHONPATH=./ python figs/draw_blind_fail_dual_straight.py
# 输出：figs/cases_dual_straight_blind_fail/
```

## 归档说明

过时启动脚本已打包后从工作区删除：

- `archive/obsolete_launch_scripts_20260713.tar.gz`（含原 `run_maptr*.sh` / `run_eta_*` / `run_*patch*` / ablation / 旧 Dual 调试脚本等）
- 实验产物：`dataset/_archive_obsolete_exps/`

ETA / Patch / Mask2Map / MGMap **核心代码与规划器**仍保留；仅去掉其根目录 launch 入口。恢复启动脚本：

```bash
tar -xzf archive/obsolete_launch_scripts_20260713.tar.gz
```
