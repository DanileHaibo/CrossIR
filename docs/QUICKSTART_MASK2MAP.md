# Mask2Map 攻击快速开始指南

> **状态说明**：Mask2Map 的攻击 API 已实现（`mmdetection3d/mmdet3d/apis/train_invisible_dual_attack_mask2map.py`、`train_blind_attack_mask2map.py`），`tools/attack.py` 会自动识别 Mask2Map 配置并分派。但本仓库**未提供** `run_*_mask2map.sh` 启动脚本，请用下文「手动运行」方式调用 `tools/attack.py`。Mask2Map 未包含在论文实验中，仅作扩展支持。

## 已完成的工作

✅ Mask2Map 代码已下载到 `external_models/Mask2Map/`  
✅ 攻击函数已实现 (`train_invisible_dual_attack_mask2map.py`)  
✅ 路径冲突处理已集成  
✅ 输出格式适配已完成  
✅ `.gitignore` 已更新  

## 下一步操作

### 1. 下载模型权重（必需）

下载 Phase 2 权重文件并保存到 `external_models/Mask2Map/ckpts/`：

**24 epoch 模型** (mAP 71.6):
```bash
# 下载链接: https://drive.google.com/file/d/1lEvVJvn5fLEd2qYNTnejvF_l4IdwXTt7/view?usp=sharing
# 保存为: external_models/Mask2Map/ckpts/mask2map_phase2_24ep.pth
```

**110 epoch 模型** (mAP 75.4):
```bash
# 下载链接: https://drive.google.com/file/d/1eX17lKbqkLqOkk18u7vPIQhDvuT5j81O/view?usp=sharing
# 保存为: external_models/Mask2Map/ckpts/mask2map_phase2_110ep.pth
```

### 2. 准备权重路径

下载后用实际文件名替换下文的 `CHECKPOINT`（24 epoch 用 `mask2map_phase2_24ep.pth`，110 epoch 用 `mask2map_phase2_110ep.pth`）：

```bash
CHECKPOINT=./external_models/Mask2Map/ckpts/mask2map_phase2_24ep.pth
```

### 3. 运行攻击

本仓库不含 Mask2Map 的封装脚本，直接调用 `tools/attack.py`。可选配置位于
`external_models/Mask2Map/projects/configs/mask2map/`：

```
M2M_nusc_r50_full_1Phase_12n12ep.py
M2M_nusc_r50_full_1Phase_55n55ep.py
M2M_nusc_r50_full_2Phase_12n12ep.py
M2M_nusc_r50_full_2Phase_55n55ep.py
```

`tools/attack.py` 通过配置路径中出现 `external_models/Mask2Map` 自动识别该模型并分派到
Mask2Map 专用攻击函数：

```bash
CHECKPOINT=./external_models/Mask2Map/ckpts/mask2map_phase2_24ep.pth
CONFIG=./external_models/Mask2Map/projects/configs/mask2map/M2M_nusc_r50_full_2Phase_12n12ep.py

# ETA 损失
python tools/attack.py "$CONFIG" "$CHECKPOINT" \
  --attack_config_file ./attack_toolkit/configs/attack_cfg.yaml \
  --attack-options attack.type=invisible_dual attack.loss=eta \
    attack.dataset=asymmetric attack.tag=mask2map_eta \
  --show-dir dataset/mask2map \
  --device-id 0 --eval chamfer
```

RSA 同样把 `attack.loss=eta` 换成 `attack.loss=rsa`。

> ⚠️ **注意**：仓库中的 Mask2Map 配置均为官方 nuScenes 设置，**没有** asymmetric
> 变体。若要在论文的 100 帧 asymmetric 协议下评估，需先参照 MapTR 的做法补一份
> asymmetric 配置（`ann_file`、`map_ann_file` 指向 `dataset/` 下对应文件）。

## 关键特性

1. **自动路径处理**: 检测到 Mask2Map 配置时，自动设置路径优先级
2. **数据集自动替换**: 自动使用 100 个样本的 asymmetric 数据集
3. **输出格式适配**: 自动处理 Mask2Map 的 `(prev_bev, bbox_list)` 输出格式
4. **错误处理**: 包含 CUDA 错误、TopK 错误等完整错误处理

## 输出格式说明

Mask2Map 的 `simple_test` 返回：
- `tuple`: `(prev_bev, bbox_list)`
- `bbox_list`: `[{'pts_bbox': {...}}]` - 字典列表，每个字典包含 `pts_bbox` 键

攻击脚本会自动提取 `pts_bbox` 并转换为标准格式。

## 注意事项

- 确保已安装所有依赖（mmdet, mmdet3d, mmcv等）
- 确保 nuScenes 数据集路径正确配置
- 权重文件必须与配置文件匹配（24ep 或 110ep）

## 参考文档

详细说明请参考: `README_MASK2MAP_ATTACK.md`
