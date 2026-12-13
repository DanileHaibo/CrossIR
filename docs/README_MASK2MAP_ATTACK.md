# Mask2Map 攻击集成说明

本文档说明如何将 Mask2Map 模型集成到攻击框架中，并运行攻击。

## 前提条件

1. **Mask2Map 代码已下载**
   - 代码已自动克隆到 `external_models/Mask2Map/`
   - 如果未下载，请运行：
     ```bash
     cd external_models
     git clone https://github.com/SehwanChoi0307/Mask2Map.git
     ```

2. **下载模型权重** (必需)
   - Phase 2 (24ep, mAP 71.6): [下载链接](https://drive.google.com/file/d/1lEvVJvn5fLEd2qYNTnejvF_l4IdwXTt7/view?usp=sharing)
   - Phase 2 (110ep, mAP 75.4): [下载链接](https://drive.google.com/file/d/1eX17lKbqkLqOkk18u7vPIQhDvuT5j81O/view?usp=sharing)
   
   将权重文件放置到 `external_models/Mask2Map/ckpts/` 目录下，并更新脚本中的 `checkpoint_file` 路径。

3. **数据集路径**
   - 攻击框架会自动将数据集路径替换为 100 个样本的 asymmetric 数据集
   - 无需手动修改 Mask2Map 配置文件

## 快速开始

> **注意**：本仓库未提供 Mask2Map 的 `run_*_mask2map.sh` 封装脚本，请直接调用 `tools/attack.py`。

```bash
# ETA 损失攻击
python -W ignore tools/attack.py \
    ./external_models/Mask2Map/projects/configs/mask2map/M2M_nusc_r50_full_2Phase_12n12ep.py \
    ./external_models/Mask2Map/ckpts/mask2map_phase2.pth \
    --attack_config_file ./attack_toolkit/configs/attack_cfg.yaml \
    --attack-options attack.type=invisible_dual attack.loss=eta \
      attack.dataset=asymmetric attack.tag=mask2map_eta \
    --show-dir dataset/mask2map \
    --device-id 0 --eval chamfer
```

RSA 把 `attack.loss=eta` 改为 `attack.loss=rsa`，`attack.tag` 改为 `mask2map_rsa`。

## 配置说明

### 攻击参数（`--attack-options`）

| 键 | 说明 |
|---|---|
| `attack.type` | 固定 `invisible_dual` |
| `attack.loss` | `eta` 或 `rsa` |
| `attack.dataset` | 数据集名，如 `asymmetric` |
| `attack.tag` | 输出目录后缀，建议区分模型与目标 |

GPU 由 `--device-id` 指定；`--eval-only` 可跳过搜索只做评估。

### Mask2Map 配置文件

根据模型版本选择配置：
- **24 epoch 模型** (mAP 71.6)：`M2M_nusc_r50_full_2Phase_12n12ep.py`
- **110 epoch 模型** (mAP 75.4)：`M2M_nusc_r50_full_2Phase_55n55ep.py`

把所选配置作为 `tools/attack.py` 的第一个位置参数传入。

## 工作原理

### 1. 路径冲突处理

Mask2Map 有自己的 MMDetection3D 版本，与主项目可能存在冲突。攻击框架会自动：
- 检测配置文件路径中的 `external_models/Mask2Map`
- 将 Mask2Map 的根目录添加到 `sys.path` 的最前面
- 动态导入 Mask2Map 的 `build_dataloader` 和 `custom_multi_gpu_test`

### 2. 输出格式适配

Mask2Map 的输出格式与 MapTR/MGMap 类似，可能返回：
- `tuple`: `(prev_bev, bbox_results)` - 正常情况
- `list` 或单个值 - 异常情况

攻击脚本会自动检测并处理这两种情况。

### 3. 数据集路径

攻击脚本会自动：
- 使用项目根目录的绝对路径查找 `dataset/scenes_asymmetric/`
- 支持 `eval_only` 模式，跳过攻击直接评估干净预测

## 输出结构

攻击结果保存在 `dataset/mask2map/train_invisible_dual_{loss}_asymmetric/` 目录下：

```
dataset/mask2map/train_invisible_dual_eta_asymmetric/
├── cams/                    # 对抗图像（6个摄像头拼接）
├── vis_seg/                 # 可视化结果
└── results/
    ├── map/
    │   ├── gt/              # 真实地图标注
    │   ├── clean/           # 干净预测结果
    │   └── attack/          # 攻击后预测结果
    └── planning/            # 规划结果（如果运行了规划）
        ├── gt/              # 真实轨迹
        ├── clean/           # 干净轨迹
        └── attack/          # 攻击后轨迹
```

## 故障排除

### 1. 模块导入错误

**问题**: `ModuleNotFoundError: No module named 'projects'`

**解决**: 确保 Mask2Map 的路径已正确添加到 `sys.path`。检查终端输出中是否有 `[Mask2Map] Added Mask2Map root to sys.path` 消息。

### 2. 数据集路径错误

**问题**: `FileNotFoundError: dataset/scenes_asymmetric/xxx.json`

**解决**: 
- 确保数据集文件存在于项目根目录的 `dataset/` 下
- 检查脚本是否正确设置了工作目录

### 3. 模型输出格式错误

**问题**: `ValueError: not enough values to unpack`

**解决**: 攻击脚本已包含自动检测和处理逻辑。如果仍出现错误，请检查 Mask2Map 的实际输出格式。

### 4. CUDA 错误

**问题**: `RuntimeError: CUDA error: an illegal memory access`

**解决**: 
- 检查模型权重是否与配置文件匹配
- 尝试降低批次大小或使用更小的模型
- 攻击脚本会自动跳过有问题的样本并继续执行

## 注意事项

1. **不要修改 Mask2Map 源代码**: 攻击框架已设计为不依赖修改 Mask2Map 源代码
2. **路径优先级**: Mask2Map 的路径会被添加到 `sys.path` 的最前面，确保优先使用 Mask2Map 的模块
3. **数据集限制**: 攻击默认使用 100 个样本的 asymmetric 数据集，会自动从完整验证集中过滤

## 参考

- [Mask2Map GitHub](https://github.com/SehwanChoi0307/Mask2Map)
- [Mask2Map Paper](https://arxiv.org/abs/2407.13517)
