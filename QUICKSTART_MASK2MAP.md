# Mask2Map 攻击快速开始指南

## 已完成的工作

✅ Mask2Map 代码已下载到 `external_models/Mask2Map/`  
✅ 攻击脚本已创建 (`train_invisible_dual_attack_mask2map.py`)  
✅ 执行脚本已创建 (`run_eta_invisible_dual_mask2map.sh`, `run_rsa_invisible_dual_mask2map.sh`)  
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

### 2. 更新脚本中的权重路径

编辑 `run_eta_invisible_dual_mask2map.sh` 或 `run_rsa_invisible_dual_mask2map.sh`，修改 `checkpoint_file` 以匹配下载的文件名：

```bash
# 24 epoch 模型
checkpoint_file="./external_models/Mask2Map/ckpts/mask2map_phase2_24ep.pth"

# 或 110 epoch 模型
checkpoint_file="./external_models/Mask2Map/ckpts/mask2map_phase2_110ep.pth"
```

### 3. 运行攻击

```bash
# ETA损失攻击
bash run_eta_invisible_dual_mask2map.sh

# RSA损失攻击
bash run_rsa_invisible_dual_mask2map.sh
```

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
