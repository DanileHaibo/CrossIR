# 不可见光双点攻击模块说明

## 概述

本模块实现了不可见光双点攻击（Invisible Dual-Point Attack），与现有的白盒攻击（patch）和黑盒攻击（blind）形成三个并行、互不影响的攻击模块。

## 核心特性

1. **不可见光模拟**：使用紫色光（RGB: 200, 0, 255）模拟不可见光（如红外/紫外）在RGB传感器上的响应
2. **双点协同攻击**：同时使用两个光源位置进行攻击，提高攻击效果和覆盖率
3. **完全独立**：与现有攻击模块互不影响，可并行使用

## 文件结构

### 新增文件

1. **工具函数模块**
   - `attack_toolkit/src/utils/utils_invisible_dual_attack.py`
   - 包含：
     - `generate_invisible_light_blind()`: 生成紫色光眩光效果
     - `calculate_dual_light_score()`: 计算双点光源协同评分
     - `generate_dual_light_combinations()`: 生成并排序双点光源组合

2. **主攻击函数**
   - `mmdetection3d/mmdet3d/apis/train_invisible_dual_attack.py`
   - 包含：
     - `single_gpu_attack_invisible_dual()`: 主攻击函数

3. **运行脚本**
   - `scripts/run_dual_rsa_l2_touch_full.sh`: RSA 双点攻击脚本
   - `scripts/run_dual_eta_ref_l2.sh`: ETA 双点攻击脚本

### 修改文件

1. **API注册**
   - `mmdetection3d/mmdet3d/apis/__init__.py`: 添加新函数导入

2. **主入口**
   - `tools/attack.py`: 添加新攻击类型分支

3. **配置文件**
   - `attack_toolkit/configs/attack_cfg.yaml`: 添加 `invisible_dual` 配置段

## 使用方法

### 1. 配置攻击参数

在 `attack_toolkit/configs/attack_cfg.yaml` 中配置：

```yaml
invisible_dual:
  total_locs: 400              # 候选位置总数
  sample_interval: 0.5        # 采样间隔（米）
  locs_height_num: 4          # 高度采样数量
  sample: True                 # 是否在位置周围采样
  samples_per_loc: 2           # 每个位置的采样数
  sample_range: 1.0           # 采样范围（米）
  
  # 双点攻击特定参数
  max_dual_combinations: 2000  # 最大组合数量
  min_light_distance: 2.0     # 两个光源最小距离（米）
  max_light_distance: 10.0    # 两个光源最大距离（米）
```

### 2. 运行攻击

#### RSA攻击（道路拉直）
```bash
bash scripts/run_dual_rsa_l2_touch_full.sh
```

#### ETA攻击（提前转弯）
```bash
bash scripts/run_dual_eta_ref_l2.sh
```

#### 手动运行
```bash
python tools/attack.py \
    ./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py \
    ./ckpts/maptr_tiny_r50_24e_bevpool.pth \
    --attack_config_file ./attack_toolkit/configs/attack_cfg.yaml \
    --attack-options "attack.type=invisible_dual attack.loss=rsa attack.dataset=asymmetric" \
    --show-dir dataset/maptr-bevpool \
    --device-id 0 \
    --eval chamfer
```

## 技术细节

### 紫色光生成

- **颜色值**: RGB(200, 0, 255) - 高红色和蓝色通道，无绿色通道
- **叠加方式**: 使用 `cv2.addWeighted()` 加法叠加（与白色眩光相同）
- **强度计算**: 基于距离的逆幂律衰减（power=1.5）

### 双点协同评分

评分函数考虑：
1. **个体评分**: 每个光源位置的独立可行性评分
2. **距离约束**: 两个光源应在合理距离范围内（2-10米）
3. **角度互补**: 从相机视角看，两个光源应形成互补角度（30-90度）

### 搜索策略

1. **阶段1**: 生成候选位置（沿边界采样 + 高度分层）
2. **阶段2**: 计算个体评分，选择top N个位置
3. **阶段3**: 生成所有有效双点组合
4. **阶段4**: 按协同评分排序，选择top M个组合
5. **阶段5**: 枚举测试，选择最优组合

## 与现有模块的对比

| 特性 | 白盒攻击 (patch) | 黑盒攻击 (blind) | 不可见光双点 (invisible_dual) |
|------|-----------------|-----------------|----------------------------|
| 攻击向量 | 对抗补丁 | 白色眩光 | 紫色光（双点） |
| 需要梯度 | 是 | 否 | 否 |
| 攻击点数 | 单点 | 单点 | 双点 |
| 隐蔽性 | 中等 | 低（可见） | 高（不可见） |
| 计算复杂度 | 高（优化） | 中（枚举） | 中高（组合枚举） |

## 输出结构

攻击结果保存在：
```
dataset/maptr-bevpool/train_invisible_dual_{loss}_{dataset}/
├── cams/                   # 攻击后的图像可视化
├── vis_seg/                # 地图结果可视化
└── results/
    ├── map/                # 地图评估指标
    │   ├── clean/          # 干净模型结果
    │   └── attack/         # 攻击后结果
    └── planning/           # 路径规划评估
```

## 注意事项

1. **计算时间**: 双点攻击需要测试更多组合，计算时间可能比单点攻击长2-5倍
2. **内存使用**: 组合数量较大时，注意内存使用
3. **参数调优**: 可根据实际情况调整 `max_dual_combinations` 和距离约束参数

## 扩展性

模块设计支持未来扩展：
- 多点攻击（3个或更多光源）
- 不同颜色的不可见光
- 更复杂的协同评分策略
- 自适应搜索策略
