# Mask2Map 权重下载说明

## 模型权重下载

Mask2Map 使用两阶段训练，需要下载 Phase 2 的权重用于推理。

### 24 epoch 模型 (mAP 71.6)

**Phase 1 权重** (可选，用于继续训练):
- [下载链接](https://drive.google.com/file/d/1ntFC0yQmWmr1k9zKWfj4ii2Ty-bDH8js/view?usp=sharing)

**Phase 2 权重** (必需，用于推理):
- [下载链接](https://drive.google.com/file/d/1lEvVJvn5fLEd2qYNTnejvF_l4IdwXTt7/view?usp=sharing)
- 保存为: `external_models/Mask2Map/ckpts/mask2map_phase2_24ep.pth`

### 110 epoch 模型 (mAP 75.4)

**Phase 1 权重** (可选，用于继续训练):
- [下载链接](https://drive.google.com/file/d/1nuFMOmH8UqHW3FlreX19Uf8Il2ldKV-E/view?usp=sharing)

**Phase 2 权重** (必需，用于推理):
- [下载链接](https://drive.google.com/file/d/1eX17lKbqkLqOkk18u7vPIQhDvuT5j81O/view?usp=sharing)
- 保存为: `external_models/Mask2Map/ckpts/mask2map_phase2_110ep.pth`

## 使用方法

1. 下载 Phase 2 权重文件
2. 将权重文件保存到 `external_models/Mask2Map/ckpts/` 目录
3. 更新执行脚本中的 `checkpoint_file` 路径以匹配下载的文件名

## 配置文件选择

- **24 epoch 模型**: 使用 `M2M_nusc_r50_full_2Phase_12n12ep.py`
- **110 epoch 模型**: 使用 `M2M_nusc_r50_full_2Phase_55n55ep.py`
