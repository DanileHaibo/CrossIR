# AV2 导入问题修复说明

## 问题描述

Mask2Map 的 `datasets/__init__.py` 在顶层无条件导入了 `av2_map_dataset`，导致在只使用 nuScenes 数据集时出现 `ModuleNotFoundError: No module named 'av2'` 错误。

## 修复方案

修改了 `projects/mmdet3d_plugin/datasets/__init__.py`，使用 try-except 延迟导入 AV2 相关模块：

```python
# Lazy import for AV2 datasets to avoid requiring av2 package when only using nuScenes
try:
    from .av2_map_dataset import CustomAV2LocalMapDataset
    from .av2_offlinemap_dataset import CustomAV2OfflineLocalMapDataset
except ImportError:
    # av2 package not installed, skip AV2 dataset imports
    CustomAV2LocalMapDataset = None
    CustomAV2OfflineLocalMapDataset = None
```

## 效果

- ✅ 使用 nuScenes 数据集时不再需要安装 `av2` 包
- ✅ 如果安装了 `av2` 包，AV2 数据集功能仍然可用
- ✅ 不影响现有的 nuScenes 数据集功能

## 注意事项

如果将来需要使用 Argoverse2 数据集，需要安装 `av2` 包：

```bash
pip install av2
```
