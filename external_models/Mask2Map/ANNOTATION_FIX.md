# Mask2Map Annotation 字段修复说明

## 问题描述

Mask2Map 的 `CustomNuScenesOfflineLocalMapDataset` 在 `get_data_info` 方法中直接访问 `info["annotation"]`，但我们的 asymmetric 数据集文件中没有这个字段，导致 `KeyError: 'annotation'`。

## 修复方案

1. **在 `__init__` 中加载 map_ann_file**：
   - 加载 JSON 文件中的 `GTs` 数据
   - 创建 `sample_token` 到 annotation 的映射字典 `self.map_ann_dict`

2. **在 `get_data_info` 中处理缺失的 annotation**：
   - 首先检查 `info` 中是否有 `annotation` 或 `ann_info` 字段
   - 如果没有，从 `self.map_ann_dict` 中根据 `sample_token` 查找对应的 annotation
   - 将 map_ann_file 格式转换为期望的格式：
     - map_ann_file 格式: `{"GTs": [{"sample_token": "...", "vectors": [{"cls_name": "...", "pts": [...], ...}]}]}`
     - 期望格式: `{cls_name: [instance1, instance2, ...]}`，其中 instance 是点列表

## 修改的文件

- `external_models/Mask2Map/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py`

## 注意事项

- 如果 `map_ann_file` 不存在或加载失败，会创建空的 annotation dict
- 格式转换确保 `pts` 是点列表格式，可以被 `LineString` 使用
- 支持所有 map classes（divider, ped_crossing, boundary）
