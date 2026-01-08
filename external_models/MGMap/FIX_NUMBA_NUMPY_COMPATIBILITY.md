# 修复 MGMap 环境中的 numba/numpy 兼容性问题

## 问题描述

运行 MGMap 测试时遇到错误：
```
AttributeError: module 'numpy' has no attribute 'long'
```

**原因**：numba 0.48.0 与 numpy >= 1.24 不兼容。numpy 1.24+ 移除了 `np.long`，但 numba 0.48.0 仍在使用它。

## 解决方案

### 方案 1：升级 numba（推荐，已应用）

```bash
conda activate mgmap

# 升级 numba 到支持新版本 numpy 的版本
pip install "numba>=0.56.0" --force-reinstall

# numba 会自动安装兼容的 numpy 版本
```

**优点**：
- 支持更新的 numpy 版本
- 与其他依赖（如 nuscenes-devkit）兼容
- 性能更好，bug 更少

### 方案 2：降级 numpy（如果必须使用 numba 0.48.0）

```bash
conda activate mgmap

# 降级到 numpy < 1.20.0（numpy 1.20 移除了 np.long）
pip install "numpy<1.20.0" --force-reinstall

# 注意：这可能导致与其他包的兼容性问题
# nuscenes-devkit 需要 numpy >= 1.22.0
```

**缺点**：
- 与其他依赖不兼容（如 nuscenes-devkit）
- 可能遇到段错误

### 方案 3：使用兼容的版本组合

```bash
conda activate mgmap

# numpy 1.23 仍然包含 np.long
pip install "numpy==1.23.5" "numba==0.48.0" --force-reinstall
```

## 当前配置

已升级到：
- **numba >= 0.56.0**（自动安装兼容的 numpy）
- **numpy 1.24.4**（由 numba 自动安装）

## 验证修复

运行以下命令验证：

```bash
conda activate mgmap
python -c "import numpy; import numba; print('NumPy:', numpy.__version__); print('Numba:', numba.__version__); print('Compatibility check passed!')"

# 测试 MMDetection3D 导入
python -c "from mmdet3d.apis import single_gpu_test; print('MMDetection3D import successful!')"
```

## 版本兼容性参考

- **numba 0.48.0**: 兼容 numpy 1.15 - 1.23
- **numba 0.56.0+**: 兼容 numpy 1.22 - 1.27
- **numpy 1.20**: 移除了 `np.long` 的弃用警告
- **numpy 1.24**: 完全移除了 `np.long`

## 注意事项

1. 如果升级 numba，确保所有依赖都兼容
2. 如果降级 numpy，注意与其他包的兼容性
3. 建议使用方案 1（升级 numba），这是最稳定的解决方案
