# 修复 MGMap 环境中的 mmcv 兼容性问题

## 问题描述

运行 MGMap 测试时遇到错误：
```
ImportError: undefined symbol: _ZN2at4_ops6narrow4callERKNS_6TensorElll
```

**原因**：mmcv 版本与 PyTorch 版本不兼容。mmcv 是针对旧版本 PyTorch 编译的，无法与当前 PyTorch 版本正常工作。

## 解决方案

### 方案 1：重新安装兼容的 mmcv-full（推荐）

```bash
conda activate mgmap

# 检查当前版本
python -c "import torch; print('PyTorch:', torch.__version__); import mmcv; print('mmcv:', mmcv.__version__)"

# 卸载旧版本
pip uninstall mmcv mmcv-full -y

# 根据 PyTorch 版本安装对应的 mmcv-full
# 对于 PyTorch 2.0.x + CUDA 11.x
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html

# 对于 PyTorch 2.1.x + CUDA 11.x
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html

# 对于 PyTorch 2.2.x + CUDA 12.x
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.2/index.html

# 对于 PyTorch 2.4.x + CUDA 12.x
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.4/index.html
```

### 方案 2：降级 PyTorch（如果 mmcv 版本固定）

如果 MGMap 要求特定版本的 mmcv，可能需要降级 PyTorch：

```bash
conda activate mgmap
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

### 方案 3：创建符号链接（临时方案）

如果无法重新安装 mmcv，可以尝试创建符号链接：

```bash
conda activate mgmap
python -c "import torch; import os; lib_dir = os.path.dirname(torch.__file__) + '/lib'; print('Lib dir:', lib_dir)"
cd /home/hhb/miniconda3/envs/mgmap/lib/python3.8/site-packages/torch/lib
ln -sf libtorch_cuda.so libtorch_cuda_cu.so 2>/dev/null || echo "Already exists"
ln -sf libtorch_cuda.so libtorch_cuda_cpp.so 2>/dev/null || echo "Already exists"
```

## 验证修复

运行以下命令验证：

```bash
conda activate mgmap
python -c "import torch; from mmcv.ops import nms_match; print('Success! mmcv and PyTorch are compatible')"
```

## 查找正确的 mmcv 版本

访问 https://download.openmmlab.com/mmcv/dist/ 查看所有可用的 mmcv 版本。

选择与你的 PyTorch 和 CUDA 版本匹配的链接：
- `cu118` = CUDA 11.8
- `cu121` = CUDA 12.1
- `torch2.0` = PyTorch 2.0.x
- `torch2.1` = PyTorch 2.1.x
- `torch2.2` = PyTorch 2.2.x
- `torch2.4` = PyTorch 2.4.x

## 注意事项

1. 确保 PyTorch、CUDA 和 mmcv 版本匹配
2. 如果重新安装 mmcv，可能需要重新编译某些扩展
3. 建议在虚拟环境中操作，避免影响其他项目
