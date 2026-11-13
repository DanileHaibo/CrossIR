#!/usr/bin/env bash
# Install the repository's Torch 1.9.1/MMCV 1.4 combination in isolation.
# Run in an isolated venv with system-site-packages, not in the base environment.
set -euo pipefail
export PATH="/root/maptr-env/bin:/usr/local/cuda-11.3/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-11.3
export TORCH_CUDA_ARCH_LIST='8.6+PTX'
export MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=4
export LD_PRELOAD="/usr/local/cuda-11.3/lib64/libcusparse.so.11${LD_PRELOAD:+:$LD_PRELOAD}"
python -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'
pip install --no-cache-dir ninja 'numpy==1.23.5' 'setuptools==59.5.0' 'Cython==0.29.37'
# MMCV 1.4 source references THC headers removed by Torch 1.11.
# Keep the supported pair instead of suppressing version checks.
pip install --no-cache-dir torch==1.9.1+cu111 torchvision==0.10.1+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install --no-cache-dir mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install --no-cache-dir numpy==1.23.5 mmdet==2.14.0 mmsegmentation==0.14.1 scipy==1.10.1 \
  scikit-learn==1.3.2 shapely==1.8.5 nuscenes-devkit==1.1.10 lyft_dataset_sdk \
  numba==0.57.1 pandas==1.5.3 matplotlib==3.5.2 timm==0.6.13 plyfile==0.9 \
  networkx==2.8.8 scikit-image==0.21.0 fairscale 'yapf==0.40.1' tensorboard trimesh
cd /root/MultiAngleBlind/mmdetection3d
python setup.py develop --no-deps
cd /root/MultiAngleBlind/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install
cd /root/MultiAngleBlind
python -c 'import torch, mmcv; from mmcv.ops import nms; import mmdet3d; x=torch.eye(3,device="cuda"); assert torch.equal(torch.inverse(x),x); print("COMPILED_ENV_READY",mmcv.__version__)'
pip freeze > logs/environment_freeze.txt
