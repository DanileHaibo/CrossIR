# MultiAngleBlind

双点红外攻击（Blind / Invisible Dual）评估框架，面向 MapTR / MGMap / DAMap 在线高精地图构建。

## Shared-GP 新实验与跨模型交接

新 Shared-GP 的统一设定、模型适配、clean 引用、运行入口和结果验收见[跨模型复现实验交接](docs/shared_gp_cross_model_reproduction.md)。RSA 使用 `ego_connectivity_v1`，ETA 保留原向外偏移 loss；当前新 evaluator/campaign 以 MapTR 为接入基线，MGMap/DAMap 仍需适配验收，不能只换模型配置运行。

下方三模型 Blind/Dual 主表是旧实验入口，不代表所有模型已接入新 Shared-GP。损失定义见[说明](docs/twinir_attack_losses.md)，MapTR 新 RSA 的门控/campaign 用法见[交接文档](docs/shared_gp_cross_model_reproduction.md#c-maptr-新-rsa使用-campaign不孤立运行门控脚本)。

## 环境准备

- Linux + NVIDIA GPU（建议 ≥10 GB 显存）
- CUDA 11.x、Python 3.8、PyTorch 1.9.1
- MapTR / DAMap 使用 conda 环境 `maptr`；MGMap 使用 `mgmap`

```bash
conda create -n maptr python=3.8 -y
conda activate maptr

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 \
  torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm
pip install -r requirement.txt

cd mmdetection3d && python setup.py develop && cd ..
cd projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install
cd ../../../../../..
```

MGMap 安装见 `external_models/MGMap/docs/install.md`；DAMap 见 `external_models/DAMap/docs/install.md`。

### 数据与权重（需自行放置，不入库）

```text
data/nuscenes/          # nuScenes v1.0-trainval + maps
ckpts/maptr_tiny_r50_24e_bevpool.pth
external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth
external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth
```

仓库已包含 asymmetric 主实验元数据（`dataset/scenes_asymmetric/`、infos、map anns、goal states 等）。首次跑 DAMap 前生成其 infos：

```bash
conda activate maptr
python tools/prepare_damap_asymmetric_infos.py
```

## 启动主实验

一键跑满三模型 × Blind/Dual × RSA/ETA（含 Hybrid A* 规划）：

```bash
conda activate maptr
DEVICE_ID=0 ./run_full_tables_pipeline.sh
```

仅复现 MapTR RSA 主线：

```bash
conda activate maptr
DEVICE_ID=0 ./run_rsa_blind_official_ds.sh
DEVICE_ID=0 ./run_dual_rsa_l2_touch_full.sh   # 依赖上一步 Blind 结果
```

常用入口：

| 脚本 | 说明 |
|---|---|
| `run_full_tables_pipeline.sh` | 三模型完整主表 |
| `run_rsa_blind_official_ds.sh` | MapTR Blind RSA |
| `run_dual_rsa_l2_touch_full.sh` | MapTR Invisible Dual RSA |
| `run_dual_eta_ref_l2.sh` | MapTR Invisible Dual ETA |
| `run_damap_pipeline.sh` | DAMap 主实验 |

攻击配置：`attack_toolkit/configs/attack_cfg.yaml`。结果默认写到 `dataset/<model>/train_*`（已 gitignore）。
