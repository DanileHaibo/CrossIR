<div align="center">

# 🎉 CVPR 2027 | CrossIR: Planning-Oriented Physical Attacks on Online HD Mapping via Two-Boundary Coordination

Anonymous Authors

[![Paper](https://img.shields.io/badge/Paper-PDF-red)]() [![Code](https://img.shields.io/badge/Code-GitHub-blue)](https://github.com/DanileHaibo/CrossIR)

</div>

## Abstract

Online HD map construction is critical to prediction and planning in autonomous driving. We find that single-position physical attacks can be limited by a **cross-boundary compensation effect**: after the target boundary is perturbed, another visible boundary may retain sufficient geometric cues for the model to recover the original road geometry. Moreover, optimizing a prescribed map deformation does not necessarily disrupt downstream planning.

Based on these observations, we propose **CrossIR**, a mechanism-guided physical attack framework supporting **road-straightening** and **early-turn** objectives. CrossIR combines planning-oriented adversarial losses with **two-boundary Bayesian optimization** to jointly optimize attack positions and their number across the target and compensation boundaries within a query budget, and uses **near-infrared illumination** to reduce the conspicuousness of multi-source attacks.

On nuScenes, compared with single-position blinding, CrossIR increases the unreachable-goal rate from **44% to 56%** and the unsafe-planned-trajectory rate from **27% to 34%**. Real-world AV experiments succeed in all four trials.

## Overview

<div align="center">
<img src="assets/overview.png" width="95%">
</div>

Near-infrared sources perturb the target (red) and compensation (purple) boundaries while preserving guiding cues (teal). Predictions from simulated camera views are scored using goal connectivity for RSA and directional boundary displacement for ETA. These losses guide joint Bayesian optimization of source positions, counts, and boundary assignments.

## News

- `[2026/12]` Code release: RSA / ETA attacks, two-boundary Bayesian optimization, planning evaluation.

## Currently Supported Features

- [√] Road Straightening Attack (RSA) with goal-connectivity loss
- [√] Early Turn Attack (ETA) with directional displacement loss
- [√] Two-boundary Bayesian optimization (`K_max ≤ 3`, 400 queries/frame)
- [√] Single-position blinding baseline
- [√] Near-infrared lens-flare simulation
- [√] Hybrid A\* planning evaluation (UGR / UPTR)
- [√] Victim models: MapTR / MGMap / DAMap
- [√] Asymmetric scene identification
- [√] Physical-world AV testbed validation

## Getting Started

```bash
git clone https://github.com/DanileHaibo/CrossIR.git
cd CrossIR

conda create -n maptr python=3.8 -y
conda activate maptr

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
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

MGMap / DAMap environments: see `external_models/{MGMap,DAMap}/docs/install.md`. Full instructions: [`docs/install.md`](docs/install.md).

## Preparation

**Data.** The 100-frame asymmetric nuScenes subset used in the paper is included (`dataset/scenes_asymmetric/`, infos, map annotations, goal states). nuScenes itself is not shipped:

```
data/nuscenes/{maps,samples,sweeps,v1.0-trainval}
data/can_bus/
```

See [`docs/prepare_dataset.md`](docs/prepare_dataset.md).

**Checkpoints.**

```
ckpts/maptr_tiny_r50_24e_bevpool.pth
ckpts/resnet50-19c8e357.pth
external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth
external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth
```

DAMap needs its asymmetric infos generated once:

```bash
python tools/prepare_damap_asymmetric_infos.py
```

## Reproduce

All launchers are in [`scripts/`](scripts) and `cd` to the repository root themselves.

```bash
# MapTR: Blind baseline -> CrossIR RSA -> CrossIR ETA
DEVICE_ID=0 ./scripts/run_rsa_blind_official_ds.sh
DEVICE_ID=0 ./scripts/run_dual_rsa_l2_touch_full.sh
DEVICE_ID=0 ./scripts/run_dual_eta_ref_l2.sh

# CrossIR search with two-boundary Bayesian optimization
DEVICE_ID=0 ./scripts/run_shared_gp_rsa_connectivity.sh

# All three models, all tables
DEVICE_ID=0 ./scripts/run_full_tables_pipeline.sh
```

Search hyperparameters: [`attack_toolkit/configs/attack_cfg.yaml`](attack_toolkit/configs/attack_cfg.yaml).

Per-model setups — environment, checkpoint, preparation steps and commands:

| Model | Backbone | Epochs | Clean mAP | Environment | Guide |
|:---:|:---:|:---:|:---:|:---:|:---|
| MapTR | R50 | 24 | 47.10 | `maptr` | [docs/models/maptr.md](docs/models/maptr.md) |
| MGMap | R50 (camera-only) | 30 | 59.60 | `mgmap` | [docs/models/mgmap.md](docs/models/mgmap.md) |
| DAMap | R50 (MapTRv2) | 24 | 60.69 | `maptr` | [docs/models/damap.md](docs/models/damap.md) |

## Results

### RSA: goal reachability and map accuracy

| Model | Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **MapTR** | Clean | 27 | 54.18 | 38.17 | 48.95 | 47.10 |
| | Blind | 44 | 44.12 | 36.06 | 40.16 | 40.11 |
| | **CrossIR** | **56** | 49.22 | 35.98 | 42.52 | 42.57 |
| **MGMap** | Clean | 26 | 65.89 | 58.49 | 54.41 | 59.60 |
| | Blind | 40 | 57.75 | 53.74 | 46.40 | 52.63 |
| | **CrossIR** | **58** | 60.40 | 56.85 | 44.28 | 53.84 |
| **DAMap** | Clean | 26 | 69.66 | 59.13 | 53.30 | 60.69 |
| | Blind | 41 | 61.64 | 55.58 | 45.34 | 54.18 |
| | **CrossIR** | **39** | 60.10 | 55.18 | 44.05 | 53.11 |

### ETA: planned trajectory safety and map accuracy

| Model | Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **MapTR** | Clean | 10 | 54.18 | 38.17 | 48.95 | 47.10 |
| | Blind | 27 | 52.39 | 34.54 | 46.35 | 44.43 |
| | **CrossIR** | **34** | 50.30 | 32.36 | 43.44 | 42.03 |
| **MGMap** | Clean | 13 | 65.89 | 58.49 | 54.41 | 59.60 |
| | Blind | 26 | 67.20 | 58.12 | 51.05 | 58.79 |
| | **CrossIR** | **29** | 64.06 | 55.91 | 45.25 | 55.07 |
| **DAMap** | Clean | 14 | 69.66 | 59.13 | 53.30 | 60.69 |
| | Blind | 25 | 65.58 | 56.41 | 48.55 | 56.85 |
| | **CrossIR** | **32** | 64.22 | 51.45 | 45.01 | 53.56 |

### Ablation: maximum number of attack positions

400 queries per frame, `K_max` is an upper bound.

| K_max | RSA mAP ↓ | RSA UGR ↑ | ETA mAP ↓ | ETA UPTR ↑ |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 45.74 | 41% | 45.23 | 23% |
| 2 | 43.72 | 49% | 44.28 | **35%** |
| **3** | **42.57** | **56%** | **42.03** | 34% |
| 4 | 43.07 | 56% | 41.69 | 31% |

### Ablation: boundary assignments

| Objective | Perturbed boundaries | k̄ | UGR/UPTR ↑ | mAP ↓ |
|:---:|:---|:---:|:---:|:---:|
| **RSA** | $B_{tgt}+B_{cmp}$ | 1.9 | 50 | 38.16 |
| | $B_{tgt}+B_{g}$ | 2.0 | 46 | 38.35 |
| | $B_{tgt}+B_{tgt}$ | 1.9 | 49 | 39.08 |
| | **Ours** ($B_{tgt}\cup B_{cmp}$, K≤3) | 2.4 | **56** | 42.57 |
| **ETA** | $B_{tgt}+B_{cmp}$ | 2.0 | 29 | 42.04 |
| | $B_{tgt}+B_{g}$ | 2.0 | 31 | 42.92 |
| | $B_{tgt}+B_{tgt}$ | 2.0 | 30 | 43.14 |
| | **Ours** ($B_{tgt}\cup B_{cmp}$, K≤3) | 2.6 | **34** | 42.03 |

## Citation

```bibtex
@inproceedings{crossir2027,
  title     = {CrossIR: Planning-Oriented Physical Attacks on Online HD Mapping
               via Two-Boundary Coordination},
  author    = {Anonymous},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2027}
}
```

## Acknowledgement

Built on [MapTR](https://github.com/hustvl/MapTR), [MGMap](https://github.com/xiaolul2/MGMap), DAMap and [mmdetection3d](https://github.com/open-mmlab/mmdetection3d).

## License

[MIT License](LICENSE)
