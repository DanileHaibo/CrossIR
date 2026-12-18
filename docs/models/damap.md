# CrossIR on DAMap

Haibo Hu<sup>1</sup> &nbsp; Jinghuai Deng<sup>1</sup> &nbsp; Chen Tang<sup>1</sup> &nbsp; Yang Lou<sup>1</sup> &nbsp; Qian Xu<sup>1</sup> &nbsp; Jianping Wang<sup>1</sup>

<sup>1</sup>City University of Hong Kong

This is the DAMap branch of [CrossIR](../..). DAMap is MapTRv2-based and reuses
the same project builders and conda environment as MapTR.

## Abstract

Single-position physical attacks on online HD map construction can be limited by
the **cross-boundary compensation effect**: after the target boundary is
perturbed, another visible boundary retains enough geometric cues for the model
to recover the original road geometry. CrossIR interferes with both the target
and the compensation boundary, guided by planning-oriented losses and jointly
searched with two-boundary Bayesian optimization.

On DAMap, CrossIR reduces mAP from **54.18** (Blind) to **53.11** under RSA and
raises the unsafe-planned-trajectory rate from **25% to 32%** under ETA.

## Overview

![overview](../../assets/overview.png)

## News

`[2026/12]` DAMap pipeline and multi-point ablation released.

## Currently Supported Features

- [√] Road Straightening Attack (RSA)
- [√] Early Turn Attack (ETA)
- [√] Single-position blinding baseline
- [√] Multi-point ablation (k = 1..5)
- [√] Hybrid A\* planning evaluation (UGR / UPTR)

## Getting Started

DAMap shares the MapTR environment:

```bash
conda create -n maptr python=3.8 -y
conda activate maptr

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm
```

Full steps: `external_models/DAMap/docs/install.md`.

## Preparation

```
external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py
external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth
```

DAMap needs its own asymmetric infos file, generated once from the MapTR one:

```bash
python tools/prepare_damap_asymmetric_infos.py
# -> dataset/nuscenes_map_infos_temporal_val_asymmetric.pkl
```

This step is required: the DAMap config points at that file and cannot build the
dataset without it.

Model settings: MapTRv2-based ResNet-50 tiny variant, 24 epochs.

## Reproduce

```bash
# Blind + CrossIR for both objectives, plus planning
DEVICE_ID=0 ./scripts/run_damap_pipeline.sh

# Multi-point ablation (k = 1..5)
DEVICE_ID=0 ./scripts/run_damap_multipoint.sh
```

`tools/attack.py` recognises DAMap from the `external_models/DAMap` segment of
the config path and prepends the DAMap root and its `mmdetection3d` to
`sys.path` automatically.

## Results

RSA:

| Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 26 | 69.66 | 59.13 | 53.30 | 60.69 |
| Blind | 41 | 61.64 | 55.58 | 45.34 | 54.18 |
| **CrossIR** | **39** | 60.10 | 55.18 | 44.05 | 53.11 |

ETA:

| Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 14 | 69.66 | 59.13 | 53.30 | 60.69 |
| Blind | 25 | 65.58 | 56.41 | 48.55 | 56.85 |
| **CrossIR** | **32** | 64.22 | 51.45 | 45.01 | 53.56 |

Under RSA, DAMap's UGR is slightly below Blind (39 vs 41) while its mAP is lower
(53.11 vs 54.18). The paper discusses this as evidence that greater map
degradation does not imply greater planning disruption.

## Citation

```bibtex
@article{hu2026crossir,
  title   = {CrossIR: Planning-Oriented Physical Attacks on Online HD Mapping
             via Two-Boundary Coordination},
  author  = {Hu, Haibo and Deng, Jinghuai and Tang, Chen and Lou, Yang and Xu, Qian and Wang, Jianping},
  journal = {arXiv preprint},
  year    = {2026}
}
```
