# CrossIR on MGMap

Haibo Hu<sup>1</sup> &nbsp; Jinghuai Deng<sup>1</sup> &nbsp; Chen Tang<sup>1</sup> &nbsp; Yang Lou<sup>1</sup> &nbsp; Qian Xu<sup>1</sup> &nbsp; Jianping Wang<sup>1</sup>

<sup>1</sup>City University of Hong Kong

This is the MGMap branch of [CrossIR](../..). MGMap is a ResNet-50 camera-only
online map constructor, and the only victim model that needs a separate conda
environment.

## Abstract

Single-position physical attacks on online HD map construction can be limited by
the **cross-boundary compensation effect**: after the target boundary is
perturbed, another visible boundary retains enough geometric cues for the model
to recover the original road geometry. CrossIR interferes with both the target
and the compensation boundary, guided by planning-oriented losses and jointly
searched with two-boundary Bayesian optimization.

On MGMap, compared with single-position blinding, CrossIR raises the
unreachable-goal rate from **40% to 58%** and the unsafe-planned-trajectory rate
from **26% to 29%**.

## Overview

![overview](../../assets/overview.png)

## News

`[2026/12]` MGMap RSA campaign and planning evaluation released.

## Currently Supported Features

- [√] Road Straightening Attack (RSA) with goal-connectivity loss
- [√] Early Turn Attack (ETA) with directional displacement loss
- [√] Two-boundary Bayesian optimization (`K_max = 3`, 400 queries/frame)
- [√] Single-position blinding baseline
- [√] Hybrid A\* planning evaluation (UGR / UPTR)

## Getting Started

MGMap requires its own environment because its `mmdetection3d` fork differs
from the MapTR one:

```bash
conda create -n mgmap python=3.8 -y
conda activate mgmap

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.0
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm
```

Full steps: `external_models/MGMap/docs/install.md`.

## Preparation

```
external_models/MGMap/projects/configs/mgmap/mgmap_cam_r50_30e.py
external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth
```

The checkpoint is published by the MGMap authors:
<https://drive.google.com/file/d/19ocihsZFB8BFFDBgrH6P1ys7unR_xC0O/view>

Model settings: ResNet-50, camera-only, 30 epochs, BEV 200 × 100, queue length 1.

## Reproduce

`tools/attack.py` detects MGMap from the `external_models/MGMap` segment of the
config path and prepends the MGMap root and its `mmdetection3d` to `sys.path`:

```bash
conda activate mgmap

python -u tools/attack.py \
  external_models/MGMap/projects/configs/mgmap/mgmap_cam_r50_30e.py \
  external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options attack.type=blind attack.loss=rsa \
    attack.dataset=asymmetric attack.tag=official_ds \
  --show-dir dataset/mgmap --device-id 0 --eval chamfer
```

`attack.dataset=asymmetric` rewrites the config's `ann_file` and `map_ann_file`
to the 100-frame asymmetric subset under `dataset/`.

### Two-boundary Bayesian optimization

The RSA run in the paper used a dedicated campaign controller rather than
`tools/attack.py`, because the generic MGMap branch takes priority over the
Shared-GP evaluator:

```
tools/start_mgmap_rsa_campaign.py   # controller
tools/prepare_mgmap_rsa.py          # model + query charging adapter
tools/plan_mgmap_clean.py           # clean planning
```

> ⚠️ Those scripts carry working directories (`/root/MGMap-setup`,
> `/root/MultiAngleBlind`) from the machine that produced the numbers. Adjust the
> `WORK` / `MAIN` constants before running elsewhere.

Frame eligibility must come from MGMap's own clean prediction and clean planning;
reusing MapTR's clean reference is rejected by design.

## Results

RSA:

| Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 26 | 65.89 | 58.49 | 54.41 | 59.60 |
| Blind | 40 | 57.75 | 53.74 | 46.40 | 52.63 |
| **CrossIR** | **58** | 60.40 | 56.85 | 44.28 | 53.84 |

ETA:

| Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 13 | 65.89 | 58.49 | 54.41 | 59.60 |
| Blind | 26 | 67.20 | 58.12 | 51.05 | 58.79 |
| **CrossIR** | **29** | 64.06 | 55.91 | 45.25 | 55.07 |

The RSA panel keeps the full 100-frame denominator: 94 frames are attacked and 6
frames whose clean map has no reachable goal retain their clean prediction.
Details: `docs/mgmap_rsa_campaign.md`.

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
