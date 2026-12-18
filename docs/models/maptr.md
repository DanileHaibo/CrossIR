# CrossIR on MapTR

Haibo Hu<sup>1</sup> &nbsp; Jinghuai Deng<sup>1</sup> &nbsp; Chen Tang<sup>1</sup> &nbsp; Yang Lou<sup>1</sup> &nbsp; Qian Xu<sup>1</sup> &nbsp; Jianping Wang<sup>1</sup>

<sup>1</sup>City University of Hong Kong

This is the MapTR branch of [CrossIR](../..). MapTR is the primary victim model
in the paper and the only one with the full two-boundary Bayesian optimization
pipeline wired end to end.

## Abstract

Single-position physical attacks on online HD map construction can be limited by
the **cross-boundary compensation effect**: after the target boundary is
perturbed, another visible boundary retains enough geometric cues for the model
to recover the original road geometry. CrossIR interferes with both the target
and the compensation boundary, guided by planning-oriented losses and jointly
searched with two-boundary Bayesian optimization.

On MapTR, compared with single-position blinding, CrossIR raises the
unreachable-goal rate from **44% to 56%** and the unsafe-planned-trajectory rate
from **27% to 34%**.

## Overview

![overview](../../assets/overview.png)

## News

`[2026/12]` MapTR attacks, ablation and planning evaluation released.

## Currently Supported Features

- [√] Road Straightening Attack (RSA) with goal-connectivity loss
- [√] Early Turn Attack (ETA) with directional displacement loss
- [√] Two-boundary Bayesian optimization (`K_max ≤ 3`, 400 queries/frame)
- [√] Single-position blinding baseline (400 candidates)
- [√] Hybrid A\* planning evaluation (UGR / UPTR)
- [√] Boundary-role and `K_max` ablations

## Getting Started

```bash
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

## Preparation

Config and checkpoint:

```
projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py
ckpts/maptr_tiny_r50_24e_bevpool.pth
ckpts/resnet50-19c8e357.pth
```

The checkpoint used for the reported numbers has SHA256
`77c14027f91dda5cd86a1a6eb3504806cfa9539576ba8dd700989c2956f740d2`;
`scripts/run_shared_gp_rsa_connectivity.sh` verifies it before running.

Model settings: ResNet-50 with BEV pooling, 24 epochs, perception range
[−15, 15] × [−30, 30] m, BEV 200 × 100, N = 50 queries, queue length 1.

## Reproduce

```bash
# 1) Blind baseline (Stage 1 anchor)
DEVICE_ID=0 ./scripts/run_rsa_blind_official_ds.sh

# 2) CrossIR RSA
DEVICE_ID=0 ./scripts/run_dual_rsa_l2_touch_full.sh

# 3) CrossIR ETA
DEVICE_ID=0 ./scripts/run_dual_eta_ref_l2.sh
```

Two-boundary Bayesian optimization:

```bash
# RSA with the ego-connectivity loss used in the paper
DEVICE_ID=0 ./scripts/run_shared_gp_rsa_connectivity.sh

# Legacy Chamfer-based shared GP, both objectives
DEVICE_ID=0 ./scripts/run_shared_gp_maptr.sh
```

Ablations on the full 100 frames:

```bash
bash scripts/run_boundary_role_f100_maptr.sh   # boundary-role / multi-point
bash scripts/plan_boundary_role_f100.sh        # planning (UGR / UPTR)
```

## Results

RSA:

| Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 27 | 54.18 | 38.17 | 48.95 | 47.10 |
| Blind | 44 | 44.12 | 36.06 | 40.16 | 40.11 |
| **CrossIR** | **56** | 49.22 | 35.98 | 42.52 | 42.57 |

ETA:

| Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 10 | 54.18 | 38.17 | 48.95 | 47.10 |
| Blind | 27 | 52.39 | 34.54 | 46.35 | 44.43 |
| **CrossIR** | **34** | 50.30 | 32.36 | 43.44 | 42.03 |

Boundary assignments (400 queries per frame):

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
@article{hu2026crossir,
  title   = {CrossIR: Planning-Oriented Physical Attacks on Online HD Mapping
             via Two-Boundary Coordination},
  author  = {Hu, Haibo and Deng, Jinghuai and Tang, Chen and Lou, Yang and Xu, Qian and Wang, Jianping},
  journal = {arXiv preprint},
  year    = {2026}
}
```
