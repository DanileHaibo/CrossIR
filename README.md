<div align="center">

# CrossIR: Planning-Oriented Physical Attacks on Online HD Mapping via Two-Boundary Coordination

**CVPR 2027 Submission**

Anonymous Authors

[![Paper](https://img.shields.io/badge/Paper-PDF-red)]() [![Code](https://img.shields.io/badge/Code-GitHub-blue)](https://github.com/DanileHaibo/MultiAngleBlind)

</div>

## Abstract

Online HD map construction is critical to prediction and planning in autonomous driving. We find that single-position physical attacks can be limited by a **cross-boundary compensation effect**: after the target boundary is perturbed, another visible boundary may retain sufficient geometric cues for the model to recover the original road geometry. Moreover, optimizing a prescribed map deformation does not necessarily disrupt downstream planning.

Based on these observations, we propose **CrossIR**, a mechanism-guided physical attack framework supporting **road-straightening** and **early-turn** objectives. CrossIR combines planning-oriented adversarial losses with **two-boundary Bayesian optimization** to jointly optimize attack positions and their number across the target and compensation boundaries within a query budget. It further uses **near-infrared illumination** to reduce the conspicuousness of multi-source attacks.

Experiments on the nuScenes dataset across state-of-the-art online map construction models demonstrate downstream planning disruption. Compared with existing single-position blinding attack, CrossIR increases the unreachable-goal rate from **44% to 56%** and the unsafe-planned-trajectory rate from **27% to 34%**, indicating greater roadside collision risks. Real-world AV experiments further demonstrate successful attacks in all four trials.

## Overview

<table>
<tr>
<td width="50%">

**Two attack objectives**

- **RSA (Road Straightening Attack)** removes the predicted turn, and can make a side-road goal unreachable.
- **ETA (Early Turn Attack)** shifts the predicted turn closer to the ego vehicle, bringing the planned trajectory too close to the actual road boundary.

**Three boundary roles**

| Role | Function |
|---|---|
| **Target** | the boundary the attacker aims to alter |
| **Compensation** | retains cues of the *original* geometry → must be suppressed |
| **Guiding** | provides cues *supporting* the intended deformation → left intact |

</td>
<td width="50%">

**Pipeline**

```
multi-view images  ──► victim online map model ──► predicted map
                                                      │
                            planning-oriented loss ◄──┘
                        (RSA: goal connectivity
                         ETA: boundary displacement)
                                    │
                                    ▼
                    two-boundary Bayesian optimization
                    (source count · boundary assignment · position)
                                    │
                                    ▼
                    near-infrared rendering  (each BO query re-renders all sources)
```

</td>
</tr>
</table>

## News

- `[2026/12]` Code release: RSA / ETA attacks, Shared-GP search, planning evaluation and table builders.
- `[2026/12]` CrossIR submitted to **CVPR 2027**.

## Supported Features

- [x] **Road Straightening Attack (RSA)** with goal-connectivity loss
- [x] **Early Turn Attack (ETA)** with directional boundary displacement loss
- [x] **Two-boundary Bayesian optimization** (Shared-GP, `K_max ≤ 3`, 400 queries/frame)
- [x] **Single-position blinding baseline** (400 candidates, physics-ranked)
- [x] **Near-infrared lens-flare simulation** (additive disk with Gaussian blur)
- [x] **Hybrid A\* planning evaluation** (UGR / UPTR)
- [x] **Three victim models**: MapTR, MGMap, DAMap
- [x] **Asymmetric scene identification** (rule-based + VLM classifier)
- [x] LaTeX table builders for all paper tables
- [x] Optional GPU-accelerated flare rendering (numerically equivalent)

## Getting Started

### Requirements

- Linux + NVIDIA GPU (≥ 10 GB VRAM recommended)
- CUDA 11.x, Python 3.8, PyTorch 1.9.1

```bash
git clone https://github.com/DanileHaibo/MultiAngleBlind.git
cd MultiAngleBlind

conda create -n maptr python=3.8 -y
conda activate maptr

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html

pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm
pip install -r requirement.txt

# mmdetection3d + GeometricKernelAttention (MapTR ops)
cd mmdetection3d && python setup.py develop && cd ..
cd projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install
cd ../../../../../..
```

Full step-by-step instructions and troubleshooting: [`docs/install.md`](docs/install.md).

MGMap and DAMap environments are documented in
`external_models/MGMap/docs/install.md` and `external_models/DAMap/docs/install.md`.

## Preparation

### Data

This repository ships the **asymmetric** evaluation metadata used in the paper
(the 100-frame subset), so you do not need to re-run scene selection:

```
dataset/scenes_asymmetric/                    # 100 asymmetric scene annotations
dataset/nuscenes_map_anns_val_asymmetric.json
dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl
dataset/goal_states_asymmetric_lanelet2/      # planning goals
dataset/diverge_route_centerlines_asymmetric/
dataset/sample_tokens_asymmetric.txt
```

nuScenes itself is **not** included. Download [nuScenes v1.0-trainval](https://www.nuscenes.org/download)
plus the CAN-bus expansion, then place them as:

```
data/nuscenes/{maps,samples,sweeps,v1.0-trainval}
data/can_bus/
```

See [`docs/prepare_dataset.md`](docs/prepare_dataset.md) for the conversion script
(`tools/create_data.py`) and folder layout.

To regenerate the asymmetric subset from scratch (optional), see
[`dataset_processing/README.md`](dataset_processing/README.md). Note it calls the
OpenAI API for the VLM stage; using the shipped subset guarantees identical results.

### Checkpoints

Place the pretrained weights as follows (not tracked by git):

```
ckpts/maptr_tiny_r50_24e_bevpool.pth
ckpts/resnet50-19c8e357.pth
external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth
external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth
```

The MapTR checkpoint used for the reported numbers has SHA256
`77c14027f91dda5cd86a1a6eb3504806cfa9539576ba8dd700989c2956f740d2`;
`scripts/run_shared_gp_rsa_connectivity.sh` verifies this automatically.

DAMap additionally needs its asymmetric infos generated once:

```bash
python tools/prepare_damap_asymmetric_infos.py
```

## Reproducing the Main Results

All launcher scripts live in [`scripts/`](scripts) and `cd` to the repository root
themselves, so they can be invoked from anywhere.

### Full three-model pipeline

Runs Blind and CrossIR for both objectives on MapTR → MGMap → DAMap, including
Hybrid A\* planning, then emits the LaTeX tables.

```bash
conda activate maptr
DEVICE_ID=0 ./scripts/run_full_tables_pipeline.sh
```

> This is a long serial run (one GPU). Expect several days for all six
> model × objective combinations including planning.

### Step-by-step (MapTR only)

```bash
# 1) Blind RSA baseline — produces best_attack_locs.json needed by Stage 1
DEVICE_ID=0 ./scripts/run_rsa_blind_official_ds.sh

# 2) CrossIR RSA (Stage 1 anchored on the Blind optimum)
DEVICE_ID=0 ./scripts/run_dual_rsa_l2_touch_full.sh

# 3) CrossIR ETA
DEVICE_ID=0 ./scripts/run_dual_eta_ref_l2.sh
```

### CrossIR search with two-boundary Bayesian optimization

```bash
# RSA with ego-connectivity loss (paper setting, K_max=3, 400 queries)
DEVICE_ID=0 ./scripts/run_shared_gp_rsa_connectivity.sh

# Legacy Chamfer-based shared GP (both objectives)
DEVICE_ID=0 bash scripts/run_shared_gp_maptr.sh
```

### Script index

| Script | Purpose |
|---|---|
| `scripts/run_full_tables_pipeline.sh` | All three models, all tables |
| `scripts/run_rsa_blind_official_ds.sh` | MapTR Blind RSA baseline |
| `scripts/run_dual_rsa_l2_touch_full.sh` | MapTR CrossIR RSA |
| `scripts/run_dual_eta_ref_l2.sh` | MapTR CrossIR ETA |
| `scripts/run_shared_gp_rsa_connectivity.sh` | RSA with connectivity loss |
| `scripts/run_shared_gp_maptr.sh` | Shared-GP, both objectives |
| `scripts/run_damap_pipeline.sh` | DAMap full pipeline |
| `scripts/run_ablation_pipeline.sh` | Paper ablations |
| `scripts/run_boundary_role_f100_maptr.sh` | Boundary-role ablation (100 frames) |
| `scripts/run_r20_ablation_map_plan.sh` | Ablation replay + planning |
| `scripts/run_damap_multipoint.sh` | DAMap multi-point ablation |

Attack search parameters live in [`attack_toolkit/configs/attack_cfg.yaml`](attack_toolkit/configs/attack_cfg.yaml).
Results are written to `dataset/<model>/train_*` and are git-ignored.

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

> **Reproducibility of the CrossIR rows.** The shipped snapshot
> ([`docs/results/local_main_tables.json`](docs/results/local_main_tables.json)) contains
> completed artifacts for **MapTR (RSA, ETA)** and **MGMap (RSA)**. The remaining rows —
> **DAMap (RSA, ETA)** and **MGMap (ETA)** — are paper values whose result directories are
> not part of this repository; they are marked `NOT RUN` in the snapshot and require
> re-running `scripts/run_damap_pipeline.sh` / the MGMap ETA stage to regenerate.

### Ablation: maximum number of attack positions

400 queries per frame, `K_max` is an upper bound (the search may select fewer).

| K_max | RSA mAP ↓ | RSA UGR ↑ | ETA mAP ↓ | ETA UPTR ↑ |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 45.74 | 41% | 45.23 | 23% |
| 2 | 43.72 | 49% | 44.28 | **35%** |
| **3** | **42.57** | **56%** | **42.03** | 34% |
| 4† | 43.07 | 56% | 41.69 | 31% |

`K_max = 1,2,3` are reproducible from the shipped snapshot
([`docs/results/k_max_ablation_progress_20261115.csv`](docs/results/k_max_ablation_progress_20261115.csv),
all three `COMPLETE`). † `K_max = 4` is the paper value; the snapshot in this
repository stopped at 23/100 frames (`SEARCH_AND_PLANNING`), so re-running that row
requires the launcher below.

```bash
# Regenerate the K_max sweep (K = 1,2,4; K=3 is the shipped default)
python tools/run_k_ablation_queue.py
```

### Ablation: boundary assignments

| Objective | Perturbed boundaries | k̄ | UGR/UPTR ↑ | mAP ↓ |
|:---:|:---|:---:|:---:|:---:|
| **RSA** | $B_{tgt}+B_{cmp}$ | 1.9 | 50 | 38.16 |
| | $B_{tgt}+B_{g}$ | 2.0 | 46 | 38.35 |
| | $B_{tgt}+B_{tgt}$ | 1.9 | 49 | 39.08 |
| | **CrossIR** ($B_{tgt}\cup B_{cmp}$, K≤3) | 2.4 | **56** | 42.57 |
| **ETA** | $B_{tgt}+B_{cmp}$ | 2.0 | 29 | 42.04 |
| | $B_{tgt}+B_{g}$ | 2.0 | 31 | 42.92 |
| | $B_{tgt}+B_{tgt}$ | 2.0 | 30 | 43.14 |
| | **CrossIR** ($B_{tgt}\cup B_{cmp}$, K≤3) | 2.6 | **34** | 42.03 |

Rebuild tables with:

```bash
python tools/build_paper_tables.py        # -> logs/paper_tables_latest.tex
python tools/aggregate_rebuttal_ablation.py  # -> logs/rebuttal_edge_pair_ablation.{tex,md}
```

The boundary-assignment rows are produced by
`scripts/run_boundary_role_f100_maptr.sh` (attacks) followed by
`scripts/plan_boundary_role_f100.sh` (planning); the CrossIR row reuses the audited
Shared-GP numbers in [`docs/results/shared_gp_rsa_connectivity_20261114.json`](docs/results/shared_gp_rsa_connectivity_20261114.json)
(RSA) and [`docs/results/shared_gp_k3_q400_20261114.json`](docs/results/shared_gp_k3_q400_20261114.json) (ETA).
Note the RSA CrossIR row uses the connectivity loss while the pairwise rows use Chamfer,
so its mAP is not directly comparable. Result directories live under `dataset/` and are
git-ignored.

## Qualitative Results

Single-position blinding often preserves the original turn through the
cross-boundary compensation effect, while CrossIR removes it:

<table>
<tr>
<td align="center"><img src="figs/cases_dual_straight_blind_fail/montage_blind_fail_dual_straight.png" width="100%"></td>
</tr>
<tr>
<td align="center"><sub><b>Cases where Blind fails but CrossIR straightens the boundary.</b>
Sorted by the loss gap; green = ground truth.</sub></td>
</tr>
</table>

Full 100-frame BEV galleries can be regenerated:

```bash
PYTHONPATH=./ python figs/draw_rsa_l2_touch_full100_viz.py
# -> figs/cases_rsa_l2_touch_full/index.html

PYTHONPATH=./ python figs/draw_blind_fail_dual_straight.py
# -> figs/cases_dual_straight_blind_fail/
```

## Repository Structure

```
MultiAngleBlind/
├── scripts/                  # all launcher scripts (run_*.sh)
├── attack_toolkit/
│   ├── configs/              # attack_cfg.yaml — all search hyperparameters
│   └── src/
│       ├── planners/         # Hybrid A* planner, goal states
│       ├── search/           # shared_gp.py (two-boundary BO), rsa_connectivity
│       └── utils/            # flare rendering, losses, candidate sampling
├── mmdetection3d/            # mmdet3d fork
│   └── mmdet3d/apis/
│       ├── train_blind_attack.py             # single-position blinding
│       ├── train_invisible_dual_attack.py    # dual / multi-point
│       └── train_shared_gp_attack.py         # two-boundary BO evaluator
├── projects/mmdet3d_plugin/  # MapTR model + GKT ops
├── external_models/          # MGMap, DAMap, Mask2Map
├── dataset/                   # asymmetric metadata (tracked) + results (ignored)
├── dataset_processing/        # asymmetric scene identification
├── docs/                      # installation, reproduction, reports
├── figs/                      # qualitative figure generators
├── tools/                     # attack.py, table builders, data prep
└── tests/
```

## Attack Configuration

Key entries in [`attack_toolkit/configs/attack_cfg.yaml`](attack_toolkit/configs/attack_cfg.yaml):

```yaml
invisible_dual:
  total_locs: 400              # candidate positions per stage
  sample_interval: 0.5         # metres between candidates
  locs_height_num: 4           # discrete heights
  min_light_distance: 3.0      # minimum spacing between sources (m)
  edge_pair: ''                # '' = auto (RSA: bc, ETA: ab); ablation: bb, ab, bc
  multipoint_k_max: 2          # >2 enables multi-point extension
  stage1_from_baseline: True   # anchor L1 on the Blind optimum
  require_beat_baseline: True  # accept dual only if it strictly improves

shared_gp:
  enabled: False
  budget: 400                  # total model queries per frame
  initial: 36                  # initialization queries
  seed: 0
  rsa_loss: ego_connectivity_v1   # or legacy Chamfer
```

Rendering defaults (matching the paper): flare power `P = 3000`, emitter height
`z = −1.84 m`, maximum beam angle `40°`.

### Optional: GPU flare rendering

The lens-flare Gaussian blur is the dominant CPU cost during search
(up to 158 ms/call at large radii). A numerically equivalent GPU implementation
is included:

```bash
MAPTR_GPU_FLARE=1 DEVICE_ID=0 ./scripts/run_full_tables_pipeline.sh
```

It matches OpenCV to `max|Δ| ≈ 5e-6` in normalised image space and is ~50× faster
on the affected cameras. Disabled by default so existing results stay bit-for-bit
reproducible.

## Evaluation Protocol

| Metric | Definition |
|---|---|
| **UGR** ↑ | share of frames where the planner cannot reach ≥ 1 goal (RSA) |
| **UPTR** ↑ | share of frames where ≥ 1 planned trajectory collides with a GT boundary (ETA) |
| **mAP** ↓ | official Chamfer-distance mAP at {0.5, 1.0, 1.5} m |

Planning uses Hybrid A\* with a `0.5 m` collision threshold, the same goals and
planner settings across Clean / Blind / CrossIR.

## Physical Experiments

Hardware, IR emitter specifications, alignment procedure and the safety protocol
are documented in the paper's supplementary material. The test vehicle carries six
surround-view cameras without IR-cut filters; attacks use 808 nm emitters at
3–10 m range. No IR device, calibration file or raw recording is included in this
repository.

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

The asymmetric-scene vulnerability analysis this work builds on:

```bibtex
@inproceedings{lou2025asymmetry,
  title     = {Asymmetry Vulnerability and Physical Attacks on Online Map Construction for Autonomous Driving},
  author    = {Lou, Yang and Hu, Haibo and Song, Qun and Xu, Qian and Zhu, Yi and Tan, Rui and Lee, Wei-Bin and Wang, Jianping},
  booktitle = {Proceedings of the 2025 ACM SIGSAC Conference on Computer and Communications Security},
  pages     = {3251--3265},
  year      = {2025}
}
```

## Acknowledgements

Built on [MapTR](https://github.com/hustvl/MapTR), [MGMap](https://github.com/xiaoluoluo22/MGMap),
[DAMap](https://github.com/jpdong23/DAMap) and [mmdetection3d](https://github.com/open-mmlab/mmdetection3d).

## License

This project is released under the [MIT License](LICENSE).
