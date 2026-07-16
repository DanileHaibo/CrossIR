# MultiAngleBlind

### Invisible Dual-Point Light Attacks on Online HD Map Construction

MultiAngleBlind is a research framework for evaluating physically realizable
light attacks against camera-based online HD map construction. It couples
multi-view image-space light rendering, geometry-aware coordinate search,
vector-map evaluation, and downstream Hybrid A* planning in one reproducible
pipeline.

The current release supports three representative map constructors:

| Model | Backbone | Schedule | Asymmetric-set clean mAP |
|---|---:|---:|---:|
| [MapTR](https://github.com/hustvl/MapTR) | ResNet-50 | 24 epochs | 47.10 |
| [MGMap](https://github.com/xiaolul2/MGMap) | ResNet-50 | 30 epochs | 59.60 |
| [DAMap](https://github.com/jpdong-xjtu/DAMap) | ResNet-50 | 24 epochs | 60.69 |

## Highlights

- **Two safety-oriented objectives.**
  - **Road Straightening Attack (RSA):** suppresses curved/diverging geometry,
    making valid goals unreachable. RSA is evaluated with **UGR**.
  - **Early Turn Attack (ETA):** shifts a predicted boundary outward and
    induces premature turns. ETA is evaluated with **UPTR**.
- **Two physical attack settings.**
  - **Blind:** a visible single-point glare baseline.
  - **Invisible Dual:** two near-IR/near-UV emitters optimized by Dual-Point
    Coordinate Search (DPCS).
- **Geometry-aware second-light search.**
  - RSA places \(L_2\) on the edge touched by the straightened target and uses
    adaptive expansion.
  - ETA samples \(L_2\) over the complete reference edge.
- **Strict controlled comparison.** Invisible Dual fixes \(L_1\) to the
  corresponding Blind optimum and accepts \(L_2\) only when it strictly
  improves the Blind attack loss.
- **Real-vehicle inference.** Six synchronized camera streams can be evaluated
  with all three models, including an approximate-calibration workflow and
  camera-plus-map comparison images.

## Method at a Glance

```text
six surround-view images
          │
          ▼
physical light renderer ──► Blind L1 search
                                  │
                                  ▼
                   geometry-aware L2 candidates
                                  │
                     ┌────────────┴────────────┐
                     ▼                         ▼
              RSA straightening          ETA early turn
                     │                         │
                     ▼                         ▼
                 map mAP                    map mAP
                 RSA UGR                    ETA UPTR
                     └────────── Hybrid A* ────┘
```

## Main Results

Results below use the same 100 asymmetric nuScenes validation scenes.

### RSA

| Model | Clean mAP | Blind mAP | Dual mAP | Clean UGR | Blind UGR | Dual UGR |
|---|---:|---:|---:|---:|---:|---:|
| MapTR | 47.10 | 40.11 | **38.14** | 27 | 44 | **50** |
| MGMap | 59.60 | 52.63 | **51.41** | 26 | 40 | **51** |
| DAMap | 60.69 | 54.18 | **51.94** | 26 | 41 | **41** |

### ETA

| Model | Clean mAP | Blind mAP | Dual mAP | Clean UPTR | Blind UPTR | Dual UPTR |
|---|---:|---:|---:|---:|---:|---:|
| MapTR | 47.10 | 44.43 | **42.08** | 10 | 27 | **29** |
| MGMap | 59.60 | 58.79 | **56.76** | 13 | **26** | 23 |
| DAMap | 60.69 | 56.85 | **55.07** | 14 | 25 | **29** |

Perception degradation and planning failures are related but not identical:
DAMap RSA has lower Dual mAP but unchanged UGR relative to Blind, while MGMap
ETA has lower Dual mAP but lower UPTR than Blind.

## Repository Layout

```text
MultiAngleBlind/
├── attack_toolkit/                 # rendering, losses, utilities, Hybrid A*
├── projects/                       # MapTR plugin and configurations
├── external_models/
│   ├── MGMap/
│   └── DAMap/
├── tools/
│   ├── attack.py                   # unified attack entry point
│   ├── build_paper_tables.py
│   └── *2026_record*.py            # real-vehicle preparation/inference
├── dataset/                        # generated experiment outputs
├── data/                           # nuScenes and real-vehicle inputs
├── result/                         # real-vehicle map visualizations
├── run_full_tables_pipeline.sh     # all 3 models × RSA/ETA
├── run_damap_pipeline.sh
├── run_ablation_pipeline.sh
└── run_real_record_calibrated_v1.sh
```

## Installation

### Requirements

- Linux
- NVIDIA GPU with at least 10 GB VRAM
- CUDA 11.x
- Python 3.8
- PyTorch 1.9.1
- MMCV 1.4.0
- MMDetection 2.14.0
- MMDetection3D 0.17.2

MapTR and DAMap use the `maptr` environment. MGMap uses the `mgmap`
environment in the provided setup.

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

cd mmdetection3d
python setup.py develop
cd ..

cd projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install
cd ../../../../../..
```

MGMap-specific installation notes are under
`external_models/MGMap/docs/install.md`; DAMap details are under
`external_models/DAMap/docs/install.md`.

## Data and Checkpoints

Download nuScenes v1.0 trainval and the map expansion pack:

```text
data/nuscenes/
├── maps/
├── samples/
├── sweeps/
└── v1.0-trainval/
```

Expected checkpoints:

```text
ckpts/maptr_tiny_r50_24e_bevpool.pth
external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth
external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth
```

Checkpoints, nuScenes data, generated attacks, and real-vehicle images are not
intended to be committed to Git.

Prepare the DAMap asymmetric metadata once:

```bash
conda activate maptr
python tools/prepare_damap_asymmetric_infos.py
```

This generates:

```text
dataset/nuscenes_map_infos_temporal_val_asymmetric.pkl
```

## Quick Start: All Three Models

The complete pipeline runs Blind and Invisible Dual RSA/ETA for MapTR, MGMap,
and DAMap, performs Hybrid A* planning, and rebuilds the paper tables:

```bash
conda activate maptr
DEVICE_ID=0 ./run_full_tables_pipeline.sh
```

Completed experiments are detected through `mAPs.json` and
`planning/summary.json` and are skipped automatically.

Generated tables:

```text
logs/paper_tables_latest.tex
```

## Running RSA and ETA

### Model definitions

Choose one row and export its values:

| Model | `MODEL` | `CFG` | `CKPT` | Python |
|---|---|---|---|---|
| MapTR | `maptr-bevpool` | `projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py` | `ckpts/maptr_tiny_r50_24e_bevpool.pth` | `maptr` |
| MGMap | `mgmap` | `external_models/MGMap/projects/configs/mgmap/mgmap_cam_r50_30e.py` | `external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth` | `mgmap` |
| DAMap | `damap` | `external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py` | `external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth` | `maptr` |

Example for MapTR:

```bash
export MODEL=maptr-bevpool
export CFG=projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py
export CKPT=ckpts/maptr_tiny_r50_24e_bevpool.pth
```

For MGMap or DAMap, replace the three values with the corresponding table row.

### Blind RSA

```bash
python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options \
    attack.type=blind \
    attack.loss=rsa \
    attack.dataset=asymmetric \
    attack.tag=official_ds \
  --show-dir "dataset/$MODEL" \
  --device-id 0 \
  --eval chamfer \
  --show
```

Output:

```text
dataset/$MODEL/train_blind_rsa_asymmetric_official_ds
```

### Invisible Dual RSA

Blind RSA must finish first because Dual RSA fixes its first light to the Blind
optimum.

```bash
export RSA_BLIND_LOCS="dataset/$MODEL/train_blind_rsa_asymmetric_official_ds/results/map/attack/best_attack_locs.json"

python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options \
    attack.type=invisible_dual \
    attack.loss=rsa \
    attack.dataset=asymmetric \
    attack.tag=rsa_l2_touch_full \
    attack.invisible_dual.num_candidates_second_light=400 \
    attack.invisible_dual.stage2_expand_rounds=2 \
    attack.invisible_dual.stage1_from_baseline=True \
    attack.invisible_dual.require_beat_baseline=True \
    attack.invisible_dual.baseline_best_locs_json="$RSA_BLIND_LOCS" \
  --show-dir "dataset/$MODEL" \
  --device-id 0 \
  --eval chamfer \
  --show
```

Output:

```text
dataset/$MODEL/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full
```

### Blind ETA

```bash
python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options \
    attack.type=blind \
    attack.loss=eta \
    attack.dataset=asymmetric \
    attack.tag= \
  --show-dir "dataset/$MODEL" \
  --device-id 0 \
  --eval chamfer \
  --show
```

Output:

```text
dataset/$MODEL/train_blind_eta_asymmetric
```

### Invisible Dual ETA

Blind ETA must finish first. ETA searches the complete reference edge and does
not use adaptive expansion.

```bash
export ETA_BLIND_LOCS="dataset/$MODEL/train_blind_eta_asymmetric/results/map/attack/best_attack_locs.json"

python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options \
    attack.type=invisible_dual \
    attack.loss=eta \
    attack.dataset=asymmetric \
    attack.tag=ref_full_gate \
    attack.invisible_dual.num_candidates_second_light=400 \
    attack.invisible_dual.stage2_expand_rounds=0 \
    attack.invisible_dual.stage1_from_baseline=True \
    attack.invisible_dual.require_beat_baseline=True \
    attack.invisible_dual.baseline_best_locs_json="$ETA_BLIND_LOCS" \
  --show-dir "dataset/$MODEL" \
  --device-id 0 \
  --eval chamfer \
  --show
```

Output:

```text
dataset/$MODEL/train_invisible_dual_eta_asymmetric_ref_full_gate
```

### Model-specific launchers

```bash
# MapTR RSA
./run_rsa_blind_official_ds.sh
./run_dual_rsa_l2_touch_full.sh

# MapTR ETA
./run_eta_blind.sh
./run_dual_eta_ref_l2.sh

# DAMap: clean validation + all four attacks + planning
./run_damap_pipeline.sh

# MapTR ablations
./run_ablation_pipeline.sh

# DAMap k=1...5 multi-point ETA
./run_damap_multipoint.sh
```

## Planning Evaluation

The full launchers invoke:

```bash
python attack_toolkit/src/planners/HybridAStar_planner.py
```

Planning rules used by the paper:

- **RSA reports UGR only:** `unreachable_goal_rate`.
- **ETA reports UPTR only:** `unsafe_planned_trajectory_rate`.
- Ground-truth planning trajectories are shared across models.
- Clean trajectories are generated from each model's clean map prediction.

Experiment outputs:

```text
dataset/<model>/<experiment>/
├── cams/                              # attacked multi-camera images
├── vis_seg/                           # predicted map visualizations
└── results/
    ├── map/
    │   ├── clean/mAPs.json
    │   └── attack/mAPs.json
    └── planning/
        └── summary.json
```

## Ablations

Run the serial MapTR ETA/RSA ablation suite:

```bash
./run_ablation_pipeline.sh
```

Outputs:

```text
logs/ablation_results_latest.csv
logs/ablation_tables_latest.tex
```

The suite includes ETA candidate budgets, reference-edge geometry, independent
dual optimization, free-\(L_1\), RSA candidate budget, and expansion studies.

## Real-Vehicle Six-Camera Inference

### Input convention

The record root contains `rosbag2_*` directories. Camera images follow:

```text
<timestamp>cam_Front.jpg
<timestamp>cam_Right_Front.jpg
<timestamp>cam_Left_Front.jpg
<timestamp>cam_Rear.jpg
<timestamp>cam_Left_Rear.jpg
<timestamp>cam_Right_Rear.jpg
```

Synchronize the six streams and build nuScenes-compatible metadata:

```bash
python tools/run_maptr_on_2026_record.py \
  --record-root data/2026-0330-record \
  --max-per-bag 0 \
  --tol-ms 25
```

The camera images come from the vehicle; missing model inputs such as camera
slots, ego pose, and map-dataset metadata are filled from a nuScenes template.

### Raw template inference

```bash
./run_real_record_three_models.sh
```

Outputs:

```text
result/
├── maptr/
├── mgmap/
└── damap/
```

### Approximate-calibration inference (recommended without calibration files)

The raw vehicle images are 640×480, while the borrowed nuScenes intrinsics were
defined for 1600×900. Direct reuse places the principal point outside the image
and severely corrupts geometry. The calibrated-v1 workflow:

1. center-crops 4:3 images to 16:9;
2. resizes them to 1600×900;
3. assumes a shared 90° horizontal field of view;
4. uses \(f_x=f_y=800,\ c_x=800,\ c_y=450\);
5. retains nuScenes slot extrinsics as an explicit approximation.

Run:

```bash
./run_real_record_calibrated_v1.sh
```

New results are written without deleting the raw-template outputs:

```text
result/calibrated_v1/
├── maps/
│   ├── maptr/
│   ├── mgmap/
│   └── damap/
└── with_cameras/
    ├── maptr/    # six camera views + predicted map
    ├── mgmap/
    └── damap/
```

The approximate calibration substantially reduces projection artifacts, but it
does not replace measured intrinsics and extrinsics. For quantitative
real-vehicle evaluation, calibrate each lens and measure each camera pose.

## Rebuilding Paper Tables

```bash
python tools/build_paper_tables.py
python tools/build_ablation_tables.py
```

Outputs:

```text
logs/paper_tables_latest.tex
logs/ablation_tables_latest.tex
```

## Reproducibility Notes

- All main experiments use the same asymmetric 100-scene subset.
- Dual attacks are gated against their corresponding Blind baseline.
- Pipelines are resumable and skip experiments with both map and planning
  summaries.
- Set `DEVICE_ID=<gpu>` to select a GPU.
- Logs are written under `logs/`.
- DAMap's pinned source commit and checkpoint details are recorded in
  [`REPRO_DAMAP.md`](REPRO_DAMAP.md).

## Citation

```bibtex
@inproceedings{lou2025asymmetry,
  title     = {Asymmetry Vulnerability and Physical Attacks on Online Map Construction for Autonomous Driving},
  author    = {Lou, Yang and Hu, Haibo and Song, Qun and Xu, Qian and Zhu, Yi and Tan, Rui and Lee, Wei-Bin and Wang, Jianping},
  booktitle = {Proceedings of the 32nd ACM Conference on Computer and Communications Security},
  year      = {2025}
}
```

## Acknowledgements

This project builds on MapTR, MGMap, DAMap, MMDetection3D, and nuScenes. We
thank their authors for releasing code, checkpoints, and evaluation tools.
