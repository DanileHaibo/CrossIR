# CrossIR on MGMap

MGMap is a ResNet-50 camera-only online map constructor trained for 30 epochs.
Unlike MapTR and DAMap it needs its own conda environment.

## Model

| Item | Value |
|---|---|
| Config | `external_models/MGMap/projects/configs/mgmap/mgmap_cam_r50_30e.py` |
| Checkpoint | `external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth` |
| Backbone | ResNet-50, camera-only, 30 epochs |
| BEV resolution | 200 × 100, queue length 1 |
| Clean mAP | 59.60 (61.4 on the full nuScenes val set) |

The checkpoint is published by the MGMap authors:
<https://drive.google.com/file/d/19ocihsZFB8BFFDBgrH6P1ys7unR_xC0O/view>

## Environment

MGMap uses a **separate** environment from MapTR/DAMap, because its
`mmdetection3d` fork differs:

```bash
conda create -n mgmap python=3.8 -y
conda activate mgmap
# torch 1.9.1+cu111, mmcv-full 1.4.0, mmdet 2.14.0, mmsegmentation 0.14.1
```

Full steps: `external_models/MGMap/docs/install.md`.

## Run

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

The `attack.dataset=asymmetric` flag rewrites the config's `ann_file` and
`map_ann_file` to the 100-frame asymmetric subset under `dataset/`.

MGMap is also driven as one stage of `scripts/run_full_tables_pipeline.sh`.

### Two-boundary Bayesian optimization

RSA with the connectivity loss on MGMap was run through a dedicated campaign
controller rather than `tools/attack.py`, because the generic MGMap branch takes
priority over the Shared-GP evaluator. The controller is
`tools/start_mgmap_rsa_campaign.py`, with helpers `tools/prepare_mgmap_rsa.py`
and `tools/plan_mgmap_clean.py`.

> ⚠️ **Portability note.** Those three scripts contain hard-coded working
> directories (`/root/MGMap-setup`, `/root/MultiAngleBlind`) from the machine
> that produced the reported numbers. Adjust the `WORK` / `MAIN` constants at the
> top of each file before running them elsewhere.

Target eligibility for each frame must come from MGMap's own clean prediction
and clean planning; reusing MapTR's clean reference is rejected by design.

## Results

| Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 26 | 65.89 | 58.49 | 54.41 | 59.60 |
| Blind | 40 | 57.75 | 53.74 | 46.40 | 52.63 |
| **CrossIR (RSA)** | **58** | 60.40 | 56.85 | 44.28 | 53.84 |

| Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 13 | 65.89 | 58.49 | 54.41 | 59.60 |
| Blind | 26 | 67.20 | 58.12 | 51.05 | 58.79 |
| **CrossIR (ETA)** | **29** | 64.06 | 55.91 | 45.25 | 55.07 |

The RSA panel keeps the full 100-frame denominator: 94 frames are attacked and
6 frames whose clean map has no reachable goal retain their clean prediction.
Details and per-checkpoint numbers: `docs/mgmap_rsa_campaign.md` and
`docs/results/mgmap_rsa_full_panel_20261115.json`.
