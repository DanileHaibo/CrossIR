# CrossIR on DAMap

DAMap is MapTRv2-based and reuses the same project builders as MapTR, so it runs
in the same conda environment.

## Model

| Item | Value |
|---|---|
| Config | `external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py` |
| Checkpoint | `external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth` |
| Backbone | ResNet-50, tiny variant, 24 epochs |
| Clean mAP | 60.69 |

## Environment

Shares the `maptr` conda environment with MapTR. See
[`docs/install.md`](../install.md) and
`external_models/DAMap/docs/install.md`.

## Preparation

DAMap needs its own asymmetric infos file, generated once from the MapTR one:

```bash
python tools/prepare_damap_asymmetric_infos.py
# -> dataset/nuscenes_map_infos_temporal_val_asymmetric.pkl
```

This step is required: the DAMap config points at that file and will fail to
build the dataset without it.

## Run

```bash
# Blind + CrossIR for both objectives, plus planning
DEVICE_ID=0 ./scripts/run_damap_pipeline.sh

# Multi-point ablation (k = 1..5)
DEVICE_ID=0 ./scripts/run_damap_multipoint.sh
```

`tools/attack.py` recognises the model by the `external_models/DAMap` segment in
the config path and prepends the DAMap root and its `mmdetection3d` to
`sys.path` automatically.

## Results

| Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 26 | 69.66 | 59.13 | 53.30 | 60.69 |
| Blind | 41 | 61.64 | 55.58 | 45.34 | 54.18 |
| **CrossIR (RSA)** | **39** | 60.10 | 55.18 | 44.05 | 53.11 |

| Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 14 | 69.66 | 59.13 | 53.30 | 60.69 |
| Blind | 25 | 65.58 | 56.41 | 48.55 | 56.85 |
| **CrossIR (ETA)** | **32** | 64.22 | 51.45 | 45.01 | 53.56 |

Note that under RSA, DAMap's UGR is slightly below Blind (39 vs 41) while its
mAP is lower (53.11 vs 54.18). The paper discusses this as evidence that greater
map degradation does not imply greater planning disruption.
