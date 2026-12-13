# DAMap replacement experiments

DAMap replaces Mask2Map in the three-model paper tables.

## Model

- Repository: `https://github.com/jpdong-xjtu/DAMap`
- Pinned commit: `69446a917b820b89111ca59ceb46dd9a591741cd`
- Config: `external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py`
- Checkpoint: `external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth`
- Official Google Drive ID: `1ybGeJbMFQwHYWBSBZzFsbpaeB1Ve5rsj`
- Backbone/schedule: ResNet-50, 24 epochs

The current environment matches DAMap's official versions: Python 3.8,
PyTorch 1.9.1, CUDA 11.1, MMCV 1.4.0, MMDetection 2.14.0, and
MMDetection3D 0.17.2.

## Data preparation

DAMap expects per-sample vector annotations inside its temporal info file.
Build the 100-scene asymmetric file from the shared MapTR info and map GT:

```bash
python tools/prepare_damap_asymmetric_infos.py
```

This creates:

```text
dataset/nuscenes_map_infos_temporal_val_asymmetric.pkl
```

## Validation

The clean baseline on the asymmetric subset is generated before any expensive
attack. The expected clean mAP is approximately `60.69`.

```bash
python -u -W ignore tools/attack.py \
  external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py \
  external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth \
  --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
  --attack-options \
    attack.type=blind attack.loss=rsa attack.dataset=asymmetric \
    attack.tag=clean_eval \
  --show-dir dataset/damap --device-id 0 --eval chamfer --eval-only
```

## Full suite

Run all four attacks and HybridA* planning serially:

```bash
./scripts/run_damap_pipeline.sh
```

Experiments:

```text
dataset/damap/train_blind_rsa_asymmetric_official_ds
dataset/damap/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full
dataset/damap/train_blind_eta_asymmetric
dataset/damap/train_invisible_dual_eta_asymmetric_ref_full_gate
```

RSA is reported with UGR only. ETA is reported with UPTR only. Dual RSA and
ETA fix L1 to the corresponding Blind optimum and accept L2 only if its attack
loss strictly improves over Blind.

The pipeline regenerates `logs/paper_tables_latest.tex` after all four runs.
