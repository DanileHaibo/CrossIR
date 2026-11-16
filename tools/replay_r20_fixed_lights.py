#!/usr/bin/env python3
"""Replay saved TwinIR lights on the r20 panel and write map mAPs.

Reads attack_lights_xyz from per_sample_rsa.json, re-applies flares once per
sample (no search), then runs the dataset Chamfer evaluate path so Boundary-role
ablation can report mAP instead of proxy attack loss.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
from pathlib import Path

import mmcv
import numpy as np
import torch
from mmcv import Config, ConfigDict
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attack_toolkit.src.utils.utils_invisible_dual_attack import (  # noqa: E402
    generate_invisible_light_blind,
)
from attack_toolkit.src.utils.utils_blind_attack import ensure_global2img  # noqa: E402
from projects.mmdet3d_plugin.datasets.builder import build_dataloader  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-root", required=True, help="TwinIR experiment root")
    p.add_argument(
        "--config",
        default="projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py",
    )
    p.add_argument("--checkpoint", default="ckpts/maptr_tiny_r50_24e_bevpool.pth")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--attack-config",
        default="attack_toolkit/configs/attack_cfg.yaml",
    )
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)
    exp = Path(args.exp_root)
    per_path = exp / "results/map/attack/per_sample_rsa.json"
    rows = json.loads(per_path.read_text())
    tokens = [r["sample_token"] for r in rows]
    lights = {
        r["sample_token"]: r.get("attack_lights_xyz")
        for r in rows
        if r.get("attack_lights_xyz")
    }
    print(f"[replay] {exp.name}: {len(tokens)} tokens, {len(lights)} with lights")

    cfg = Config.fromfile(args.config)
    attack_cfg = Config.fromfile(args.attack_config)
    cfg.attack = attack_cfg.attack if hasattr(attack_cfg, "attack") else attack_cfg
    if isinstance(cfg.attack, dict):
        cfg.attack = ConfigDict(cfg.attack)

    ann = ROOT / "dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl"
    map_ann = ROOT / "dataset/nuscenes_map_anns_val_asymmetric.json"
    cfg.data.test.ann_file = str(ann)
    if hasattr(cfg.data.test, "map_ann_file"):
        cfg.data.test.map_ann_file = str(map_ann)
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True

    set_random_seed(args.seed, deterministic=False)
    dataset = build_dataset(cfg.data.test)
    dataset.is_vis_on_test = True
    # Restrict to the ablation panel order.
    by = {info["token"]: info for info in dataset.data_infos}
    dataset.data_infos = [by[t] for t in tokens]

    plugin = getattr(cfg, "plugin", False)
    if plugin:
        import importlib

        plg = cfg.plugin_dir if hasattr(cfg, "plugin_dir") else "projects/mmdet3d_plugin/"
        _module_dir = os.path.dirname(plg).rstrip("/")
        parts = _module_dir.split("/")
        _module_path = parts[0]
        for p in parts[1:]:
            _module_path = _module_path + "." + p
        importlib.import_module(_module_path)

    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
    )

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = MMDataParallel(model, device_ids=[args.device_id])
    model.eval()

    light_power = float(
        getattr(cfg.attack.invisible_dual, "invisible_light_power", 3000.0)
    )
    device = torch.device(f"cuda:{args.device_id}")

    clean_outputs = []
    attack_outputs = []
    gt_dir = exp / "results/map/gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    for data in data_loader:
        with torch.no_grad():
            sample_token = data["img_metas"][0].data[0][0]["sample_idx"]
            imgs = data["img"][0].data[0].to(device)
            img_metas = data["img_metas"][0].data[0][0]
            ensure_global2img(img_metas)
            img_norm_cfg = img_metas["img_norm_cfg"]
            img_h, img_w, _ = img_metas["img_shape"][0]

            clean = model(return_loss=False, rescale=True, **data)
            clean_outputs.extend(clean)

            locs = lights.get(sample_token)
            if not locs:
                attack_outputs.extend(clean)
            else:
                imgs_adv = imgs.clone()
                for loc in locs:
                    loc = np.asarray(loc, dtype=np.float64)
                    light = {
                        "position": loc,
                        "power": light_power,
                        "beam_angle": np.radians(40),
                    }
                    for cam_idx in range(6):
                        imgs_adv = generate_invisible_light_blind(
                            imgs_adv,
                            img_metas,
                            light,
                            img_norm_cfg,
                            cam_idx,
                            (img_h, img_w),
                        )
                data["img"][0].data[0] = imgs_adv.detach().cpu()
                attack = model(return_loss=False, rescale=True, **data)
                attack_outputs.extend(attack)

            # Keep GT json for planner if missing.
            gt_path = gt_dir / f"{sample_token}.json"
            if not gt_path.exists() and "gt_bboxes_3d" in data:
                gt_bboxes_3d = data["gt_bboxes_3d"].data[0][0]
                gt_labels_3d = data["gt_labels_3d"].data[0][0]
                gt_data = {
                    "bboxes": [
                        bbox.tolist()
                        for bbox in gt_bboxes_3d.fixed_num_sampled_points
                    ],
                    "labels": [label.item() for label in gt_labels_3d],
                }
                gt_path.write_text(json.dumps(gt_data))
            print(f"[replay] {sample_token}: lights={0 if not locs else len(locs)}")

    eval_kwargs = cfg.get("evaluation", {}).copy()
    for key in ["interval", "tmpdir", "start", "gpu_collect", "save_best", "rule"]:
        eval_kwargs.pop(key, None)
    eval_kwargs["metric"] = "chamfer"

    clean_dir = exp / "results/map/clean"
    attack_dir = exp / "results/map/attack"
    clean_dir.mkdir(parents=True, exist_ok=True)
    attack_dir.mkdir(parents=True, exist_ok=True)

    eval_kwargs["jsonfile_prefix"] = str(clean_dir)
    clean_metrics = dataset.evaluate(clean_outputs, **eval_kwargs)
    mmcv.dump(clean_metrics, str(clean_dir / "mAPs.json"))

    eval_kwargs["jsonfile_prefix"] = str(attack_dir)
    attack_metrics = dataset.evaluate(attack_outputs, **eval_kwargs)
    mmcv.dump(attack_metrics, str(attack_dir / "mAPs.json"))

    print(
        f"[replay] clean mAP={100*clean_metrics['NuscMap_chamfer/mAP']:.2f} "
        f"attack mAP={100*attack_metrics['NuscMap_chamfer/mAP']:.2f}"
    )


if __name__ == "__main__":
    main()
