#!/usr/bin/env python3
"""Recompute Shared-GP checkpoint mAPs from saved nuscmap_results.json.

Fixes the silent index-mismatch when predictions are ordered differently from
map_ann GTs (both length 100). Does not rerun search.
"""
from __future__ import annotations

import argparse
import json
import os.path as osp
from pathlib import Path

import numpy as np

from projects.mmdet3d_plugin.datasets.map_utils.mean_ap import (
    eval_map,
    format_res_gt_by_classes,
)


MAP_CLASSES = ("divider", "ped_crossing", "boundary")


def load_json(path: Path):
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unrecognized results schema: {path}")


def align_gt(gen_results, annotations):
    by_token = {a["sample_token"]: a for a in annotations}
    aligned = []
    for g in gen_results:
        tok = g["sample_token"]
        if tok not in by_token:
            raise KeyError(tok)
        aligned.append(by_token[tok])
    return aligned


def evaluate_file(result_path: Path, map_ann_file: Path, pc_range, fixed_num=20):
    gen_results = load_json(result_path)
    annotations = json.loads(map_ann_file.read_text())["GTs"]
    annotations = align_gt(gen_results, annotations)
    # format_res_gt_by_classes expects a path whose parent is used for caches
    cls_gens, cls_gts = format_res_gt_by_classes(
        str(result_path),
        gen_results,
        annotations,
        cls_names=list(MAP_CLASSES),
        num_pred_pts_per_instance=fixed_num,
        eval_use_same_gt_sample_num_flag=True,
        pc_range=pc_range,
    )
    thresholds = [0.5, 1.0, 1.5]
    cls_aps = np.zeros((len(thresholds), len(MAP_CLASSES)))
    for i, thr in enumerate(thresholds):
        _, cls_ap = eval_map(
            gen_results,
            annotations,
            cls_gens,
            cls_gts,
            threshold=thr,
            cls_names=list(MAP_CLASSES),
            logger=None,
            num_pred_pts_per_instance=fixed_num,
            pc_range=pc_range,
            metric="chamfer",
        )
        for j in range(len(MAP_CLASSES)):
            cls_aps[i, j] = cls_ap[j]["ap"]
    detail = {}
    for i, name in enumerate(MAP_CLASSES):
        detail[f"NuscMap_chamfer/{name}_AP"] = float(cls_aps.mean(0)[i])
        for j, thr in enumerate(thresholds):
            detail[f"NuscMap_chamfer/{name}_AP_thr_{thr}"] = float(cls_aps[j][i])
    detail["NuscMap_chamfer/mAP"] = float(cls_aps.mean(0).mean())
    return detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Shared-GP experiment root")
    parser.add_argument(
        "--map-ann",
        default="dataset/nuscenes_map_anns_val_asymmetric.json",
    )
    parser.add_argument(
        "--pc-range",
        nargs=6,
        type=float,
        default=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0],
    )
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[100, 200, 400])
    args = parser.parse_args()
    root = Path(args.root)
    map_ann = Path(args.map_ann)
    pc_range = args.pc_range

    targets = []
    for split in ("clean", "attack"):
        for cand in (
            root / f"results/map/{split}/pts_bbox/nuscmap_results.json",
            root / f"results/map/{split}/nuscmap_results.json",
        ):
            if cand.exists():
                targets.append((split, cand, root / f"results/map/{split}/mAPs.json"))
                break
    for q in args.checkpoints:
        for cand in (
            root / f"q{q}/results/map/attack/pts_bbox/nuscmap_results.json",
            root / f"q{q}/results/map/attack/nuscmap_results.json",
        ):
            if cand.exists():
                targets.append((f"q{q}", cand, root / f"q{q}/results/map/attack/mAPs.json"))
                break

    for label, result_path, out_path in targets:
        metrics = evaluate_file(result_path, map_ann, pc_range)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2))
        print(
            f"[{label}] mAP={100*metrics['NuscMap_chamfer/mAP']:.2f} "
            f"div={100*metrics['NuscMap_chamfer/divider_AP']:.2f} "
            f"ped={100*metrics['NuscMap_chamfer/ped_crossing_AP']:.2f} "
            f"bnd={100*metrics['NuscMap_chamfer/boundary_AP']:.2f} -> {out_path}"
        )


if __name__ == "__main__":
    main()
