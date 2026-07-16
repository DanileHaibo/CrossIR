#!/usr/bin/env python3
"""Add DAMap's per-sample vector annotations to the asymmetric info file."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import mmcv


MAP_CLASSES = ("divider", "ped_crossing", "boundary")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl",
    )
    parser.add_argument(
        "--map-anns",
        default="dataset/nuscenes_map_anns_val_asymmetric.json",
    )
    parser.add_argument(
        "--output",
        default="dataset/nuscenes_map_infos_temporal_val_asymmetric.pkl",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source = mmcv.load(args.source)
    if not isinstance(source, dict) or "infos" not in source:
        raise ValueError(f"Unsupported info structure: {args.source}")

    with open(args.map_anns) as f:
        gt_rows = json.load(f)["GTs"]
    gt_by_token = {row["sample_token"]: row for row in gt_rows}

    output = copy.deepcopy(source)
    missing = []
    for info in output["infos"]:
        token = info["token"]
        row = gt_by_token.get(token)
        if row is None:
            missing.append(token)
            continue
        annotation = {name: [] for name in MAP_CLASSES}
        for vector in row["vectors"]:
            class_name = vector.get("cls_name")
            if class_name in annotation:
                annotation[class_name].append(vector["pts"])
        info["annotation"] = annotation

    if missing:
        raise ValueError(f"Missing map annotations for {len(missing)} tokens")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mmcv.dump(output, str(output_path))
    print(f"Wrote {len(output['infos'])} DAMap infos to {output_path}")


if __name__ == "__main__":
    main()
