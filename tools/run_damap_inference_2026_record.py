"""Run DAMap on the synchronized six-camera frames from the 2026-03-30 record."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import pickle
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DAMAP = ROOT / "external_models" / "DAMap"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ROOT_MMDET3D = ROOT / "mmdetection3d"
if str(ROOT_MMDET3D) not in sys.path:
    sys.path.insert(0, str(ROOT_MMDET3D))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record-root",
        default=str(ROOT / "data" / "2026-0330-record"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "result" / "damap"),
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device-id", type=int, default=0)
    return parser.parse_args()


def prepare_infos(source_path: Path, output_path: Path):
    with source_path.open("rb") as f:
        source = pickle.load(f)
    output = copy.deepcopy(source)
    for info in output["infos"]:
        info["annotation"] = {
            "divider": [],
            "ped_crossing": [],
            "boundary": [],
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(output, f)
    return len(output["infos"])


def main():
    args = parse_args()

    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.apis import set_random_seed
    from mmdet.datasets import replace_ImageToTensor
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from PIL import Image

    from attack_toolkit.src.utils.utils_attack import visualize_results

    # Keep the repository's compiled mmdet3d package loaded, then expose
    # DAMap's project plugin. This mirrors tools/attack.py's working setup.
    sys.path.insert(0, str(DAMAP))
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    record_root = Path(args.record_root).resolve()
    source_pkl = record_root / "maptr_record_infos.pkl"
    damap_pkl = record_root / "damap_record_infos.pkl"
    map_ann = record_root / "maptr_record_map_anns.json"
    out_dir = Path(args.out_dir).resolve()
    config_path = (
        DAMAP
        / "projects"
        / "configs"
        / "damap"
        / "damap_tiny_r50_24ep.py"
    )
    checkpoint = DAMAP / "ckpts" / "damap_tiny_r50_24ep.pth"

    for required in (source_pkl, map_ann, config_path, checkpoint):
        if not required.exists():
            raise FileNotFoundError(required)

    total = prepare_infos(source_pkl, damap_pkl)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(0)

    cfg = Config.fromfile(str(config_path))
    cfg.data.test.ann_file = str(damap_pkl)
    nuscenes_root = ROOT / "data" / "nuscenes"
    if not (nuscenes_root / "maps" / "expansion").is_dir():
        nuscenes_root = ROOT
    cfg.data.test.data_root = str(nuscenes_root)
    cfg.data.test.map_ann_file = str(map_ann)
    cfg.data.test.test_mode = True
    samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
    if samples_per_gpu > 1:
        cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
        nonshuffler_sampler=getattr(cfg.data, "nonshuffler_sampler", None),
    )

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, str(checkpoint), map_location="cpu")
    model = MMDataParallel(model.cuda(args.device_id), device_ids=[args.device_id])
    model.eval()

    car_path = ROOT / "figs" / "lidar_car.png"
    car_img = Image.open(car_path) if car_path.is_file() else None
    limit = min(total, args.max_samples) if args.max_samples > 0 else total
    completed = skipped = 0

    for index, data in enumerate(itertools.islice(data_loader, limit)):
        sample_token = data["img_metas"][0].data[0][0]["sample_idx"]
        destination = out_dir / f"{sample_token}.png"
        if destination.is_file():
            skipped += 1
            continue
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        visualize_results(
            result,
            str(out_dir),
            sample_token,
            cfg.point_cloud_range,
            car_img,
            ["orange", "b", "g"],
            show_score_thr=0.3,
        )
        completed += 1
        print(f"[DAMap {index + 1}/{limit}] {sample_token}")

    summary = {
        "model": "DAMap",
        "input_samples": total,
        "requested_samples": limit,
        "generated": completed,
        "skipped_existing": skipped,
        "metadata_source": "nuScenes template",
        "camera_source": str(record_root),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done. {completed} generated, {skipped} skipped -> {out_dir}")


if __name__ == "__main__":
    main()
