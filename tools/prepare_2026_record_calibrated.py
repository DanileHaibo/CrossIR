"""Prepare approximate-calibration inputs for the 2026-03-30 six-camera record."""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        default=str(ROOT / "data" / "2026-0330-record"),
    )
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "data" / "2026-0330-record-calibrated-v1"),
    )
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--horizontal-fov", type=float, default=90.0)
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def crop_resize(image, target_width, target_height):
    height, width = image.shape[:2]
    target_ratio = target_width / target_height
    source_ratio = width / height
    if source_ratio < target_ratio:
        crop_height = max(1, round(width / target_ratio))
        y0 = max(0, (height - crop_height) // 2)
        cropped = image[y0 : y0 + crop_height, :]
    else:
        crop_width = max(1, round(height * target_ratio))
        x0 = max(0, (width - crop_width) // 2)
        cropped = image[:, x0 : x0 + crop_width]
    return cv2.resize(
        cropped,
        (target_width, target_height),
        interpolation=cv2.INTER_CUBIC,
    )


def main():
    args = parse_args()
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    source_pkl = source_root / "maptr_record_infos.pkl"
    source_map_ann = source_root / "maptr_record_map_anns.json"
    output_pkl = output_root / "maptr_record_infos.pkl"
    output_map_ann = output_root / "maptr_record_map_anns.json"

    with source_pkl.open("rb") as f:
        source = pickle.load(f)
    output = copy.deepcopy(source)
    infos = output["infos"]
    limit = min(len(infos), args.max_samples) if args.max_samples > 0 else len(infos)

    focal = 0.5 * args.width / math.tan(
        math.radians(args.horizontal_fov) / 2.0
    )
    intrinsic = np.array(
        [
            [focal, 0.0, args.width / 2.0],
            [0.0, focal, args.height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    converted = skipped = 0
    for index, info in enumerate(infos):
        for camera_name, camera in info["cams"].items():
            source_image = Path(camera["data_path"]).resolve()
            try:
                relative = source_image.relative_to(source_root)
            except ValueError:
                relative = Path(info["token"]) / f"{camera_name}.jpg"
            destination = output_root / "images" / relative
            camera["data_path"] = str(destination)
            camera["cam_intrinsic"] = intrinsic.copy()

            if index >= limit:
                continue
            if destination.is_file():
                skipped += 1
                continue
            image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read {source_image}")
            calibrated = crop_resize(image, args.width, args.height)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(
                str(destination),
                calibrated,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            ):
                raise ValueError(f"Cannot write {destination}")
            converted += 1

        if index < limit and ((index + 1) % 100 == 0 or index == 0):
            print(f"[prepare {index + 1}/{limit}] {info['token']}")

    output_root.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as f:
        pickle.dump(output, f)
    shutil.copy2(source_map_ann, output_map_ann)
    calibration = {
        "method": "center-crop 4:3 to 16:9, resize, approximate shared intrinsics",
        "source_resolution": [640, 480],
        "target_resolution": [args.width, args.height],
        "horizontal_fov_degrees": args.horizontal_fov,
        "intrinsic": intrinsic.tolist(),
        "extrinsics": "borrowed from nuScenes camera slots",
        "samples_in_metadata": len(infos),
        "samples_with_images_prepared": limit,
        "images_converted": converted,
        "images_skipped_existing": skipped,
    }
    (output_root / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n"
    )
    print(f"Wrote {output_pkl} with {len(infos)} samples")
    print(f"Prepared {converted} images, skipped {skipped} -> {output_root}")


if __name__ == "__main__":
    main()
