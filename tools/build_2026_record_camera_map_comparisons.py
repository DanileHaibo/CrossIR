"""Combine six calibrated camera views with each model's predicted map."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CAMERA_GRID = [
    ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"],
    ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"],
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record-root",
        default=str(ROOT / "data" / "2026-0330-record-calibrated-v1"),
    )
    parser.add_argument(
        "--maps-root",
        default=str(ROOT / "result" / "calibrated_v1" / "maps"),
    )
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "result" / "calibrated_v1" / "with_cameras"),
    )
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--models",
        default="maptr,mgmap,damap",
        help="Comma-separated map subdirectories to render.",
    )
    return parser.parse_args()


def label(image, text):
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def letterbox(image, width, height):
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    target_width = max(1, round(source_width * scale))
    target_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )
    x0 = (width - target_width) // 2
    y0 = (height - target_height) // 2
    canvas[y0 : y0 + target_height, x0 : x0 + target_width] = resized
    return canvas


def build_camera_grid(info, cell_width=400, cell_height=225, gap=6):
    rows = []
    for camera_names in CAMERA_GRID:
        cells = []
        for camera_name in camera_names:
            image = cv2.imread(
                info["cams"][camera_name]["data_path"],
                cv2.IMREAD_COLOR,
            )
            if image is None:
                return None
            cells.append(
                label(
                    cv2.resize(
                        image,
                        (cell_width, cell_height),
                        interpolation=cv2.INTER_AREA,
                    ),
                    camera_name,
                )
            )
        spacer = np.full((cell_height, gap, 3), 235, dtype=np.uint8)
        rows.append(np.hstack([cells[0], spacer, cells[1], spacer, cells[2]]))
    separator = np.full((gap, rows[0].shape[1], 3), 235, dtype=np.uint8)
    return np.vstack([rows[0], separator, rows[1]])


def main():
    args = parse_args()
    record_root = Path(args.record_root).resolve()
    maps_root = Path(args.maps_root).resolve()
    output_root = Path(args.output_root).resolve()
    with (record_root / "maptr_record_infos.pkl").open("rb") as f:
        infos = pickle.load(f)["infos"]

    models = tuple(
        model.strip()
        for model in args.models.split(",")
        if model.strip()
    )
    counts = {model: 0 for model in models}
    limit = min(len(infos), args.max_samples) if args.max_samples > 0 else len(infos)
    for index, info in enumerate(infos[:limit]):
        token = info["token"]
        camera_grid = build_camera_grid(info)
        if camera_grid is None:
            raise ValueError(f"Missing camera image for {token}")

        canvas_height = 760
        camera_panel = letterbox(camera_grid, camera_grid.shape[1], canvas_height)
        for model in models:
            map_path = maps_root / model / f"{token}.png"
            map_image = cv2.imread(str(map_path), cv2.IMREAD_COLOR)
            if map_image is None:
                raise ValueError(f"Missing map image: {map_path}")
            map_panel = letterbox(map_image, 410, canvas_height)
            map_panel = label(map_panel, f"{model.upper()} predicted map")
            separator = np.full((canvas_height, 8, 3), 220, dtype=np.uint8)
            comparison = np.hstack([camera_panel, separator, map_panel])
            destination = output_root / model / f"{token}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(
                str(destination),
                comparison,
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
            ):
                raise ValueError(f"Cannot write {destination}")
            counts[model] += 1

        if (index + 1) % 100 == 0 or index == 0:
            print(f"[comparison {index + 1}/{limit}] {token}")

    print("Done:", counts, "->", output_root)


if __name__ == "__main__":
    main()
