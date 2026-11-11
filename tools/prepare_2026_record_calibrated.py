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
    parser.add_argument(
        "--clahe-clip-limit",
        type=float,
        default=0.0,
        help="Apply CLAHE to luminance when > 0; 2.0 is a mild setting.",
    )
    parser.add_argument(
        "--source-pkl",
        default="",
        help="Source infos pkl; default <source-root>/maptr_record_infos.pkl",
    )
    parser.add_argument(
        "--source-map-ann",
        default="",
        help="Source map ann json; default <source-root>/maptr_record_map_anns.json",
    )
    parser.add_argument(
        "--camera-yaws",
        default="",
        help=(
            "Optional JSON mapping of camera names to desired yaw angles in "
            "degrees, e.g. '{\"CAM_FRONT_RIGHT\": 90}'. The rotation is "
            "applied around the vehicle vertical axis while preserving pitch/roll."
        ),
    )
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


def equalize_luminance(image, clip_limit):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    luminance = clahe.apply(luminance)
    return cv2.cvtColor(
        cv2.merge((luminance, channel_a, channel_b)),
        cv2.COLOR_LAB2BGR,
    )


def set_camera_yaw(rotation, desired_yaw_degrees):
    """Rotate camera-to-lidar extrinsics to a desired optical-axis yaw."""
    rotation = np.asarray(rotation, dtype=np.float64)
    optical_axis = rotation[:, 2]
    current_yaw = math.degrees(math.atan2(optical_axis[0], optical_axis[1]))
    # Yaw is defined as atan2(x, y) because +y is vehicle forward.
    # A conventional +Z matrix rotation decreases this yaw.
    delta = math.radians(current_yaw - desired_yaw_degrees)
    cos_delta, sin_delta = math.cos(delta), math.sin(delta)
    yaw_rotation = np.array(
        [
            [cos_delta, -sin_delta, 0.0],
            [sin_delta, cos_delta, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return yaw_rotation @ rotation


def quaternion_to_rotation(quaternion):
    """Convert a [w, x, y, z] quaternion to a rotation matrix."""
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_to_quaternion(rotation):
    """Convert a rotation matrix to a normalized [w, x, y, z] quaternion."""
    rotation = np.asarray(rotation, dtype=np.float64)
    trace = np.trace(rotation)
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2
        quaternion = np.array(
            [
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
            quaternion = np.array(
                [
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = math.sqrt(1 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
            quaternion = np.array(
                [
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(1 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
            quaternion = np.array(
                [
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    quaternion /= np.linalg.norm(quaternion)
    return quaternion.tolist()


def main():
    args = parse_args()
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    source_pkl = (
        Path(args.source_pkl).resolve()
        if args.source_pkl.strip()
        else source_root / "maptr_record_infos.pkl"
    )
    source_map_ann = (
        Path(args.source_map_ann).resolve()
        if args.source_map_ann.strip()
        else source_root / "maptr_record_map_anns.json"
    )
    output_pkl = output_root / "maptr_record_infos.pkl"
    output_map_ann = output_root / "maptr_record_map_anns.json"
    camera_yaws = json.loads(args.camera_yaws) if args.camera_yaws.strip() else {}

    with source_pkl.open("rb") as f:
        source = pickle.load(f)
    output = copy.deepcopy(source)
    infos = output["infos"]
    limit = min(len(infos), args.max_samples) if args.max_samples > 0 else len(infos)
    lidar_to_ego_rotation = quaternion_to_rotation(infos[0]["lidar2ego_rotation"])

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
            if camera_name in camera_yaws:
                camera["sensor2lidar_rotation"] = set_camera_yaw(
                    camera["sensor2lidar_rotation"],
                    float(camera_yaws[camera_name]),
                )
                camera["sensor2ego_rotation"] = rotation_to_quaternion(
                    lidar_to_ego_rotation @ camera["sensor2lidar_rotation"]
                )

            if index >= limit:
                continue
            if destination.is_file():
                skipped += 1
                continue
            image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read {source_image}")
            calibrated = crop_resize(image, args.width, args.height)
            if args.clahe_clip_limit > 0:
                calibrated = equalize_luminance(
                    calibrated,
                    args.clahe_clip_limit,
                )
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
        "camera_yaws_degrees": camera_yaws,
        "clahe_clip_limit": args.clahe_clip_limit,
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
