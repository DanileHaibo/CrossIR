"""
从 data/2026-0330-record/rosbag2_* 中按时间对齐 6 路相机，生成 MapTR 推理用 pkl + 空 GT map_ann。

命名规则: {ts}cam_{Left_Rear|Front|Right_Rear|Rear|Left_Front|Right_Front}.jpg
对齐: 以 Front 时间戳为锚，其余相机在 ±tol_ms 内取最近帧（与 0317 相机下标一致）。

用法:
  python tools/run_maptr_on_2026_record.py
  python tools/run_maptr_on_2026_record.py --max-per-bag 6 --tol-ms 25
"""
import argparse
import copy
import glob
import json
import os
import pickle
import re
import statistics
import sys
from bisect import bisect_left
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MAPTR_CAM_ORDER = [
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_FRONT_LEFT',
    'CAM_BACK',
    'CAM_BACK_LEFT',
    'CAM_BACK_RIGHT',
]
# 与 run_maptr_on_0317 一致：真车 cam 下标 -> MapTR
USER_CAM_ORDER = [1, 5, 4, 3, 0, 2]
# rosbag 文件名里的 cam 名 -> 真车下标 0..5
ROS_CAM_TO_USER = {
    'Left_Rear': 0,
    'Front': 1,
    'Right_Rear': 2,
    'Rear': 3,
    'Left_Front': 4,
    'Right_Front': 5,
}


def parse_timestamp_ms(raw_timestamp):
    """Parse millisecond timestamps and unpadded ROS ``sec+nanosec`` names."""
    if len(raw_timestamp) >= 17:
        seconds = int(raw_timestamp[:10])
        nanoseconds = int(raw_timestamp[10:])
        return seconds * 1000.0 + nanoseconds / 1_000_000.0
    return float(raw_timestamp)


def estimate_camera_time_offsets(by_cam):
    """Estimate each stream's stable phase offset relative to CAM_FRONT."""
    front_times = [item[0] for item in by_cam["Front"]]
    offsets = {"Front": 0.0}
    for camera_name, samples in by_cam.items():
        if camera_name == "Front":
            continue
        camera_times = [item[0] for item in samples]
        signed_deltas = []
        for front_time in front_times:
            index = bisect_left(camera_times, front_time)
            candidates = [
                camera_times[j] - front_time
                for j in (index - 1, index)
                if 0 <= j < len(camera_times)
            ]
            if candidates:
                signed_deltas.append(min(candidates, key=abs))
        offsets[camera_name] = (
            statistics.median(signed_deltas) if signed_deltas else 0.0
        )
    return offsets


def is_valid_jpeg(path: str) -> bool:
    """Skip truncated/corrupt dumps that are not real JPEG payloads."""
    try:
        with open(path, "rb") as file:
            return file.read(2) == b"\xff\xd8"
    except OSError:
        return False


def sync_groups_for_bag(
    bag_path: str,
    tol_ms: int,
    estimate_time_offsets: bool = False,
    swap_front_right_front: bool = False,
):
    """返回 [(anchor_ts, paths_per_user_idx dict 0..5), ...]"""
    by_cam = defaultdict(list)
    skipped_invalid = 0
    for f in glob.glob(os.path.join(bag_path, '*.jpg')):
        m = re.match(r'^(\d+)cam_(.+)\.jpg$', os.path.basename(f), re.I)
        if not m:
            continue
        if not is_valid_jpeg(f):
            skipped_invalid += 1
            continue
        raw_ts = m.group(1)
        ts_ms = parse_timestamp_ms(raw_ts)
        name = m.group(2)
        # Some 0723 bags have Front / Right_Front filenames swapped.
        if swap_front_right_front:
            if name == "Front":
                name = "Right_Front"
            elif name == "Right_Front":
                name = "Front"
        if name not in ROS_CAM_TO_USER:
            continue
        by_cam[name].append((ts_ms, raw_ts, os.path.abspath(f)))
    if skipped_invalid:
        print(
            f"[warn] {os.path.basename(bag_path)}: skipped {skipped_invalid} "
            "non-JPEG/corrupt images"
        )
    for c in by_cam:
        by_cam[c].sort()
    if 'Front' not in by_cam:
        return []
    offsets = (
        estimate_camera_time_offsets(by_cam)
        if estimate_time_offsets
        else {camera_name: 0.0 for camera_name in by_cam}
    )
    if estimate_time_offsets:
        formatted = ", ".join(
            f"{name}={offset:+.1f}ms"
            for name, offset in sorted(offsets.items())
        )
        print(f"[time offsets] {os.path.basename(bag_path)}: {formatted}")
    inv_names = {v: k for k, v in ROS_CAM_TO_USER.items()}
    groups = []
    for ts_f, raw_ts_f, _ in by_cam['Front']:
        paths_user = {}
        ok = True
        for uidx in range(6):
            cname = inv_names[uidx]
            lst = by_cam[cname]
            offset = offsets[cname]
            tslist = [x[0] - offset for x in lst]
            i = bisect_left(tslist, ts_f)
            best = None
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(lst):
                    dt = abs(tslist[j] - ts_f)
                    if dt <= tol_ms and (best is None or dt < best[0]):
                        best = (dt, lst[j][2])
            if best is None:
                ok = False
                break
            paths_user[uidx] = best[1]
        if ok:
            groups.append((raw_ts_f, paths_user))
    return groups


def subsample(groups, max_n):
    """max_n<=0 表示不抽样，保留该 bag 内全部同步组。"""
    if max_n <= 0 or len(groups) <= max_n:
        return groups
    idx = np.linspace(0, len(groups) - 1, max_n, dtype=int)
    return [groups[i] for i in idx]


_SKIP_BAG_DIRS = {
    'dummy_lidar',
    'images',
    'maptr_maps',
    'maptr_maps_flat',
    'mgmap_maps',
    'damap_maps',
}


def discover_bag_dirs(record_root, bag_glob='rosbag2_*'):
    """Find scene/bag dirs that contain synchronized six-camera Front frames."""
    candidates = sorted(
        d
        for d in glob.glob(os.path.join(record_root, bag_glob))
        if os.path.isdir(d)
    )
    bags = []
    for path in candidates:
        name = os.path.basename(path)
        if name in _SKIP_BAG_DIRS or name.startswith('.'):
            continue
        if glob.glob(os.path.join(path, '*cam_Front.jpg')):
            bags.append(path)
    return bags


def build_infos(
    record_root,
    template_pkl,
    out_pkl,
    max_per_bag,
    tol_ms,
    bag_glob='rosbag2_*',
    estimate_time_offsets=False,
    swap_front_right_front=False,
):
    with open(template_pkl, 'rb') as f:
        template = pickle.load(f)
    template_info = template['infos'][0]
    infos = []
    bag_dirs = discover_bag_dirs(record_root, bag_glob)
    for bag in bag_dirs:
        bag_name = os.path.basename(bag)
        groups = sync_groups_for_bag(
            bag,
            tol_ms,
            estimate_time_offsets=estimate_time_offsets,
            swap_front_right_front=swap_front_right_front,
        )
        groups = subsample(groups, max_per_bag)
        for ts_f, paths_per_cam in groups:
            token = f'{bag_name}__{ts_f}'
            info = copy.deepcopy(template_info)
            info['token'] = token
            info['prev'] = token
            info['next'] = token
            info['scene_token'] = token
            lidar_dir = os.path.join(record_root, 'dummy_lidar', token)
            os.makedirs(lidar_dir, exist_ok=True)
            dummy = os.path.join(lidar_dir, 'dummy.pcd')
            if not os.path.isfile(dummy):
                with open(dummy, 'w') as wf:
                    wf.write('')
            info['lidar_path'] = dummy
            cams = {}
            for cam_name, user_idx in zip(MAPTR_CAM_ORDER, USER_CAM_ORDER):
                cam_info = copy.deepcopy(template_info['cams'][cam_name])
                cam_info['data_path'] = paths_per_cam[user_idx]
                cams[cam_name] = cam_info
            info['cams'] = cams
            infos.append(info)
    out_data = {'infos': infos, 'metadata': template.get('metadata', {})}
    os.makedirs(os.path.dirname(out_pkl) or '.', exist_ok=True)
    with open(out_pkl, 'wb') as f:
        pickle.dump(out_data, f)
    print(f'Wrote {out_pkl} with {len(infos)} samples from {len(bag_dirs)} bags.')
    return infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--record-root',
        default=os.path.join(ROOT, 'data', '2026-0330-record'),
        help='含 rosbag2_* 子目录的根路径',
    )
    ap.add_argument(
        '--max-per-bag',
        type=int,
        default=6,
        help='每个 rosbag 最多保留的同步帧数（均匀抽样）；0 表示全保留',
    )
    ap.add_argument('--tol-ms', type=int, default=25, help='相对 Front 锚点时间对齐容差（毫秒）')
    ap.add_argument(
        '--bag-glob',
        default='rosbag2_*',
        help="场景子目录 glob；0721 场景名数据用 '*'",
    )
    ap.add_argument(
        '--estimate-camera-time-offsets',
        action='store_true',
        help='先估计每路相机相对 Front 的固定时间相位，再做最近邻同步',
    )
    ap.add_argument(
        '--swap-front-right-front',
        action='store_true',
        help='交换文件名 cam_Front 与 cam_Right_Front 的语义（0723 等错误标注数据）',
    )
    args = ap.parse_args()

    template_pkl = os.path.join(
        ROOT, 'dataset', 'nuscenes_infos_temporal_val_maptr_asymmetric.pkl'
    )
    out_pkl = os.path.join(args.record_root, 'maptr_record_infos.pkl')
    map_ann_path = os.path.join(args.record_root, 'maptr_record_map_anns.json')

    if not os.path.isdir(args.record_root):
        print('Missing', args.record_root)
        sys.exit(1)
    if not os.path.isfile(template_pkl):
        print('Missing template pkl:', template_pkl)
        sys.exit(1)

    infos = build_infos(
        args.record_root,
        template_pkl,
        out_pkl,
        args.max_per_bag,
        args.tol_ms,
        bag_glob=args.bag_glob,
        estimate_time_offsets=args.estimate_camera_time_offsets,
        swap_front_right_front=args.swap_front_right_front,
    )
    gts = [{'sample_token': info['token'], 'vectors': []} for info in infos]
    with open(map_ann_path, 'w') as f:
        json.dump({'GTs': gts}, f, indent=2)
    print(f'Wrote {map_ann_path}')
    print('Next: PYTHONPATH=.:mmdetection3d python tools/run_maptr_inference_2026_record.py')


if __name__ == '__main__':
    main()
