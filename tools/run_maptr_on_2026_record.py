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


def sync_groups_for_bag(bag_path: str, tol_ms: int):
    """返回 [(anchor_ts, paths_per_user_idx dict 0..5), ...]"""
    by_cam = defaultdict(list)
    for f in glob.glob(os.path.join(bag_path, '*.jpg')):
        m = re.match(r'^(\d+)cam_(.+)\.jpg$', os.path.basename(f), re.I)
        if not m:
            continue
        ts = int(m.group(1))
        name = m.group(2)
        if name not in ROS_CAM_TO_USER:
            continue
        by_cam[name].append((ts, os.path.abspath(f)))
    for c in by_cam:
        by_cam[c].sort()
    if 'Front' not in by_cam:
        return []
    inv_names = {v: k for k, v in ROS_CAM_TO_USER.items()}
    groups = []
    for ts_f, _ in by_cam['Front']:
        paths_user = {}
        ok = True
        for uidx in range(6):
            cname = inv_names[uidx]
            lst = by_cam[cname]
            tslist = [x[0] for x in lst]
            i = bisect_left(tslist, ts_f)
            best = None
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(lst):
                    dt = abs(lst[j][0] - ts_f)
                    if dt <= tol_ms and (best is None or dt < best[0]):
                        best = (dt, lst[j][1])
            if best is None:
                ok = False
                break
            paths_user[uidx] = best[1]
        if ok:
            groups.append((ts_f, paths_user))
    return groups


def subsample(groups, max_n):
    """max_n<=0 表示不抽样，保留该 bag 内全部同步组。"""
    if max_n <= 0 or len(groups) <= max_n:
        return groups
    idx = np.linspace(0, len(groups) - 1, max_n, dtype=int)
    return [groups[i] for i in idx]


def build_infos(record_root, template_pkl, out_pkl, max_per_bag, tol_ms):
    with open(template_pkl, 'rb') as f:
        template = pickle.load(f)
    template_info = template['infos'][0]
    infos = []
    bag_dirs = sorted(
        d
        for d in glob.glob(os.path.join(record_root, 'rosbag2_*'))
        if os.path.isdir(d)
    )
    for bag in bag_dirs:
        bag_name = os.path.basename(bag)
        groups = sync_groups_for_bag(bag, tol_ms)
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

    infos = build_infos(args.record_root, template_pkl, out_pkl, args.max_per_bag, args.tol_ms)
    gts = [{'sample_token': info['token'], 'vectors': []} for info in infos]
    with open(map_ann_path, 'w') as f:
        json.dump({'GTs': gts}, f, indent=2)
    print(f'Wrote {map_ann_path}')
    print('Next: PYTHONPATH=.:mmdetection3d python tools/run_maptr_inference_2026_record.py')


if __name__ == '__main__':
    main()
