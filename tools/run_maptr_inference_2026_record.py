"""
对 data/2026-0330-record 生成结果跑 MapTR 推理并保存地图可视化。
需先: python tools/run_maptr_on_2026_record.py
"""
import argparse
import itertools
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
mmdet3d_path = os.path.join(ROOT, 'mmdetection3d')
if os.path.isdir(mmdet3d_path) and mmdet3d_path not in sys.path:
    sys.path.insert(0, mmdet3d_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--record-root',
        default=os.path.join(ROOT, 'data', '2026-0330-record'),
    )
    parser.add_argument(
        '--out-dir',
        default='',
        help='默认 <record-root>/maptr_maps',
    )
    parser.add_argument('--max-samples', type=int, default=0)
    parser.add_argument('--device-id', type=int, default=0)
    args = parser.parse_args()

    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.datasets import replace_ImageToTensor
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from mmdet.apis import set_random_seed
    from PIL import Image

    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    from attack_toolkit.src.utils.utils_attack import visualize_results

    rec = os.path.abspath(args.record_root)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(rec, 'maptr_maps')
    pkl = os.path.join(rec, 'maptr_record_infos.pkl')
    map_ann = os.path.join(rec, 'maptr_record_map_anns.json')
    config_path = os.path.join(
        ROOT, 'projects', 'configs', 'maptr', 'maptr_tiny_r50_24e_bevpool.py'
    )
    ckpt_path = os.path.join(ROOT, 'ckpts', 'maptr_tiny_r50_24e_bevpool.pth')

    if not os.path.isfile(pkl) or not os.path.isfile(map_ann):
        print('Run first: python tools/run_maptr_on_2026_record.py')
        return
    if not os.path.isfile(ckpt_path):
        print('Checkpoint not found:', ckpt_path)
        return

    os.makedirs(out_dir, exist_ok=True)
    set_random_seed(0)

    cfg = Config.fromfile(config_path)
    cfg.data.test.ann_file = pkl
    nuscenes_root = os.path.join(ROOT, 'data', 'nuscenes')
    if not os.path.isdir(os.path.join(nuscenes_root, 'maps', 'expansion')):
        nuscenes_root = ROOT
    cfg.data.test.data_root = nuscenes_root
    cfg.data.test.map_ann_file = map_ann
    cfg.data.test.test_mode = True
    samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
    if samples_per_gpu > 1:
        cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)

    dataset = build_dataset(cfg.data.test)
    n = len(dataset)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
        nonshuffler_sampler=getattr(cfg.data, 'nonshuffler_sampler', None),
    )

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, ckpt_path, map_location='cpu')
    model = MMDataParallel(model.cuda(args.device_id), device_ids=[args.device_id])
    model.eval()

    pc_range = cfg.point_cloud_range
    car_path = os.path.join(ROOT, 'figs', 'lidar_car.png')
    car_img = Image.open(car_path) if os.path.isfile(car_path) else None
    colors_plt = ['orange', 'b', 'g']

    limit = min(n, args.max_samples) if args.max_samples > 0 else n
    completed = skipped = 0
    for i, data in enumerate(itertools.islice(data_loader, limit)):
        sample_token = data['img_metas'][0].data[0][0]['sample_idx']
        dst = os.path.join(out_dir, f'{sample_token}.png')
        if os.path.isfile(dst):
            skipped += 1
            continue
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        visualize_results(
            result, out_dir, sample_token, pc_range, car_img, colors_plt, show_score_thr=0.3
        )
        completed += 1
        print(f'[MapTR {i + 1}/{limit}] {sample_token} -> {dst}')
    summary = {
        'model': 'MapTR',
        'input_samples': n,
        'requested_samples': limit,
        'generated': completed,
        'skipped_existing': skipped,
        'metadata_source': 'approximate calibration + nuScenes extrinsics',
        'camera_source': rec,
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')
    print(f'Done. {completed} generated, {skipped} skipped -> {out_dir}/')


if __name__ == '__main__':
    main()
