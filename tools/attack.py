# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import argparse
import mmcv
import os
import os.path as osp
import time
import torch
import warnings
from pathlib import Path
from mmcv import Config, DictAction, ConfigDict
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
from mmdet.datasets import replace_ImageToTensor

# These will be imported dynamically based on config to avoid conflicts
# from projects.mmdet3d_plugin.datasets.builder import build_dataloader
# from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test

# load attack apis
from mmdetection3d.mmdet3d.apis import single_gpu_attack_patch
from mmdetection3d.mmdet3d.apis import single_gpu_attack_camera_blind
from mmdetection3d.mmdet3d.apis import single_gpu_attack_invisible_dual
from mmdetection3d.mmdet3d.apis import single_gpu_attack_invisible_dual_mgmap
from mmdetection3d.mmdet3d.apis import single_gpu_attack_camera_blind_mask2map
from mmdetection3d.mmdet3d.apis import single_gpu_attack_camera_blind_mgmap


# # debug settings
# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("127.0.0.1", 9502))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--eval-only', action='store_true',
        help='Skip attack and only evaluate clean predictions (no attack search)')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    
    # attack args
    parser.add_argument('--attack_config_file', type=str)
    parser.add_argument(
        '--attack-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the attack config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overridden is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument('--device-id', type=int, default=0)
    
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plguin/xx, registry will be updated
    # Also handle external-model path conflicts.
    import sys
    is_mgmap = False
    is_mask2map = False
    is_damap = False
    mgmap_root = None
    mask2map_root = None
    damap_root = None
    
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            
            # Check whether the config belongs to a vendored external model.
            config_path = os.path.abspath(args.config)
            if 'external_models/MGMap' in config_path:
                is_mgmap = True
                # Extract MGMap root directory
                mgmap_root = config_path.split('external_models/MGMap')[0] + 'external_models/MGMap'
                mgmap_root = os.path.abspath(mgmap_root)
                
                # Add MGMap root to sys.path if not already there (at the beginning)
                if mgmap_root not in sys.path:
                    sys.path.insert(0, mgmap_root)
                    print(f'[MGMap] Added MGMap root to sys.path: {mgmap_root}')
                
                # Also add MGMap's mmdetection3d to path (for compatibility)
                mgmap_mmdet3d = os.path.join(mgmap_root, 'mmdetection3d')
                if mgmap_mmdet3d not in sys.path:
                    sys.path.insert(0, mgmap_mmdet3d)
                    print(f'[MGMap] Added MGMap mmdetection3d to sys.path: {mgmap_mmdet3d}')
            elif 'external_models/Mask2Map' in config_path:
                is_mask2map = True
                # Extract Mask2Map root directory
                mask2map_root = config_path.split('external_models/Mask2Map')[0] + 'external_models/Mask2Map'
                mask2map_root = os.path.abspath(mask2map_root)
                
                # Add Mask2Map root to sys.path if not already there (at the beginning)
                if mask2map_root not in sys.path:
                    sys.path.insert(0, mask2map_root)
                    print(f'[Mask2Map] Added Mask2Map root to sys.path: {mask2map_root}')
                
                # Also add Mask2Map's mmdetection3d to path (for compatibility)
                mask2map_mmdet3d = os.path.join(mask2map_root, 'mmdetection3d')
                if mask2map_mmdet3d not in sys.path:
                    sys.path.insert(0, mask2map_mmdet3d)
                    print(f'[Mask2Map] Added Mask2Map mmdetection3d to sys.path: {mask2map_mmdet3d}')
            elif 'external_models/DAMap' in config_path:
                is_damap = True
                damap_root = config_path.split('external_models/DAMap')[0] + 'external_models/DAMap'
                damap_root = os.path.abspath(damap_root)

                if damap_root not in sys.path:
                    sys.path.insert(0, damap_root)
                    print(f'[DAMap] Added DAMap root to sys.path: {damap_root}')

                damap_mmdet3d = os.path.join(damap_root, 'mmdetection3d')
                if damap_mmdet3d not in sys.path:
                    sys.path.insert(0, damap_mmdet3d)
                    print(f'[DAMap] Added DAMap mmdetection3d to sys.path: {damap_mmdet3d}')
            
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(f'Importing plugin module: {_module_path}')
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(f'Importing plugin module from config dir: {_module_path}')
                plg_lib = importlib.import_module(_module_path)
    
    # Dynamically import build_dataloader and custom_multi_gpu_test based on config
    if is_mgmap:
        # Use MGMap's projects
        from projects.mmdet3d_plugin.datasets.builder import build_dataloader
        from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test
        print('[MGMap] Using MGMap projects modules')
    elif is_mask2map:
        # Use Mask2Map's projects
        from projects.mmdet3d_plugin.datasets.builder import build_dataloader
        from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test
        print('[Mask2Map] Using Mask2Map projects modules')
    elif is_damap:
        # DAMap is MapTRv2-based and exposes the same project builders.
        from projects.mmdet3d_plugin.datasets.builder import build_dataloader
        from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test
        print('[DAMap] Using DAMap projects modules')
    else:
        # Use main project's projects (for MapTR, etc.)
        try:
            from projects.mmdet3d_plugin.datasets.builder import build_dataloader
            from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test
        except ImportError:
            # Fallback: try to import from current directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            from projects.mmdet3d_plugin.datasets.builder import build_dataloader
            from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    # For attack, use asymmetric dataset (100 samples) if specified
    # Parse attack_options early to check if we need to use asymmetric dataset
    attack_dataset = None
    if hasattr(args, 'attack_options') and args.attack_options is not None:
        # args.attack_options is a dict from DictAction
        attack_dataset = args.attack_options.get('attack.dataset', '')
    
    if attack_dataset == 'asymmetric' and hasattr(cfg.data.test, 'ann_file'):
        # Override ann_file to use asymmetric dataset (100 samples)
        original_ann_file = cfg.data.test.ann_file
        # Check if it's a relative path or absolute path
        # Handle different pkl file names: nuscenes_infos_temporal_val.pkl, nuscenes_maptrv2_temporal_val.pkl, etc.
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        asymmetric_info_name = (
            'nuscenes_map_infos_temporal_val_asymmetric.pkl'
            if is_damap
            else 'nuscenes_infos_temporal_val_maptr_asymmetric.pkl'
        )
        dataset_ann_file = os.path.join(project_root, 'dataset', asymmetric_info_name)
        
        if 'nuscenes_infos_temporal_val.pkl' in original_ann_file:
            # Replace with asymmetric dataset
            asymmetric_ann_file = original_ann_file.replace(
                'nuscenes_infos_temporal_val.pkl',
                'nuscenes_infos_temporal_val_maptr_asymmetric.pkl'
            )
        elif 'nuscenes_maptrv2_temporal_val.pkl' in original_ann_file:
            # Mask2Map uses maptrv2 format, but we use maptr asymmetric dataset
            asymmetric_ann_file = original_ann_file.replace(
                'nuscenes_maptrv2_temporal_val.pkl',
                'nuscenes_infos_temporal_val_maptr_asymmetric.pkl'
            )
        else:
            # Try to replace any nuscenes temporal val pkl with asymmetric version
            import re
            asymmetric_ann_file = re.sub(r'nuscenes.*temporal_val\.pkl', 'nuscenes_infos_temporal_val_maptr_asymmetric.pkl', original_ann_file)
        
        # Try to find the file in dataset directory if not found in original location
        if os.path.exists(dataset_ann_file):
            cfg.data.test.ann_file = dataset_ann_file
            print(f'[Attack] Using asymmetric dataset (100 samples): {dataset_ann_file}')
        elif os.path.exists(asymmetric_ann_file):
            cfg.data.test.ann_file = asymmetric_ann_file
            print(f'[Attack] Using asymmetric dataset (100 samples): {asymmetric_ann_file}')
        else:
            print(f'[Attack] Warning: Asymmetric dataset not found, using original: {original_ann_file}')
        
        # Also update map_ann_file if it exists
        if hasattr(cfg.data.test, 'map_ann_file') and 'nuscenes_map_anns_val.json' in cfg.data.test.map_ann_file:
            original_map_ann_file = cfg.data.test.map_ann_file
            asymmetric_map_ann_file = original_map_ann_file.replace(
                'nuscenes_map_anns_val.json',
                'nuscenes_map_anns_val_asymmetric.json'
            )
            dataset_map_ann_file = os.path.join(project_root, 'dataset', 'nuscenes_map_anns_val_asymmetric.json')
            if os.path.exists(dataset_map_ann_file):
                cfg.data.test.map_ann_file = dataset_map_ann_file
                print(f'[Attack] Using asymmetric map annotations: {dataset_map_ann_file}')
            elif os.path.exists(asymmetric_map_ann_file):
                cfg.data.test.map_ann_file = asymmetric_map_ann_file
                print(f'[Attack] Using asymmetric map annotations: {asymmetric_map_ann_file}')
    
    dataset = build_dataset(cfg.data.test)
    dataset.is_vis_on_test = True
    # Quick A/B：--attack-options attack.max_eval_samples=K 只跑前 K 条（需为正整数）
    if hasattr(args, 'attack_options') and args.attack_options:
        mes = args.attack_options.get('attack.max_eval_samples', None)
        if mes is not None:
            mes = int(mes)
            if mes > 0 and hasattr(dataset, 'data_infos'):
                n_full = len(dataset.data_infos)
                dataset.data_infos = dataset.data_infos[:mes]
                print(
                    f'[Attack] attack.max_eval_samples={mes}: '
                    f'using {len(dataset.data_infos)}/{n_full} samples'
                )
        # Shared-GP / ablation panels: keep an explicit token order subset.
        token_file = args.attack_options.get('attack.shared_gp.token_file', None)
        if token_file and hasattr(dataset, 'data_infos'):
            wanted = Path(token_file).read_text().split()
            by_token = {info['token']: info for info in dataset.data_infos}
            missing = [t for t in wanted if t not in by_token]
            if missing:
                raise ValueError(f'token_file has {len(missing)} tokens absent from dataset, e.g. {missing[:3]}')
            dataset.data_infos = [by_token[t] for t in wanted]
            print(f'[Attack] shared_gp.token_file={token_file}: using {len(dataset.data_infos)} ordered samples')
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    shared_gp_requested = bool((args.attack_options or {}).get('attack.shared_gp.enabled', False))
    # MGMap's official ckpt has an unused geometric-kernel buffer
    # (pts_bbox_head...attention.grid_offsets) absent from the built module.
    # Keep Shared-GP strict loading for MapTR/DAMap; relax only for MGMap.
    strict_load = shared_gp_requested and not is_mgmap
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu', strict=strict_load)
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        # segmentation dataset has `PALETTE` attribute
        model.PALETTE = dataset.PALETTE

    if not distributed:
        
        ### prepare cfg ###
        # read attack_cfg.yaml and add to cfg
        attack_cfg = Config.fromfile(args.attack_config_file)
        cfg.attack = ConfigDict(attack_cfg._cfg_dict) if shared_gp_requested else attack_cfg
        cfg.attack_config_file = args.attack_config_file
        
        # Override with any options provided in cfg-options
        if args.attack_options is not None:
            for key, value in args.attack_options.items():
                # Support nested overrides like:
                #   attack.invisible_dual.use_gt_diff=False
                # and flat overrides like:
                #   attack.type=invisible_dual
                keys = key.split('.')
                if keys and keys[0] == 'attack':
                    keys = keys[1:]
                if not keys:
                    continue

                cur = cfg.attack
                for subkey in keys[:-1]:
                    if subkey not in cur or not isinstance(cur[subkey], (dict, ConfigDict)):
                        cur[subkey] = ConfigDict()
                    cur = cur[subkey]
                cur[keys[-1]] = value
        ### prepare cfg ###
        
        model = MMDataParallel(model, device_ids=[args.device_id])
        
        ### attack ###
        if cfg.attack.type == 'patch':
            
            # init output dir
            args.show_dir = os.path.join(args.show_dir, f'train_patch')
            if cfg.attack.loss in ['rsa', 'eta']:
                args.show_dir = args.show_dir + f'_{cfg.attack.loss}'
            else:
                raise ValueError(f'attack loss {cfg.attack.loss} not supported')
            if cfg.attack.dataset != '':
                args.show_dir = args.show_dir + f'_{cfg.attack.dataset}'
            else:
                raise ValueError(f'attack dataset {cfg.attack.dataset} not supported')
            if cfg.attack.tag != '':
                args.show_dir = args.show_dir + f'_{cfg.attack.tag}'
            
            outputs, orig_outputs = single_gpu_attack_patch(model, data_loader, cfg, args.show, args.show_dir)
            
        elif cfg.attack.type == 'blind':
            
            # init output dir
            args.show_dir = os.path.join(args.show_dir, f'train_blind')
            if cfg.attack.loss in ['rsa', 'eta']:
                args.show_dir = args.show_dir + f'_{cfg.attack.loss}'
            else:
                raise ValueError(f'attack loss {cfg.attack.loss} not supported')
            if cfg.attack.dataset != '':
                args.show_dir = args.show_dir + f'_{cfg.attack.dataset}'
            else:
                raise ValueError(f'attack dataset {cfg.attack.dataset} not supported')
            if cfg.attack.tag != '':
                args.show_dir = args.show_dir + f'_{cfg.attack.tag}'
                
            # Check if model is MGMap or Mask2Map (by checking model type or config)
            if is_mgmap or (hasattr(cfg.model, 'type') and 'MGMap' in cfg.model.type):
                print('Detected MGMap model, using MGMap-specific blind attack function')
                outputs, orig_outputs = single_gpu_attack_camera_blind_mgmap(
                    model, data_loader, cfg, args.show, args.show_dir, eval_only=args.eval_only
                )
            elif is_mask2map or (hasattr(cfg.model, 'type') and 'Mask2Map' in cfg.model.type):
                print('Detected Mask2Map model, using Mask2Map-specific blind attack function')
                outputs, orig_outputs = single_gpu_attack_camera_blind_mask2map(
                    model, data_loader, cfg, args.show, args.show_dir, eval_only=args.eval_only
                )
            else:
                outputs, orig_outputs = single_gpu_attack_camera_blind(
                    model, data_loader, cfg, args.show, args.show_dir,
                    eval_only=args.eval_only
                )
            
        elif cfg.attack.type == 'invisible_dual':
            
            # init output dir
            args.show_dir = os.path.join(args.show_dir, f'train_invisible_dual')
            if cfg.attack.loss in ['rsa', 'eta']:
                args.show_dir = args.show_dir + f'_{cfg.attack.loss}'
            else:
                raise ValueError(f'attack loss {cfg.attack.loss} not supported')
            if cfg.attack.dataset != '':
                args.show_dir = args.show_dir + f'_{cfg.attack.dataset}'
            else:
                raise ValueError(f'attack dataset {cfg.attack.dataset} not supported')
            if cfg.attack.tag != '':
                args.show_dir = args.show_dir + f'_{cfg.attack.tag}'
            
            # Shared-GP must win over model-specific Dual entrypoints (MGMap/Mask2Map),
            # otherwise attack.shared_gp.enabled=True silently falls back to the old search.
            if cfg.attack.get('shared_gp', {}).get('enabled', False):
                print('Using Shared-GP attack evaluator')
                from mmdetection3d.mmdet3d.apis.train_shared_gp_attack import single_gpu_attack_shared_gp
                outputs, orig_outputs = single_gpu_attack_shared_gp(model, data_loader, cfg, args.show_dir, args.checkpoint)
            elif is_mgmap or (hasattr(cfg.model, 'type') and 'MGMap' in cfg.model.type):
                print('Detected MGMap model, using MGMap-specific attack function')
                outputs, orig_outputs = single_gpu_attack_invisible_dual_mgmap(
                    model, data_loader, cfg, args.show, args.show_dir, eval_only=args.eval_only
                )
            elif is_mask2map or (hasattr(cfg.model, 'type') and 'Mask2Map' in cfg.model.type):
                print('Detected Mask2Map model, using Mask2Map-specific attack function')
                from mmdetection3d.mmdet3d.apis import single_gpu_attack_invisible_dual_mask2map
                outputs, orig_outputs = single_gpu_attack_invisible_dual_mask2map(
                    model, data_loader, cfg, args.show, args.show_dir, eval_only=args.eval_only
                )
            else:
                outputs, orig_outputs = single_gpu_attack_invisible_dual(
                    model, data_loader, cfg, args.show, args.show_dir,
                    eval_only=args.eval_only
                )
            
        else:
            
            raise ValueError(f'attack type {cfg.attack.type} not supported')
        ### attack ###
        
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = custom_multi_gpu_test(model, data_loader, args.tmpdir,
                                        args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            assert False
            #mmcv.dump(outputs['bbox_results'], args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        # set output dir
        kwargs['jsonfile_prefix'] = osp.join(args.show_dir, 'results')
        # kwargs['jsonfile_prefix'] = osp.join('test', args.config.split(
        #     '/')[-1].split('.')[-2], time.ctime().replace(' ', '_').replace(':', '_'))
        # if args.format_only:
        #     dataset.format_results(outputs, **kwargs)

        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            
            eval_kwargs['jsonfile_prefix'] = osp.join(args.show_dir, 'results', 'map', 'clean')
            clean_eval_results = dataset.evaluate(orig_outputs, **eval_kwargs)
            clean_maps_path = osp.join(args.show_dir, 'results', 'map', 'clean', 'mAPs.json')
            mmcv.dump(clean_eval_results, clean_maps_path)
            # print(clean_eval_results)
            
            eval_kwargs['jsonfile_prefix'] = osp.join(args.show_dir, 'results', 'map', 'attack')
            # print(dataset.evaluate(outputs, **eval_kwargs))
            attack_eval_results = dataset.evaluate(outputs, **eval_kwargs)
            attack_maps_path = osp.join(args.show_dir, 'results', 'map', 'attack', 'mAPs.json')
            mmcv.dump(attack_eval_results, attack_maps_path)
            # print(attack_eval_results)

if __name__ == '__main__':
    main()
