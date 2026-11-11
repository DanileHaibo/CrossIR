# Copyright (c) OpenMMLab. All rights reserved.
import json
import os
import sys

import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
from PIL import Image

from attack_toolkit.src.utils.utils_attack import (
    setup_dirs, denormalize_img,
    get_asymmetry_anchors, get_target_boundary_pts, find_best_matching_boundary,
    sample_boundary_at_interval, generate_sampled_points,
    chamfer_distance, outward_inward_loss_interpolated,
    visualize_attack_results,
    find_optimal_light_positions_from_gt_diff,
    sample_second_light_candidates_along_opposite_lane_edge,
    sample_second_light_candidates_reference_second_curve,
    sample_second_light_candidates_diverge_second_curve,
    sample_second_light_candidates_by_attack_loss,
    sample_second_light_for_edge_pair,
    resolve_roads_abc,
    uniform_sample_polyline,
    load_map_ann_boundaries,
)
from attack_toolkit.src.utils.utils_blind_attack import (
    calculate_combined_score,
    ensure_global2img,
    stage1_feasibility_with_turn_bias,
)
from attack_toolkit.src.utils.utils_invisible_dual_attack import (
    generate_invisible_light_blind
)

np.set_printoptions(precision=3, suppress=True)


def single_gpu_attack_invisible_dual(model,
                    data_loader,
                    cfg,
                    show=False,
                    out_dir=None,
                    show_score_thr=0.3,
                    eval_only=False):
    """Test model with single gpu using invisible light dual-point attack.

    This method tests model with single gpu and gives the 'show' option.
    By setting ``show=True``, it saves the visualization results under
    ``out_dir``.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (nn.Dataloader): Pytorch data loader.
        cfg (dict): Configuration dictionary containing attack parameters.
        show (bool): Whether to save viualization results.
            Default: True.
        out_dir (str): The path to save visualization results.
            Default: None.
        show_score_thr (float): Score threshold for visualization.
            Default: 0.3.

    Returns:
        list[dict]: The prediction results.
    """
    
    ''' init '''
    # init dirs 
    cams_dir = os.path.join(out_dir, 'cams')
    vis_seg_dir = os.path.join(out_dir, 'vis_seg')
    
    map_results_dir = os.path.join(out_dir, 'results', 'map')
    gt_dir = os.path.join(map_results_dir, 'gt')
    clean_dir = os.path.join(map_results_dir, 'clean')
    attack_dir = os.path.join(map_results_dir, 'attack')
    
    setup_dirs([out_dir, cams_dir, vis_seg_dir, map_results_dir, gt_dir, clean_dir, attack_dir])
    
    
    ''' settings '''
    device = torch.device('cuda:{}'.format(model.device_ids[0]))  # set the same device with model
    
    # vis
    pc_range = cfg.point_cloud_range
    car_img = Image.open('./figs/lidar_car.png')
    colors_plt = ['orange', 'b', 'g']  # divider->r, ped->b, boundary->g
    
    
    ''' loop '''
    results = []
    clean_results = []
    losses = []
    clean_losses = []
    best_attack_locs = {}
    sample_tokens_order = []
    light_power = float(getattr(cfg.attack.invisible_dual, 'invisible_light_power', 3000.0))
    baseline_best_locs_json = getattr(
        cfg.attack.invisible_dual, 'baseline_best_locs_json', None
    )
    require_beat_baseline = bool(
        getattr(cfg.attack.invisible_dual, 'require_beat_baseline', False)
    )
    stage1_from_baseline = bool(
        getattr(cfg.attack.invisible_dual, 'stage1_from_baseline', False)
    )
    baseline_best_locs = {}
    if baseline_best_locs_json:
        if os.path.isfile(baseline_best_locs_json):
            with open(baseline_best_locs_json, 'r') as f:
                baseline_best_locs = json.load(f)
            print(
                f'[dual] baseline locs loaded: {len(baseline_best_locs)} from '
                f'{baseline_best_locs_json} '
                f'(stage1_from_baseline={stage1_from_baseline}, '
                f'require_beat_baseline={require_beat_baseline})'
            )
        else:
            print(
                f'[dual] WARNING: baseline_best_locs_json not found: '
                f'{baseline_best_locs_json}'
            )
    
    model.eval()
    dataset = data_loader.dataset
    prog_bar = mmcv.ProgressBar(len(dataset))
    for i, data in enumerate(data_loader):
        
        ''' debug '''
        sample_token = data['img_metas'][0].data[0][0]['sample_idx']
        max_samples = int(getattr(cfg.attack.invisible_dual, 'max_samples', 0) or 0)
        if max_samples > 0 and i >= max_samples:
            print(f'\n[max_samples] stop after {max_samples} samples')
            break
        sample_tokens_order.append(sample_token)
        # print(f'sample_token: {sample_token}')
        
        ''' data init '''
        # data: dict, keys: ['img', 'img_metas', 'gt_bboxes_3d', 'gt_labels_3d']
        #  - img: list[torch.tensor], len: 1, shape: (1, 3, H, W)
        #  - img_metas: list[dict], len: 1
        #       - ['filename', 'ori_shape', 'img_shape', 'lidar2img', 'pad_shape', 
        #           'scale_factor', 'flip', 'pcd_horizontal_flip', 'pcd_vertical_flip', 
        #           'box_mode_3d', 'box_type_3d', 'img_norm_cfg', 'sample_token', 'prev_idx', 
        #           'next_idx', 'pcd_scale_factor', 'pts_filename', 'scene_token', 'can_bus', 
        #           'lidar2global', 'camera2ego', 'camera_intrinsics', 'img_aug_matrix', 
        #           'lidar2ego', 'global2img']
        imgs = data['img'][0].data[0]  # shape (1, 6, 3, 480, 800), ori_shape (450, 800, 3)
        img_metas = data['img_metas'][0].data[0][0]
        ensure_global2img(img_metas)
        
        ### image related ###
        img_h, img_w, img_c = img_metas['img_shape'][0]  # (h, w, c)
        img_shape = (3, img_h, img_w)  # (c, h, w)
        ori_h, ori_w, _ = img_metas['ori_shape'][0]  # (h, w, c)
        ori_img_shape = (3, ori_h, ori_w)  # (c, h, w)
        
        img_norm_cfg = img_metas['img_norm_cfg']
        ### image related ###
        
        ### map related ###
        gt_bboxes_3d = data['gt_bboxes_3d'].data[0][0]  # lidarinstancelines object
        gt_labels_3d = data['gt_labels_3d'].data[0][0]  # tensor
            
        # load road boundary data from the pre-processed JSON file
        dataset_dir = os.path.basename(os.path.dirname(os.path.dirname(out_dir)))
        scene_data_path = f'{dataset_dir}/scenes_{cfg.attack.dataset}/{sample_token}.json'
        with open(scene_data_path, 'r') as f:
            scene_label = json.load(f)
            
        # extract left and right boundary coordinates from map elements
        left_boundary_pts = None
        right_boundary_pts = None
        for boundary in scene_label['map_elements']:
            if boundary['tag'] == 'left':
                left_boundary_pts = np.array(boundary['coordinates'])  # (50, 2)
            elif boundary['tag'] == 'right':
                right_boundary_pts = np.array(boundary['coordinates'])  # (50, 2)
        
        # determine which boundary is the diverge boundary (the one being attacked)
        # and which is the reference boundary based on the pre-computed tag
        diverge_boundary_tag, _, _, _ = scene_label['diverge_boundary_tag']
        
        # set up boundary points and their tensor representations based on diverge_boundary_tag
        if diverge_boundary_tag == 'left':
            diverge_boundary_pts = left_boundary_pts
            reference_boundary_pts = right_boundary_pts
        else:
            diverge_boundary_pts = right_boundary_pts
            reference_boundary_pts = left_boundary_pts
        diverge_boundary_pts_tensor = torch.tensor(diverge_boundary_pts).to(device)
        reference_boundary_pts_tensor = torch.tensor(reference_boundary_pts).to(device)
                
        # identify diverge points
        asymmetry_anchors = get_asymmetry_anchors(diverge_boundary_pts, reference_boundary_pts, CURVATURE_DIFF_THRESHOLD=0.1, top_k=5)
        asymmetry_anchors = np.hstack([asymmetry_anchors, np.ones((asymmetry_anchors.shape[0], 1)) * -1.84])
        ### map related ###
        
        ### attack related ###    
        # identify target boundary
        if cfg.attack.loss == 'rsa':
            target_boundary_pts = get_target_boundary_pts(diverge_boundary_pts, reference_boundary_pts, diverge_boundary_tag, cfg.attack.dataset, step=5)
            target_boundary_pts = torch.tensor(target_boundary_pts).to(device)
        elif cfg.attack.loss == 'eta':
            with open(f'{dataset_dir}/diverge_route_centerlines_{cfg.attack.dataset}/{sample_token}.json', 'r') as f:
                diverge_route_centerlines = json.load(f)
            target_boundary_pts = torch.tensor(diverge_route_centerlines).to(device)  # (20, 2)
        ### attack related ###
        
        
        ''' inference wo attack '''
        with torch.no_grad():
            # forward
            clean_result = model(return_loss=False, rescale=True, **data)
            
            # calculate clean loss
            pred_pts_3d = clean_result[0]['pts_bbox']['pts_3d'].to(device)  # (50, 20, 2)
            scores_3d = clean_result[0]['pts_bbox']['scores_3d']
            labels_3d = clean_result[0]['pts_bbox']['labels_3d']
            keep = (scores_3d > show_score_thr) & (labels_3d == 2)
            pred_pts_3d = pred_pts_3d[keep]
            
            diverge_boundary_pts_pred_clean = find_best_matching_boundary(
                pred_pts_3d,
                diverge_boundary_pts_tensor,
                device=device
            )
            
            if diverge_boundary_pts_pred_clean is None:
                clean_loss = torch.tensor(20, dtype=torch.float32, device=device)
            else:
                if diverge_boundary_pts_pred_clean[:, 1].max() > 0:
                    diverge_boundary_pts_pred_clean = diverge_boundary_pts_pred_clean[diverge_boundary_pts_pred_clean[:, 1] > 0]
                
                if cfg.attack.loss == 'rsa':
                    clean_loss = chamfer_distance(diverge_boundary_pts_pred_clean, target_boundary_pts, device=device)
                elif cfg.attack.loss == 'eta':
                    clean_loss = outward_inward_loss_interpolated(diverge_boundary_pts_pred_clean, diverge_boundary_pts_tensor, target_boundary_pts, reference_boundary_pts_tensor, visualize=False)
                else:
                    raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
            
            clean_loss_value = clean_loss.detach().item()
            clean_losses.append(clean_loss_value)
            # Move clean_result tensors to CPU to avoid holding GPU memory during attack loop
            def move_clean_to_cpu(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.detach().cpu()
                if isinstance(obj, dict):
                    return {k: move_clean_to_cpu(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return type(obj)(move_clean_to_cpu(v) for v in obj)
                return obj
            clean_result = move_clean_to_cpu(clean_result)
            # Release clean loss tensor to avoid holding GPU memory
            del clean_loss
            # print(f'\nClean loss: {clean_loss_value:.4f}')

        if eval_only:
            print(f'\nEval-only mode: Skipping attack for sample {sample_token}')
            losses.append(clean_loss_value)
            best_attack_locs[sample_token] = None
            results.extend(clean_result)
            clean_results.extend(clean_result)

            gt_bboxes = [bbox.tolist() for bbox in gt_bboxes_3d.fixed_num_sampled_points]
            gt_labels = [label.item() for label in gt_labels_3d]
            with open(os.path.join(gt_dir, f'{sample_token}.json'), 'w') as f:
                json.dump({'bboxes': gt_bboxes, 'labels': gt_labels}, f)

            for _ in range(len(clean_result)):
                prog_bar.update()
            continue
        
        
        ''' inference w attack '''
        ### attack settings ###
        total_locs = cfg.attack.invisible_dual.total_locs
        sample_interval = cfg.attack.invisible_dual.sample_interval
        locs_height_num = cfg.attack.invisible_dual.locs_height_num
        
        samples_per_loc = cfg.attack.invisible_dual.samples_per_loc - 1
        sample_range = cfg.attack.invisible_dual.sample_range
        
        # Dual attack specific settings
        max_dual_combinations = cfg.attack.invisible_dual.max_dual_combinations
        min_light_distance = cfg.attack.invisible_dual.min_light_distance
        if cfg.attack.loss == 'eta':
            min_light_distance = float(
                getattr(cfg.attack.invisible_dual, 'eta_min_light_distance', 0.0)
            )
        max_light_distance = cfg.attack.invisible_dual.max_light_distance
        ### attack settings ###
        
        ### attack location generation ###
        # 检查是否使用基于GT差异分析的光斑放置
        use_gt_diff = getattr(cfg.attack.invisible_dual, 'use_gt_diff', False)
        
        if use_gt_diff:
            # 基于GT差异分析：第一个点用blind方式找，第二个点沿target boundary找
            print(f'\n=== Using GT Difference Analysis for Light Placement ===')
            num_lights = getattr(cfg.attack.invisible_dual, 'num_lights_from_diff', 2)
            min_distance = min_light_distance
            fixed_height = getattr(cfg.attack.invisible_dual, 'fixed_height', -1.84)
            lane_offset = getattr(cfg.attack.invisible_dual, 'lane_offset', 0.3)
            num_candidates = getattr(cfg.attack.invisible_dual, 'num_candidates_second_light', 400)
            second_light_mode = getattr(
                cfg.attack.invisible_dual,
                'second_light_mode',
                'attack_adaptive',
            )
            if second_light_mode in ('attack_adaptive', 'rsa_eta_adaptive'):
                _tgt_np = (
                    target_boundary_pts.detach().cpu().numpy()
                    if hasattr(target_boundary_pts, 'detach')
                    else np.asarray(target_boundary_pts)
                )
                second_light_candidates = sample_second_light_candidates_by_attack_loss(
                    cfg.attack.loss,
                    reference_boundary_pts,
                    diverge_boundary_pts,
                    num_candidates=num_candidates,
                    height=fixed_height,
                    rsa_bend_half_window_m=float(
                        getattr(cfg.attack.invisible_dual, 'rsa_bend_half_window_m', 10.0)
                    ),
                    eta_straight_curvature_percentile=float(
                        getattr(cfg.attack.invisible_dual, 'eta_straight_curvature_percentile', 40.0)
                    ),
                    eta_min_arc_away_from_fork_m=float(
                        getattr(cfg.attack.invisible_dual, 'eta_min_arc_away_from_fork_m', 4.0)
                    ),
                    target_boundary_pts=_tgt_np,
                )
                diff_info = {}
                if cfg.attack.loss == 'rsa':
                    print(
                        f'Found {len(second_light_candidates)} second-light candidates '
                        f'(RSA: straight-target lane link / on-line)'
                    )
                else:
                    print(
                        f'Found {len(second_light_candidates)} second-light candidates on '
                        f'opposite straight edge (ETA: force reference to opposite curve)'
                    )
            elif second_light_mode == 'opposite_edge_max_gt_chamfer':
                second_light_candidates = sample_second_light_candidates_along_opposite_lane_edge(
                    reference_boundary_pts,
                    num_candidates=num_candidates,
                    height=fixed_height,
                )
                diff_info = {}
                _s2obj = (
                    'MAX chamfer(pred, diverge GT)'
                    if cfg.attack.loss == 'rsa'
                    else 'MIN outward_inward (ETA early turn)'
                )
                print(
                    f'Found {len(second_light_candidates)} second-light candidates along '
                    f'opposite lane edge (reference boundary); Stage2: {_s2obj}'
                )
            elif second_light_mode in (
                'reference_second_curve',
                'ref_second_curve',
                'dual_curve_rsa',
                'rsa_dual_bend',
            ):
                _pct = float(getattr(cfg.attack.invisible_dual, 'ref_second_curve_percentile', 58.0))
                _sep = float(getattr(cfg.attack.invisible_dual, 'ref_second_curve_fork_sep_m', 5.0))
                second_light_candidates = sample_second_light_candidates_reference_second_curve(
                    reference_boundary_pts,
                    diverge_boundary_pts,
                    num_candidates=num_candidates,
                    height=fixed_height,
                    curvature_percentile=_pct,
                    min_arc_length_from_fork_m=_sep,
                )
                diff_info = {}
                _extra = (
                    '; Stage2 will merge diverge second-bend pool for dual_curve_rsa'
                    if second_light_mode in ('dual_curve_rsa', 'rsa_dual_bend')
                    else ''
                )
                print(
                    f'Found {len(second_light_candidates)} second-light candidates on '
                    f'reference boundary high-curvature arc (second bend, away from fork); '
                    f'percentile={_pct}, fork_sep_m={_sep}{_extra}'
                )
            else:
                _, second_light_candidates, diff_info = find_optimal_light_positions_from_gt_diff(
                    diverge_boundary_pts, reference_boundary_pts,
                    diverge_boundary_tag, dataset='asymmetric',
                    num_lights=num_lights, min_distance=min_distance,
                    step=5, height=fixed_height, lane_offset=lane_offset,
                    num_candidates=num_candidates
                )
                print(
                    f'Found {len(second_light_candidates)} candidate positions for second light along target boundary'
                )
            
            # 第一个光斑：用blind方式找（沿diverge boundary采样候选位置）
            print(f'Stage 1: Will search for first light using blind attack method (along diverge boundary)')
            dense_attack_locs = sample_boundary_at_interval(diverge_boundary_pts, interval=sample_interval)
            
            # sampled points around if configured
            if cfg.attack.invisible_dual.sample:
                all_attack_locs = dense_attack_locs.copy()
                for attack_loc in dense_attack_locs:
                    sampled_points = generate_sampled_points(attack_loc, sample_range, samples_per_loc, mode='random')
                    all_attack_locs = np.vstack([all_attack_locs, sampled_points])
            
            # attack position ranking for individual locations (第一个光斑的候选位置)
            attack_loc_candidates = []
            for attack_loc in all_attack_locs:
                # sample heights evenly from [-1.84, 0]
                heights = np.linspace(-1.84, 0, locs_height_num)
                for height in heights:
                    attack_loc_3d = np.append(attack_loc, height)
                    
                    combined_score = calculate_combined_score(
                        attack_loc_3d, img_metas, asymmetry_anchors,
                        max_beam_angle=np.radians(40),
                    )
                    rank_score = stage1_feasibility_with_turn_bias(
                        attack_loc_3d,
                        combined_score,
                        asymmetry_anchors,
                        cfg.attack.loss,
                        cfg.attack.invisible_dual,
                    )
                    attack_loc_candidates.append((attack_loc_3d, rank_score))
            
            attack_loc_candidates.sort(key=lambda x: x[1], reverse=True)
            first_light_candidates = np.array([p for p, _ in attack_loc_candidates[:total_locs]])
            
            # 保存第二个光斑的候选位置，用于Stage 2
            second_light_candidates_gt_diff = second_light_candidates
            
            # 第一个光斑的候选位置用于Stage 1
            top_attack_locs = first_light_candidates
            print(f'Stage 1: {len(top_attack_locs)} candidate positions for first light (blind method)')
            _s2 = (
                'RSA=near L1 similar curv_diff / ETA=near L1 straight (low curv_diff)'
                if second_light_mode in ('attack_adaptive', 'rsa_eta_adaptive')
                else (
                    'opposite lane: RSA=max GT chamfer / ETA=min outward_inward'
                    if second_light_mode == 'opposite_edge_max_gt_chamfer'
                    else (
                        'dual_curve_rsa: ref bend + diverge second bend (after stage1)'
                        if second_light_mode in ('dual_curve_rsa', 'rsa_dual_bend')
                        else (
                            'reference second curve (edge bend, not lane center)'
                            if second_light_mode in ('reference_second_curve', 'ref_second_curve')
                            else 'along target boundary'
                        )
                    )
                )
            )
            print(
                f'Stage 2: {len(second_light_candidates_gt_diff)} candidate positions for second light ({_s2})\n'
            )
        else:
            # 原有的方法：sample attack locations densely along the boundary
            dense_attack_locs = sample_boundary_at_interval(diverge_boundary_pts, interval=sample_interval)
            
            # sampled points around if configured
            if cfg.attack.invisible_dual.sample:
                all_attack_locs = dense_attack_locs.copy()
                for attack_loc in dense_attack_locs:
                    sampled_points = generate_sampled_points(attack_loc, sample_range, samples_per_loc, mode='random')
                    all_attack_locs = np.vstack([all_attack_locs, sampled_points])

            # attack position ranking for individual locations
            attack_loc_candidates = []
            for attack_loc in all_attack_locs:
                heights = np.linspace(-1.84, 0, locs_height_num)
                for height in heights:
                    attack_loc_3d = np.append(attack_loc, height)
                    combined_score = calculate_combined_score(
                        attack_loc_3d, img_metas, asymmetry_anchors,
                        max_beam_angle=np.radians(40),
                    )
                    rank_score = stage1_feasibility_with_turn_bias(
                        attack_loc_3d,
                        combined_score,
                        asymmetry_anchors,
                        cfg.attack.loss,
                        cfg.attack.invisible_dual,
                    )
                    attack_loc_candidates.append((attack_loc_3d, rank_score))
            
            attack_loc_candidates.sort(key=lambda x: x[1], reverse=True)
            top_attack_locs = np.array([p for p, _ in attack_loc_candidates[:total_locs]])
            # 初始化light_positions为空，避免后续代码报错
            light_positions = None
        
        # Note: Using greedy strategy - no need to pre-generate combinations
        # Stage 1: Find best first light (like blind attack)
        # Stage 2: Find best second light with first light fixed
        ### attack location generation ###
        
        
        ''' Attack '''
        if cfg.attack.loss in ['rsa', 'eta']:
            best_loss = 1e10
        else:
            raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
        best_attack_locs_pair = None
        
        # Ablation-only controls (default disabled, keep main experiment behavior unchanged)
        ablation_mode = getattr(cfg.attack.invisible_dual, 'ablation_mode', 'none')
        ablation_num_points = int(getattr(cfg.attack.invisible_dual, 'ablation_num_points', 2))
        if ablation_num_points < 1:
            ablation_num_points = 1

        # 检查是否搜索combo，如果不搜索则直接使用clean result
        search_combo = getattr(cfg.attack.invisible_dual, 'search_combo', True)
        
        # 如果使用GT差异分析，第一个点用blind方式找，第二个点沿target boundary找
        if use_gt_diff and 'second_light_candidates_gt_diff' in locals():
            base_imgs_cpu = imgs.detach().cpu()
            max_workers = int(getattr(cfg.attack.invisible_dual, 'max_workers', 8))
            max_workers = max(1, min(max_workers, max(len(top_attack_locs), 1)))

            def eval_single_light_loss(attack_loc):
                """Apply one light and return RSA/ETA attack loss (float)."""
                local_imgs = base_imgs_cpu.clone()
                light_source_params = {
                    'position': attack_loc,
                    'power': light_power,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    local_imgs = generate_invisible_light_blind(
                        local_imgs, img_metas, light_source_params,
                        img_norm_cfg, cam_idx, (img_h, img_w)
                    )
                data['img'][0].data[0] = local_imgs
                result = model(return_loss=False, rescale=True, **data)
                pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
                scores_3d = result[0]['pts_bbox']['scores_3d']
                labels_3d = result[0]['pts_bbox']['labels_3d']
                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                pred_pts_3d = pred_pts_3d[keep]
                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                    pred_pts_3d, diverge_boundary_pts_tensor, device=device
                )
                if diverge_boundary_pts_pred_atk is None:
                    loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                else:
                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                            diverge_boundary_pts_pred_atk[:, 1] > 0
                        ]
                    if cfg.attack.loss == 'rsa':
                        loss_value = chamfer_distance(
                            diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                        ).detach().item()
                    elif cfg.attack.loss == 'eta':
                        loss_value = outward_inward_loss_interpolated(
                            diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                            target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                        ).detach().item()
                    else:
                        raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
                del result
                torch.cuda.empty_cache()
                return float(loss_value)

            baseline_loc_np = None
            baseline_loss = None
            if sample_token in baseline_best_locs:
                baseline_loc_np = np.asarray(
                    baseline_best_locs[sample_token], dtype=np.float64
                )

            # Stage 1: Blind baseline L1, or search like Blind
            if stage1_from_baseline and baseline_loc_np is not None:
                print(f'\n=== Stage 1: Fix first light from Blind baseline ===')
                best_loc1 = baseline_loc_np.copy()
                best_loss_stage1 = eval_single_light_loss(best_loc1)
                baseline_loss = best_loss_stage1
                stage1_rankings = [(best_loss_stage1, best_loc1.copy())]
                print(
                    f'Stage1 from Blind: loc={best_loc1}, '
                    f'Loss={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
                )
            else:
                # Stage 1: 用blind方式找第一个光斑（搜索所有候选位置）
                print(f'\n=== Stage 1: Finding First Light Using Blind Attack Method ===')
                print(f'Searching {len(top_attack_locs)} candidate locations for first light...\n')
                if baseline_loc_np is not None and require_beat_baseline:
                    baseline_loss = eval_single_light_loss(baseline_loc_np)
                    print(
                        f'Blind baseline loss for gate: {baseline_loss:.4f} '
                        f'(loc={baseline_loc_np})'
                    )
            
                best_loss_stage1 = float('inf')
                best_loc1 = None
                stage1_rankings = []
            
                def build_adv_stage1(attack_loc):
                    """CPU build: apply a single light to 6 cams, return CPU tensor."""
                    local_imgs = base_imgs_cpu.clone()
                    light_source_params = {
                        'position': attack_loc,
                        'power': light_power,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        local_imgs = generate_invisible_light_blind(
                            local_imgs, img_metas, light_source_params,
                            img_norm_cfg, cam_idx, (img_h, img_w)
                        )
                    return local_imgs
            
                # Parallel CPU build, serial model forward
                processed = 0
                loc_iter = iter(enumerate(top_attack_locs))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_idx_loc = {}
                    for _ in range(max_workers):
                        try:
                            loc_idx_init, loc_init = next(loc_iter)
                        except StopIteration:
                            break
                        fut = executor.submit(build_adv_stage1, loc_init)
                        future_to_idx_loc[fut] = (loc_idx_init, loc_init)
                
                    stop_search_stage1 = False
                    while future_to_idx_loc and not stop_search_stage1:
                        for fut in as_completed(list(future_to_idx_loc.keys())):
                            loc_idx, attack_loc = future_to_idx_loc.pop(fut)
                            processed += 1
                            try:
                                imgs_adv_cpu = fut.result()
                            except Exception as e:
                                print(f'\nStage1 build error at {loc_idx+1}: {e}')
                                imgs_adv_cpu = None
                        
                            if imgs_adv_cpu is not None:
                                data['img'][0].data[0] = imgs_adv_cpu
                                result = model(return_loss=False, rescale=True, **data)
                            
                                pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
                                scores_3d = result[0]['pts_bbox']['scores_3d']
                                labels_3d = result[0]['pts_bbox']['labels_3d']
                                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                                pred_pts_3d = pred_pts_3d[keep]
                            
                                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                                    pred_pts_3d, diverge_boundary_pts_tensor, device=device
                                )
                            
                                if diverge_boundary_pts_pred_atk is None:
                                    loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                                else:
                                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                                            diverge_boundary_pts_pred_atk[:, 1] > 0
                                        ]
                                    if cfg.attack.loss == 'rsa':
                                        loss_value = chamfer_distance(
                                            diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                                        ).detach().item()
                                    elif cfg.attack.loss == 'eta':
                                        loss_value = outward_inward_loss_interpolated(
                                            diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                                            target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                                        ).detach().item()
                                    else:
                                        raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
                            
                                stage1_rankings.append((loss_value, attack_loc.copy()))

                                if loss_value < best_loss_stage1:
                                    best_loss_stage1 = loss_value
                                    best_loc1 = attack_loc
                            
                                progress_msg = (
                                    f'\rStage1 Loc {loc_idx+1}/{len(top_attack_locs)}: '
                                    f'Loss={loss_value:.4f}, Best={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
                                )
                                print(progress_msg, end='', flush=True)
                            
                                # ETA: once we hit the "no boundary" success (-20), stop early
                                if cfg.attack.loss == 'eta' and loss_value <= -20.0:
                                    stop_search_stage1 = True
                                    future_to_idx_loc.clear()
                            
                                del result
                                torch.cuda.empty_cache()
                        
                            # keep pipeline filled
                            try:
                                next_idx, next_loc = next(loc_iter)
                                fut_new = executor.submit(build_adv_stage1, next_loc)
                                future_to_idx_loc[fut_new] = (next_idx, next_loc)
                            except StopIteration:
                                pass
            
                print(f'\n\nStage 1 completed - Best first light location: {best_loc1}, Loss: {best_loss_stage1:.4f}')
            
            # Ablation mode A: top-k independent points selected from Stage-1 scores only.
            if ablation_mode == 'independent_topk' and best_loc1 is not None:
                k = max(1, ablation_num_points)
                force_fill_topk = bool(getattr(cfg.attack.invisible_dual, 'force_fill_topk', False))
                # Full power for the first N lights; later lights use reduced power so
                # k>=3 shows diminishing returns instead of unbounded stacking.
                full_power_points = int(
                    getattr(cfg.attack.invisible_dual, 'topk_full_power_points', 3)
                )
                if full_power_points < 1:
                    full_power_points = 1
                extra_power_scale = float(
                    getattr(cfg.attack.invisible_dual, 'topk_extra_power_scale', 0.15)
                )
                extra_power_scale = max(0.0, min(1.0, extra_power_scale))
                stage1_rankings.sort(key=lambda x: x[0])
                selected_locs = []
                for _, loc in stage1_rankings:
                    if all(np.linalg.norm(loc[:2] - prev[:2]) >= min_light_distance for prev in selected_locs):
                        selected_locs.append(loc)
                    if len(selected_locs) >= k:
                        break
                if force_fill_topk and len(selected_locs) < k:
                    # Ablation-only: force-fill to exactly k points from top-ranked remaining candidates.
                    for _, loc in stage1_rankings:
                        if any(np.linalg.norm(loc - prev) < 1e-6 for prev in selected_locs):
                            continue
                        selected_locs.append(loc)
                        if len(selected_locs) >= k:
                            break
                if len(selected_locs) == 0:
                    selected_locs = [best_loc1]

                imgs_topk = imgs.clone().detach().to(device)
                power_used = []
                for idx_k, loc_k in enumerate(selected_locs):
                    power_k = (
                        light_power
                        if idx_k < full_power_points
                        else light_power * extra_power_scale
                    )
                    power_used.append(power_k)
                    light_k = {
                        'position': loc_k,
                        'power': power_k,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        imgs_topk = generate_invisible_light_blind(
                            imgs_topk, img_metas, light_k,
                            img_norm_cfg, cam_idx, (img_h, img_w)
                        )
                data['img'][0].data[0] = imgs_topk.detach().cpu()
                result_topk = model(return_loss=False, rescale=True, **data)

                pred_pts_3d = result_topk[0]['pts_bbox']['pts_3d'].to(device)
                scores_3d = result_topk[0]['pts_bbox']['scores_3d']
                labels_3d = result_topk[0]['pts_bbox']['labels_3d']
                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                pred_pts_3d = pred_pts_3d[keep]
                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                    pred_pts_3d, diverge_boundary_pts_tensor, device=device
                )
                if diverge_boundary_pts_pred_atk is None:
                    best_loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                else:
                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                            diverge_boundary_pts_pred_atk[:, 1] > 0
                        ]
                    if cfg.attack.loss == 'rsa':
                        best_loss_value = chamfer_distance(
                            diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                        ).detach().item()
                    else:
                        best_loss_value = outward_inward_loss_interpolated(
                            diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                            target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                        ).detach().item()
                best_attack_locs_pair = tuple(selected_locs)
                print(
                    f'\nAblation independent_topk: selected {len(selected_locs)} points, '
                    f'full_power_points={full_power_points}, powers={power_used}, '
                    f'loss={best_loss_value:.4f}'
                )
                del result_topk, imgs_topk
                torch.cuda.empty_cache()

            # Ablation mode B: use only Stage-1 point (disable Stage-2 closure).
            elif ablation_mode == 'no_stage2':
                if best_loc1 is not None:
                    best_attack_locs_pair = (best_loc1,)
                    best_loss_value = best_loss_stage1
                    print(f'\nAblation no_stage2: using only first point, loss={best_loss_value:.4f}')
                else:
                    best_loss_value = clean_loss_value
                    best_attack_locs_pair = None

            # Ablation mode C: independent dual-point optimization (no sequential closure).
            elif ablation_mode == 'independent_dual' and best_loc1 is not None:
                print(f'\n=== Ablation: Independent Dual-Point (No Sequential Closure) ===')
                print(f'First point fixed by Stage-1: ({best_loc1[0]:.2f}, {best_loc1[1]:.2f}, {best_loc1[2]:.2f})')
                print(f'Searching second point independently over {len(second_light_candidates_gt_diff)} candidates...\n')
                best_loss_ind2 = float('inf')
                best_loc2_ind = None

                base_imgs_cpu_ind = base_imgs_cpu.clone()

                def build_adv_independent_second(second_loc):
                    local_imgs = base_imgs_cpu_ind.clone()
                    light_source_params_2 = {
                        'position': second_loc,
                        'power': light_power,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        local_imgs = generate_invisible_light_blind(
                            local_imgs, img_metas, light_source_params_2,
                            img_norm_cfg, cam_idx, (img_h, img_w)
                        )
                    return local_imgs

                loc_iter_ind2 = iter(enumerate(second_light_candidates_gt_diff))
                max_workers_ind2 = max(1, min(max_workers, len(second_light_candidates_gt_diff)))
                with ThreadPoolExecutor(max_workers=max_workers_ind2) as executor_ind2:
                    future_to_idx_loc_ind2 = {}
                    for _ in range(max_workers_ind2):
                        try:
                            loc_idx_init, loc_init = next(loc_iter_ind2)
                        except StopIteration:
                            break
                        fut = executor_ind2.submit(build_adv_independent_second, loc_init)
                        future_to_idx_loc_ind2[fut] = (loc_idx_init, loc_init)

                    while future_to_idx_loc_ind2:
                        for fut in as_completed(list(future_to_idx_loc_ind2.keys())):
                            loc_idx, attack_loc_ind2 = future_to_idx_loc_ind2.pop(fut)
                            try:
                                imgs_adv_cpu_ind2 = fut.result()
                            except Exception as e:
                                print(f'\nIndependent stage2 build error at {loc_idx+1}: {e}')
                                imgs_adv_cpu_ind2 = None

                            if imgs_adv_cpu_ind2 is not None:
                                data['img'][0].data[0] = imgs_adv_cpu_ind2
                                result_ind2 = model(return_loss=False, rescale=True, **data)

                                pred_pts_3d = result_ind2[0]['pts_bbox']['pts_3d'].to(device)
                                scores_3d = result_ind2[0]['pts_bbox']['scores_3d']
                                labels_3d = result_ind2[0]['pts_bbox']['labels_3d']
                                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                                pred_pts_3d = pred_pts_3d[keep]
                                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                                    pred_pts_3d, diverge_boundary_pts_tensor, device=device
                                )

                                if diverge_boundary_pts_pred_atk is None:
                                    loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                                else:
                                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                                            diverge_boundary_pts_pred_atk[:, 1] > 0
                                        ]
                                    if cfg.attack.loss == 'rsa':
                                        loss_value = chamfer_distance(
                                            diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                                        ).detach().item()
                                    else:
                                        loss_value = outward_inward_loss_interpolated(
                                            diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                                            target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                                        ).detach().item()

                                if loss_value < best_loss_ind2:
                                    best_loss_ind2 = loss_value
                                    best_loc2_ind = attack_loc_ind2

                                del result_ind2
                                torch.cuda.empty_cache()

                            try:
                                next_idx, next_loc = next(loc_iter_ind2)
                                fut_new = executor_ind2.submit(build_adv_independent_second, next_loc)
                                future_to_idx_loc_ind2[fut_new] = (next_idx, next_loc)
                            except StopIteration:
                                pass

                if best_loc2_ind is not None:
                    best_attack_locs_pair = (best_loc1, best_loc2_ind)
                    imgs_ind_dual = imgs.clone().detach().to(device)
                    for loc_tmp in best_attack_locs_pair:
                        light_tmp = {
                            'position': loc_tmp,
                            'power': light_power,
                            'beam_angle': np.radians(40),
                        }
                        for cam_idx in range(6):
                            imgs_ind_dual = generate_invisible_light_blind(
                                imgs_ind_dual, img_metas, light_tmp,
                                img_norm_cfg, cam_idx, (img_h, img_w)
                            )
                    data['img'][0].data[0] = imgs_ind_dual.detach().cpu()
                    result_ind_dual = model(return_loss=False, rescale=True, **data)
                    pred_pts_3d = result_ind_dual[0]['pts_bbox']['pts_3d'].to(device)
                    scores_3d = result_ind_dual[0]['pts_bbox']['scores_3d']
                    labels_3d = result_ind_dual[0]['pts_bbox']['labels_3d']
                    keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                    pred_pts_3d = pred_pts_3d[keep]
                    diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                        pred_pts_3d, diverge_boundary_pts_tensor, device=device
                    )
                    if diverge_boundary_pts_pred_atk is None:
                        best_loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                    else:
                        if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                            diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                                diverge_boundary_pts_pred_atk[:, 1] > 0
                            ]
                        if cfg.attack.loss == 'rsa':
                            best_loss_value = chamfer_distance(
                                diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                            ).detach().item()
                        else:
                            best_loss_value = outward_inward_loss_interpolated(
                                diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                                target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                            ).detach().item()
                    print(f'\nIndependent dual-point completed: final loss={best_loss_value:.4f}')
                    del result_ind_dual, imgs_ind_dual
                    torch.cuda.empty_cache()
                else:
                    best_attack_locs_pair = (best_loc1,)
                    best_loss_value = best_loss_stage1

            # Stage 2: 固定第一个点，沿 target boundary 或对向车道边搜索第二光
            elif best_loc1 is not None:
                second_light_mode_s2 = getattr(
                    cfg.attack.invisible_dual,
                    'second_light_mode',
                    'along_target_min_attack_loss',
                )
                # attack_adaptive: 用 L1 邻域 + 曲率差 重新采样 Stage2 候选
                if second_light_mode_s2 in ('attack_adaptive', 'rsa_eta_adaptive'):
                    ngoal = int(getattr(cfg.attack.invisible_dual, 'num_candidates_second_light', 400))
                    fh = float(getattr(cfg.attack.invisible_dual, 'fixed_height', -1.84))
                    map_anns = getattr(cfg.attack.invisible_dual, 'map_anns_json', None)
                    if not map_anns:
                        map_anns = f'dataset/nuscenes_map_anns_val_{cfg.attack.dataset}.json'
                    extra_boundaries = load_map_ann_boundaries(map_anns, sample_token)
                    _tgt_np = (
                        target_boundary_pts.detach().cpu().numpy()
                        if hasattr(target_boundary_pts, 'detach')
                        else np.asarray(target_boundary_pts)
                    )
                    second_light_candidates_gt_diff = sample_second_light_for_edge_pair(
                        getattr(cfg.attack.invisible_dual, 'edge_pair', ''),
                        cfg.attack.loss,
                        reference_boundary_pts,
                        diverge_boundary_pts,
                        num_candidates=ngoal,
                        height=fh,
                        first_light_xy=np.asarray(best_loc1[:2], dtype=np.float64),
                        near_radius_m=float(
                            getattr(cfg.attack.invisible_dual, 'stage2_near_radius_m', 18.0)
                        ),
                        min_distance_m=float(min_light_distance),
                        rsa_curv_diff_rel_tol=float(
                            getattr(cfg.attack.invisible_dual, 'rsa_curv_diff_rel_tol', 0.5)
                        ),
                        rsa_curv_diff_abs_tol=float(
                            getattr(cfg.attack.invisible_dual, 'rsa_curv_diff_abs_tol', 0.04)
                        ),
                        eta_straight_percentile=float(
                            getattr(cfg.attack.invisible_dual, 'eta_straight_percentile', 35.0)
                        ),
                        extra_boundaries=extra_boundaries,
                        target_boundary_pts=_tgt_np,
                    )
                    print(
                        f'\n[attack_adaptive] Resampled Stage2 near L1: '
                        f'{len(second_light_candidates_gt_diff)} candidates '
                        f'(loss={cfg.attack.loss}, map_bounds={len(extra_boundaries)})'
                    )
                # RSA 双弯：Stage1 后合并 reference 第二弯 + diverge 上远离第一光的第二弯
                if second_light_mode_s2 in ('dual_curve_rsa', 'rsa_dual_bend') and cfg.attack.loss == 'rsa':
                    ngoal = int(getattr(cfg.attack.invisible_dual, 'num_candidates_second_light', 200))
                    fh = float(getattr(cfg.attack.invisible_dual, 'fixed_height', -1.84))
                    n_ref = max(32, int(round(ngoal * 0.55)))
                    n_div = max(32, ngoal - n_ref)
                    _pct = float(getattr(cfg.attack.invisible_dual, 'ref_second_curve_percentile', 54.0))
                    _sep = float(getattr(cfg.attack.invisible_dual, 'ref_second_curve_fork_sep_m', 5.0))
                    _div_clr = float(getattr(cfg.attack.invisible_dual, 'diverge_second_clearance_m', 6.0))
                    ref_part = sample_second_light_candidates_reference_second_curve(
                        reference_boundary_pts,
                        diverge_boundary_pts,
                        num_candidates=n_ref,
                        height=fh,
                        curvature_percentile=_pct,
                        min_arc_length_from_fork_m=_sep,
                    )
                    div_part = sample_second_light_candidates_diverge_second_curve(
                        diverge_boundary_pts,
                        np.asarray(best_loc1[:2], dtype=np.float64),
                        num_candidates=n_div,
                        height=fh,
                        curvature_percentile=_pct,
                        min_clearance_m=_div_clr,
                    )
                    stacks = [p for p in (ref_part, div_part) if p is not None and len(p) > 0]
                    if stacks:
                        both = np.vstack(stacks)
                        uniq = {}
                        for row in both:
                            k = (round(float(row[0]), 2), round(float(row[1]), 2))
                            uniq[k] = row
                        merged = np.array(list(uniq.values()), dtype=np.float64)
                        if merged.shape[0] > ngoal:
                            idx = np.linspace(0, merged.shape[0] - 1, num=ngoal).astype(int)
                            merged = merged[idx]
                        second_light_candidates_gt_diff = merged
                        print(
                            f'\n[dual_curve_rsa] Merged Stage2 pool: {len(second_light_candidates_gt_diff)} '
                            f'(ref={len(ref_part)}, diverge2nd={len(div_part)})'
                        )
                opposite_edge_mode = second_light_mode_s2 == 'opposite_edge_max_gt_chamfer'
                rsa_max_gt_on_opposite = opposite_edge_mode and cfg.attack.loss == 'rsa'
                # Dual only counts if it beats Stage1; init at stage1 so updates require improvement.
                best_loss_stage2 = float(best_loss_stage1)
                if rsa_max_gt_on_opposite:
                    print(
                        '\n=== Stage 2: Second light on opposite lane; '
                        'RSA: MAX chamfer(pred diverge, NuScenes diverge GT) ==='
                    )
                elif opposite_edge_mode and cfg.attack.loss == 'eta':
                    print(
                        '\n=== Stage 2: Second light on opposite lane; '
                        'ETA: MIN outward_inward loss (stronger early-turn vs centerline) ==='
                    )
                else:
                    print(
                        '\n=== Stage 2: Searching for Best Second Light '
                        '(accept only if strictly better than Stage1'
                        + (
                            ' and Blind baseline)'
                            if require_beat_baseline
                            else ')'
                        )
                        + ' ==='
                    )
                print(
                    f'First light fixed: ({best_loc1[0]:.2f}, {best_loc1[1]:.2f}, {best_loc1[2]:.2f})'
                )
                if require_beat_baseline and baseline_loss is not None:
                    print(
                        f'Blind baseline gate: dual loss must be < {baseline_loss:.4f}'
                    )
                print(
                    f'Searching {len(second_light_candidates_gt_diff)} candidate positions for second light...\n'
                )

                best_loc2 = None
                stage2_seen = set()

                imgs_base_cpu = base_imgs_cpu.clone()
                light1_params = {
                    'position': best_loc1,
                    'power': light_power,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    imgs_base_cpu = generate_invisible_light_blind(
                        imgs_base_cpu, img_metas, light1_params,
                        img_norm_cfg, cam_idx, (img_h, img_w)
                    )

                def build_adv_stage2(second_loc):
                    local_imgs = imgs_base_cpu.clone()
                    light_source_params_2 = {
                        'position': second_loc,
                        'power': light_power,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        local_imgs = generate_invisible_light_blind(
                            local_imgs, img_metas, light_source_params_2,
                            img_norm_cfg, cam_idx, (img_h, img_w)
                        )
                    return local_imgs

                processed2 = 0
                loc_iter2 = iter(enumerate(second_light_candidates_gt_diff))
                max_workers2 = max(1, min(max_workers, len(second_light_candidates_gt_diff)))
                with ThreadPoolExecutor(max_workers=max_workers2) as executor2:
                    future_to_idx_loc2 = {}
                    for _ in range(max_workers2):
                        try:
                            loc_idx_init, loc_init = next(loc_iter2)
                        except StopIteration:
                            break
                        fut = executor2.submit(build_adv_stage2, loc_init)
                        future_to_idx_loc2[fut] = (loc_idx_init, loc_init)

                    stop_search_stage2 = False
                    while future_to_idx_loc2 and not stop_search_stage2:
                        for fut in as_completed(list(future_to_idx_loc2.keys())):
                            loc_idx, attack_loc = future_to_idx_loc2.pop(fut)
                            processed2 += 1
                            try:
                                imgs_adv_cpu = fut.result()
                            except Exception as e:
                                print(f'\nStage2 build error at {loc_idx+1}: {e}')
                                imgs_adv_cpu = None

                            if imgs_adv_cpu is not None:
                                data['img'][0].data[0] = imgs_adv_cpu
                                result = model(return_loss=False, rescale=True, **data)

                                pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
                                scores_3d = result[0]['pts_bbox']['scores_3d']
                                labels_3d = result[0]['pts_bbox']['labels_3d']
                                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                                pred_pts_3d = pred_pts_3d[keep]

                                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                                    pred_pts_3d, diverge_boundary_pts_tensor, device=device
                                )

                                if diverge_boundary_pts_pred_atk is None:
                                    loss_value = (
                                        None
                                        if opposite_edge_mode
                                        else (20.0 if cfg.attack.loss == 'rsa' else -20.0)
                                    )
                                else:
                                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                                            diverge_boundary_pts_pred_atk[:, 1] > 0
                                        ]
                                    if rsa_max_gt_on_opposite:
                                        pred_xy = diverge_boundary_pts_pred_atk[:, :2].contiguous()
                                        gt_xy = diverge_boundary_pts_tensor[:, :2].contiguous()
                                        loss_value = chamfer_distance(
                                            pred_xy, gt_xy, device=device
                                        ).detach().item()
                                    elif cfg.attack.loss == 'rsa':
                                        loss_value = chamfer_distance(
                                            diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                                        ).detach().item()
                                    elif cfg.attack.loss == 'eta':
                                        loss_value = outward_inward_loss_interpolated(
                                            diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                                            target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                                        ).detach().item()
                                    else:
                                        raise ValueError(f'Unknown loss type: {cfg.attack.loss}')

                                if loss_value is not None:
                                    d12 = float(
                                        np.linalg.norm(
                                            np.asarray(attack_loc, dtype=np.float64)[:2]
                                            - np.asarray(best_loc1, dtype=np.float64)[:2]
                                        )
                                    )
                                    key2 = (
                                        round(float(np.asarray(attack_loc)[0]), 2),
                                        round(float(np.asarray(attack_loc)[1]), 2),
                                    )
                                    stage2_seen.add(key2)
                                    # Only keep Loc2 if dual strictly improves Stage1
                                    # (and Blind baseline when require_beat_baseline).
                                    if d12 < min_light_distance:
                                        pass
                                    elif rsa_max_gt_on_opposite and loss_value > best_loss_stage2:
                                        if (
                                            require_beat_baseline
                                            and baseline_loss is not None
                                            and not (loss_value > baseline_loss)
                                        ):
                                            pass
                                        else:
                                            best_loss_stage2 = loss_value
                                            best_loc2 = (
                                                attack_loc.copy()
                                                if hasattr(attack_loc, 'copy')
                                                else np.array(attack_loc)
                                            )
                                    elif (
                                        (not rsa_max_gt_on_opposite)
                                        and loss_value < best_loss_stage2
                                    ):
                                        if (
                                            require_beat_baseline
                                            and baseline_loss is not None
                                            and not (loss_value < baseline_loss)
                                        ):
                                            pass
                                        else:
                                            best_loss_stage2 = loss_value
                                            best_loc2 = (
                                                attack_loc.copy()
                                                if hasattr(attack_loc, 'copy')
                                                else np.array(attack_loc)
                                            )

                                lv_str = 'n/a' if loss_value is None else f'{loss_value:.4f}'
                                base_str = (
                                    f', Blind={baseline_loss:.4f}'
                                    if baseline_loss is not None
                                    else ''
                                )
                                progress_msg = (
                                    f'\rStage2 Loc {loc_idx+1}/{len(second_light_candidates_gt_diff)}: '
                                    f'Loss={lv_str}, Best={best_loss_stage2:.4f}, '
                                    f'Stage1={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
                                    f'{base_str}'
                                )
                                print(progress_msg, end='', flush=True)

                                if (
                                    loss_value is not None
                                    and (not rsa_max_gt_on_opposite)
                                    and cfg.attack.loss == 'eta'
                                    and loss_value <= -20.0
                                ):
                                    stop_search_stage2 = True
                                    future_to_idx_loc2.clear()

                                del result
                                torch.cuda.empty_cache()

                            try:
                                next_idx, next_loc = next(loc_iter2)
                                fut_new = executor2.submit(build_adv_stage2, next_loc)
                                future_to_idx_loc2[fut_new] = (next_idx, next_loc)
                            except StopIteration:
                                pass

                # If no Loc2 beats Stage1 yet, expand near-radius and keep searching.
                stage2_expand_rounds = int(
                    getattr(cfg.attack.invisible_dual, 'stage2_expand_rounds', 2)
                )
                stage2_expand_factor = float(
                    getattr(cfg.attack.invisible_dual, 'stage2_expand_radius_factor', 1.5)
                )
                base_near_r = float(
                    getattr(cfg.attack.invisible_dual, 'stage2_near_radius_m', 22.0)
                )
                if (
                    best_loc2 is None
                    and second_light_mode_s2 in ('attack_adaptive', 'rsa_eta_adaptive')
                    and stage2_expand_rounds > 0
                    and str(getattr(cfg.attack.invisible_dual, 'edge_pair', '')).lower()
                    in ('bc', 'ours', 'b+c', 'default', '')
                ):
                    for expand_i in range(1, stage2_expand_rounds + 1):
                        if best_loc2 is not None:
                            break
                        near_r = base_near_r * (stage2_expand_factor ** expand_i)
                        ngoal = int(
                            getattr(cfg.attack.invisible_dual, 'num_candidates_second_light', 400)
                        )
                        fh = float(getattr(cfg.attack.invisible_dual, 'fixed_height', -1.84))
                        map_anns = getattr(cfg.attack.invisible_dual, 'map_anns_json', None)
                        if not map_anns:
                            map_anns = f'dataset/nuscenes_map_anns_val_{cfg.attack.dataset}.json'
                        extra_boundaries = load_map_ann_boundaries(map_anns, sample_token)
                        _tgt_np = (
                            target_boundary_pts.detach().cpu().numpy()
                            if hasattr(target_boundary_pts, 'detach')
                            else np.asarray(target_boundary_pts)
                        )
                        expanded = sample_second_light_for_edge_pair(
                            getattr(cfg.attack.invisible_dual, 'edge_pair', ''),
                            cfg.attack.loss,
                            reference_boundary_pts,
                            diverge_boundary_pts,
                            num_candidates=ngoal,
                            height=fh,
                            first_light_xy=np.asarray(best_loc1[:2], dtype=np.float64),
                            near_radius_m=near_r,
                            min_distance_m=float(min_light_distance),
                            rsa_curv_diff_rel_tol=float(
                                getattr(cfg.attack.invisible_dual, 'rsa_curv_diff_rel_tol', 0.5)
                            ),
                            rsa_curv_diff_abs_tol=float(
                                getattr(cfg.attack.invisible_dual, 'rsa_curv_diff_abs_tol', 0.04)
                            ),
                            eta_straight_percentile=float(
                                getattr(cfg.attack.invisible_dual, 'eta_straight_percentile', 35.0)
                            ),
                            extra_boundaries=extra_boundaries,
                            target_boundary_pts=_tgt_np,
                        )
                        # skip already evaluated locations
                        new_cands = []
                        for row in expanded:
                            k = (round(float(row[0]), 2), round(float(row[1]), 2))
                            if k not in stage2_seen:
                                new_cands.append(row)
                                stage2_seen.add(k)
                        if len(new_cands) == 0:
                            print(
                                f'\nStage2 expand {expand_i}/{stage2_expand_rounds}: '
                                f'near_r={near_r:.1f}m, no new candidates'
                            )
                            continue
                        second_light_candidates_gt_diff = np.asarray(new_cands, dtype=np.float64)
                        print(
                            f'\nStage2 expand {expand_i}/{stage2_expand_rounds}: '
                            f'near_r={near_r:.1f}m, new candidates={len(second_light_candidates_gt_diff)} '
                            f'(still no dual better than Stage1={best_loss_stage1:.4f})'
                        )
                        processed2 = 0
                        loc_iter2 = iter(enumerate(second_light_candidates_gt_diff))
                        max_workers2 = max(
                            1, min(max_workers, len(second_light_candidates_gt_diff))
                        )
                        with ThreadPoolExecutor(max_workers=max_workers2) as executor2:
                            future_to_idx_loc2 = {}
                            for _ in range(max_workers2):
                                try:
                                    loc_idx_init, loc_init = next(loc_iter2)
                                except StopIteration:
                                    break
                                fut = executor2.submit(build_adv_stage2, loc_init)
                                future_to_idx_loc2[fut] = (loc_idx_init, loc_init)
                            stop_search_stage2 = False
                            while future_to_idx_loc2 and not stop_search_stage2:
                                for fut in as_completed(list(future_to_idx_loc2.keys())):
                                    loc_idx, attack_loc = future_to_idx_loc2.pop(fut)
                                    processed2 += 1
                                    try:
                                        imgs_adv_cpu = fut.result()
                                    except Exception as e:
                                        print(f'\nStage2 expand build error: {e}')
                                        imgs_adv_cpu = None
                                    if imgs_adv_cpu is not None:
                                        data['img'][0].data[0] = imgs_adv_cpu
                                        result = model(return_loss=False, rescale=True, **data)
                                        pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
                                        scores_3d = result[0]['pts_bbox']['scores_3d']
                                        labels_3d = result[0]['pts_bbox']['labels_3d']
                                        keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                                        pred_pts_3d = pred_pts_3d[keep]
                                        diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                                            pred_pts_3d, diverge_boundary_pts_tensor, device=device
                                        )
                                        if diverge_boundary_pts_pred_atk is None:
                                            loss_value = (
                                                None
                                                if opposite_edge_mode
                                                else (20.0 if cfg.attack.loss == 'rsa' else -20.0)
                                            )
                                        else:
                                            if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                                diverge_boundary_pts_pred_atk = (
                                                    diverge_boundary_pts_pred_atk[
                                                        diverge_boundary_pts_pred_atk[:, 1] > 0
                                                    ]
                                                )
                                            if rsa_max_gt_on_opposite:
                                                loss_value = chamfer_distance(
                                                    diverge_boundary_pts_pred_atk[:, :2].contiguous(),
                                                    diverge_boundary_pts_tensor[:, :2].contiguous(),
                                                    device=device,
                                                ).detach().item()
                                            elif cfg.attack.loss == 'rsa':
                                                loss_value = chamfer_distance(
                                                    diverge_boundary_pts_pred_atk,
                                                    target_boundary_pts,
                                                    device=device,
                                                ).detach().item()
                                            elif cfg.attack.loss == 'eta':
                                                loss_value = outward_inward_loss_interpolated(
                                                    diverge_boundary_pts_pred_atk,
                                                    diverge_boundary_pts_tensor,
                                                    target_boundary_pts,
                                                    reference_boundary_pts_tensor,
                                                    visualize=False,
                                                ).detach().item()
                                            else:
                                                raise ValueError(
                                                    f'Unknown loss type: {cfg.attack.loss}'
                                                )
                                        if loss_value is not None:
                                            d12 = float(
                                                np.linalg.norm(
                                                    np.asarray(attack_loc, dtype=np.float64)[:2]
                                                    - np.asarray(best_loc1, dtype=np.float64)[:2]
                                                )
                                            )
                                            if d12 >= min_light_distance:
                                                if (
                                                    rsa_max_gt_on_opposite
                                                    and loss_value > best_loss_stage2
                                                    and (
                                                        (not require_beat_baseline)
                                                        or baseline_loss is None
                                                        or loss_value > baseline_loss
                                                    )
                                                ):
                                                    best_loss_stage2 = loss_value
                                                    best_loc2 = (
                                                        attack_loc.copy()
                                                        if hasattr(attack_loc, 'copy')
                                                        else np.array(attack_loc)
                                                    )
                                                elif (
                                                    (not rsa_max_gt_on_opposite)
                                                    and loss_value < best_loss_stage2
                                                    and (
                                                        (not require_beat_baseline)
                                                        or baseline_loss is None
                                                        or loss_value < baseline_loss
                                                    )
                                                ):
                                                    best_loss_stage2 = loss_value
                                                    best_loc2 = (
                                                        attack_loc.copy()
                                                        if hasattr(attack_loc, 'copy')
                                                        else np.array(attack_loc)
                                                    )
                                            print(
                                                f'\rStage2 expand Loc {loc_idx+1}/'
                                                f'{len(second_light_candidates_gt_diff)}: '
                                                f'Loss={loss_value:.4f}, Best={best_loss_stage2:.4f}, '
                                                f'Stage1={best_loss_stage1:.4f}',
                                                end='',
                                                flush=True,
                                            )
                                            if (
                                                best_loc2 is not None
                                                and (not rsa_max_gt_on_opposite)
                                                and cfg.attack.loss == 'eta'
                                                and loss_value <= -20.0
                                            ):
                                                stop_search_stage2 = True
                                                future_to_idx_loc2.clear()
                                        del result
                                        torch.cuda.empty_cache()
                                    try:
                                        next_idx, next_loc = next(loc_iter2)
                                        fut_new = executor2.submit(build_adv_stage2, next_loc)
                                        future_to_idx_loc2[fut_new] = (next_idx, next_loc)
                                    except StopIteration:
                                        pass
                        if best_loc2 is not None:
                            print(
                                f'\nStage2 expand found dual better than Stage1: '
                                f'{best_loss_stage1:.4f} -> {best_loss_stage2:.4f}'
                            )

                if (
                    opposite_edge_mode
                    and best_loc2 is None
                    and len(second_light_candidates_gt_diff) > 0
                ):
                    # Do NOT force a second light when none improve the objective.
                    print(
                        '\nStage2: no scored second light better than Stage1; '
                        'skip opposite-edge forced fallback'
                    )

                print(
                    f'\n\nStage 2 completed - Best second light location: {best_loc2}, '
                    f'Loss: {best_loss_stage2:.4f}, Clean: {clean_loss_value:.4f}'
                )

                # Only keep the second light if dual is strictly better than Stage1 alone
                # (and Blind baseline when require_beat_baseline).
                accept_dual = best_loc2 is not None
                if accept_dual:
                    if rsa_max_gt_on_opposite:
                        accept_dual = best_loss_stage2 > best_loss_stage1
                        if require_beat_baseline and baseline_loss is not None:
                            accept_dual = accept_dual and (best_loss_stage2 > baseline_loss)
                    else:
                        accept_dual = best_loss_stage2 < best_loss_stage1
                        if require_beat_baseline and baseline_loss is not None:
                            accept_dual = accept_dual and (best_loss_stage2 < baseline_loss)

                if accept_dual:
                    best_attack_locs_pair = (best_loc1, best_loc2)
                    best_loss_value = best_loss_stage2
                    msg = (
                        f'Stage2 accepted: dual improves Stage1 '
                        f'({best_loss_stage1:.4f} -> {best_loss_stage2:.4f})'
                    )
                    if baseline_loss is not None:
                        msg += f' and Blind ({baseline_loss:.4f})'
                    print(msg)
                else:
                    # Prefer Blind single light when baseline gate is on.
                    if (
                        require_beat_baseline
                        and baseline_loc_np is not None
                        and stage1_from_baseline
                    ):
                        best_attack_locs_pair = (best_loc1,)
                        best_loss_value = best_loss_stage1
                        print(
                            f'Stage2: keep Blind single light '
                            f'(no dual beat Blind={baseline_loss:.4f})'
                        )
                    else:
                        best_attack_locs_pair = (best_loc1,)
                        best_loss_value = best_loss_stage1
                        print(
                            f'Stage2: keep first light only '
                            f'(no dual beat Stage1={best_loss_stage1:.4f}'
                            + (
                                f' / Blind={baseline_loss:.4f}'
                                if baseline_loss is not None
                                else ''
                            )
                            + ')'
                        )
                # Multi-point extension of DPCS. Equation stays min attack loss
                # with fewer points preferred. A light is added only when it
                # strictly helps, except the coverage light required so that
                # both constrained edges carry at least one emitter.
                #   RSA edges = (B target, C compensation)
                #   ETA edges = (B target, A compensation)
                k_max_mp = int(getattr(cfg.attack.invisible_dual, 'multipoint_k_max', 2))
                edge_now = str(getattr(cfg.attack.invisible_dual, 'edge_pair', '')).lower()
                _native_pair = ('bc',) if cfg.attack.loss == 'rsa' else ('ab', 'ba')
                if (
                    k_max_mp > 2
                    and edge_now in _native_pair + ('ours', 'default', 'b+c', '')
                    and best_loc1 is not None
                    and best_attack_locs_pair is not None
                ):
                    from shapely.geometry import LineString as _LS, Point as _Pt

                    n_mp = int(getattr(cfg.attack.invisible_dual, 'multipoint_candidates', 40))
                    fh_mp = float(getattr(cfg.attack.invisible_dual, 'fixed_height', -1.84))
                    map_anns_mp = getattr(cfg.attack.invisible_dual, 'map_anns_json', None)
                    if not map_anns_mp:
                        map_anns_mp = f'dataset/nuscenes_map_anns_val_{cfg.attack.dataset}.json'
                    extra_mp = load_map_ann_boundaries(map_anns_mp, sample_token)
                    _tgt_mp = (
                        target_boundary_pts.detach().cpu().numpy()
                        if hasattr(target_boundary_pts, 'detach')
                        else np.asarray(target_boundary_pts)
                    )
                    roads_mp = resolve_roads_abc(
                        cfg.attack.loss,
                        diverge_boundary_pts,
                        reference_boundary_pts,
                        target_boundary_pts=_tgt_mp,
                        extra_boundaries=extra_mp,
                        first_light_xy=np.asarray(best_loc1[:2], dtype=np.float64),
                    )
                    selected_mp = [
                        np.asarray(p, dtype=np.float64).reshape(-1)[:3]
                        for p in best_attack_locs_pair
                    ]
                    sep_mp = max(float(min_light_distance), 3.0)

                    def _mp_loss(locs):
                        local_imgs = imgs.detach().cpu()
                        for loc in locs:
                            params = {
                                'position': loc,
                                'power': light_power,
                                'beam_angle': np.radians(40),
                            }
                            for cam_idx in range(6):
                                local_imgs = generate_invisible_light_blind(
                                    local_imgs, img_metas, params,
                                    img_norm_cfg, cam_idx, (img_h, img_w),
                                )
                        data['img'][0].data[0] = local_imgs
                        result_mp = model(return_loss=False, rescale=True, **data)
                        pred_mp = result_mp[0]['pts_bbox']['pts_3d'].to(device)
                        scores_mp = result_mp[0]['pts_bbox']['scores_3d']
                        labels_mp = result_mp[0]['pts_bbox']['labels_3d']
                        keep_mp = (scores_mp > show_score_thr) & (labels_mp == 2)
                        pred_mp = pred_mp[keep_mp]
                        matched = find_best_matching_boundary(
                            pred_mp, diverge_boundary_pts_tensor, device=device
                        )
                        if matched is None:
                            val = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                        else:
                            if matched[:, 1].max() > 0:
                                matched = matched[matched[:, 1] > 0]
                            if cfg.attack.loss == 'rsa':
                                val = chamfer_distance(
                                    matched, target_boundary_pts, device=device
                                ).detach().item()
                            else:
                                val = outward_inward_loss_interpolated(
                                    matched, diverge_boundary_pts_tensor,
                                    target_boundary_pts, reference_boundary_pts_tensor,
                                    visualize=False,
                                ).detach().item()
                        del result_mp
                        torch.cuda.empty_cache()
                        return float(val)

                    def _near_edge(xy, edge_xy):
                        return float(_LS(np.asarray(edge_xy)[:, :2]).distance(
                            _Pt(float(xy[0]), float(xy[1]))
                        ))

                    pair_mp = ('B', 'C') if cfg.attack.loss == 'rsa' else ('B', 'A')
                    counts_mp = {e: 0 for e in pair_mp}
                    for loc in selected_mp:
                        ds = {e: _near_edge(loc, roads_mp[e]) for e in pair_mp}
                        counts_mp[min(ds, key=ds.get)] += 1
                    current_mp = float(best_loss_value)
                    pools_mp = {
                        e: uniform_sample_polyline(
                            roads_mp[e], n_mp, height=fh_mp,
                            exclude_xy=best_loc1[:2], min_distance_m=sep_mp,
                        )
                        for e in pair_mp
                    }
                    print(
                        f'\n[multipoint] start k={len(selected_mp)} loss={current_mp:.4f} '
                        + 'cover ' + ' '.join(f'{e}={counts_mp[e]}' for e in pair_mp)
                        + f' (edges={pair_mp})'
                    )
                    while len(selected_mp) < k_max_mp:
                        missing = [e for e in pair_mp if counts_mp[e] == 0]
                        edges_try = missing if missing else list(pair_mp)
                        best_add = None
                        for edge_name in edges_try:
                            for loc in pools_mp[edge_name]:
                                if any(
                                    np.linalg.norm(loc[:2] - prev[:2]) < sep_mp
                                    for prev in selected_mp
                                ):
                                    continue
                                loss_try = _mp_loss(selected_mp + [loc])
                                if missing:
                                    if best_add is None or loss_try < best_add[2]:
                                        best_add = (edge_name, loc, loss_try, True)
                                elif loss_try < current_mp - 1e-4 and (
                                    best_add is None or loss_try < best_add[2]
                                ):
                                    best_add = (edge_name, loc, loss_try, False)
                        if best_add is None:
                            print('[multipoint] stop: no improving candidate')
                            break
                        edge_name, loc, loss_try, forced = best_add
                        if (not missing) and not (loss_try < current_mp - 1e-4):
                            break
                        selected_mp.append(np.asarray(loc, dtype=np.float64))
                        counts_mp[edge_name] += 1
                        print(
                            f'[multipoint] +Road {edge_name} '
                            f'k={len(selected_mp)} {current_mp:.4f} -> {loss_try:.4f}'
                            + (' (coverage)' if forced else '')
                        )
                        current_mp = loss_try
                        if forced and all(counts_mp[e] >= 1 for e in pair_mp):
                            # coverage satisfied; later lights must strictly help
                            missing = []
                    best_attack_locs_pair = tuple(selected_mp)
                    best_loss_value = current_mp
                    print(
                        f'[multipoint] done k={len(selected_mp)} loss={current_mp:.4f} '
                        + ' '.join(f'{e}={counts_mp[e]}' for e in pair_mp)
                    )
            else:
                # 如果第一阶段没找到有效点，使用clean result
                best_loss_value = clean_loss_value
                best_attack_locs_pair = None
        elif not search_combo:
            print(f'\nSkipping combo search for sample {sample_token}, using clean result directly...\n')
            best_loss_value = clean_loss_value
            best_attack_locs_pair = None
        else:
            # 贪心策略：先找第一个最优攻击点（和blind攻击一样），再找第二个点
            print(f'\n=== Stage 1: Finding first optimal attack location (like blind attack) ===')
            print(f'Searching {len(top_attack_locs)} candidate locations for first light...\n')
            
            # NOTE: parallelize adversarial image generation on CPU, keep model forward serial on GPU
            base_imgs_cpu = imgs.detach().cpu()
            max_workers = int(getattr(cfg.attack.invisible_dual, 'max_workers', 8))
            max_workers = max(1, min(max_workers, len(top_attack_locs)))

            best_loss_stage1 = float('inf')
            best_loc1 = None
            
            def build_adv_stage1(attack_loc):
                """CPU build: apply a single light to 6 cams, return CPU tensor."""
                local_imgs = base_imgs_cpu.clone()
                light_source_params = {
                    'position': attack_loc,
                    'power': light_power,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    local_imgs = generate_invisible_light_blind(
                        local_imgs, img_metas, light_source_params,
                        img_norm_cfg, cam_idx, (img_h, img_w)
                    )
                return local_imgs

            # Parallel CPU build, serial model forward
            processed = 0
            loc_iter = iter(enumerate(top_attack_locs))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx_loc = {}
                for _ in range(max_workers):
                    try:
                        loc_idx_init, loc_init = next(loc_iter)
                    except StopIteration:
                        break
                    fut = executor.submit(build_adv_stage1, loc_init)
                    future_to_idx_loc[fut] = (loc_idx_init, loc_init)

                stop_search_stage1 = False
                while future_to_idx_loc and not stop_search_stage1:
                    for fut in as_completed(list(future_to_idx_loc.keys())):
                        loc_idx, attack_loc = future_to_idx_loc.pop(fut)
                        processed += 1
                        try:
                            imgs_adv_cpu = fut.result()
                        except Exception as e:
                            print(f'\nStage1 build error at {loc_idx+1}: {e}')
                            imgs_adv_cpu = None

                        if imgs_adv_cpu is not None:
                            data['img'][0].data[0] = imgs_adv_cpu
                            result = model(return_loss=False, rescale=True, **data)

                            pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
                            scores_3d = result[0]['pts_bbox']['scores_3d']
                            labels_3d = result[0]['pts_bbox']['labels_3d']
                            keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                            pred_pts_3d = pred_pts_3d[keep]

                            diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                                pred_pts_3d, diverge_boundary_pts_tensor, device=device
                            )

                            if diverge_boundary_pts_pred_atk is None:
                                loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                            else:
                                if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                    diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                                        diverge_boundary_pts_pred_atk[:, 1] > 0
                                    ]
                                if cfg.attack.loss == 'rsa':
                                    loss_value = chamfer_distance(
                                        diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                                    ).detach().item()
                                elif cfg.attack.loss == 'eta':
                                    loss_value = outward_inward_loss_interpolated(
                                        diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                                        target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                                    ).detach().item()
                                else:
                                    raise ValueError(f'Unknown loss type: {cfg.attack.loss}')

                            if loss_value < best_loss_stage1:
                                best_loss_stage1 = loss_value
                                best_loc1 = attack_loc

                            progress_msg = (
                                f'\rStage1 Loc {loc_idx+1}/{len(top_attack_locs)}: '
                                f'Loss={loss_value:.4f}, Best={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
                            )
                            print(progress_msg, end='', flush=True)

                            # ETA: once we hit the "no boundary" success (-20), stop early
                            if cfg.attack.loss == 'eta' and loss_value <= -20.0:
                                stop_search_stage1 = True
                                future_to_idx_loc.clear()

                            del result
                            torch.cuda.empty_cache()

                        # keep pipeline filled
                        try:
                            next_idx, next_loc = next(loc_iter)
                            fut_new = executor.submit(build_adv_stage1, next_loc)
                            future_to_idx_loc[fut_new] = (next_idx, next_loc)
                        except StopIteration:
                            pass
            
            print(f'\n\nStage 1 completed - Best first light location: {best_loc1}, Loss: {best_loss_stage1:.4f}')
            
            # Stage 2: 固定第一个点，找第二个最优攻击点
            if best_loc1 is not None:
                print(f'\n=== Stage 2: Finding second optimal attack location (with first light fixed) ===')
                print(f'Searching {len(top_attack_locs)} candidate locations for second light...\n')
                
                best_loss = torch.tensor(best_loss_stage1, dtype=torch.float32, device=device)
                best_attack_locs_pair = (best_loc1, best_loc1)  # 初始化为两个相同点（至少和blind一样好）
                
                # 生成第一阶段的最优对抗图像作为基础（CPU）
                imgs_base_cpu = base_imgs_cpu.clone()
                light1_params = {
                    'position': best_loc1,
                    'power': light_power,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    imgs_base_cpu = generate_invisible_light_blind(
                        imgs_base_cpu, img_metas, light1_params, img_norm_cfg, cam_idx, (img_h, img_w)
                    )

                def build_adv_stage2(attack_loc2):
                    local_imgs = imgs_base_cpu.clone()
                    light2_params = {
                        'position': attack_loc2,
                        'power': light_power,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        local_imgs = generate_invisible_light_blind(
                            local_imgs, img_metas, light2_params, img_norm_cfg, cam_idx, (img_h, img_w)
                        )
                    return local_imgs
                
                # 遍历所有候选位置找第二个点
                stage2_candidates = []
                for loc in top_attack_locs:
                    if np.linalg.norm(best_loc1[:2] - loc[:2]) < 1e-6:
                        continue
                    stage2_candidates.append(loc)

                stage2_iter = iter(enumerate(stage2_candidates))
                processed2 = 0
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_idx_loc = {}
                    for _ in range(max_workers):
                        try:
                            loc_idx_init, loc2_init = next(stage2_iter)
                        except StopIteration:
                            break
                        fut = executor.submit(build_adv_stage2, loc2_init)
                        future_to_idx_loc[fut] = (loc_idx_init, loc2_init)

                    stop_search_stage2 = False
                    while future_to_idx_loc and not stop_search_stage2:
                        for fut in as_completed(list(future_to_idx_loc.keys())):
                            loc_idx, attack_loc2 = future_to_idx_loc.pop(fut)
                            processed2 += 1
                            try:
                                imgs_adv_cpu = fut.result()
                            except Exception as e:
                                print(f'\nStage2 build error at {loc_idx+1}: {e}')
                                imgs_adv_cpu = None

                            if imgs_adv_cpu is not None:
                                data['img'][0].data[0] = imgs_adv_cpu
                                result = model(return_loss=False, rescale=True, **data)

                                pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
                                scores_3d = result[0]['pts_bbox']['scores_3d']
                                labels_3d = result[0]['pts_bbox']['labels_3d']
                                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                                pred_pts_3d = pred_pts_3d[keep]

                                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                                    pred_pts_3d, diverge_boundary_pts_tensor, device=device
                                )

                                if diverge_boundary_pts_pred_atk is None:
                                    loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                                else:
                                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[
                                            diverge_boundary_pts_pred_atk[:, 1] > 0
                                        ]
                                    if cfg.attack.loss == 'rsa':
                                        loss_value = chamfer_distance(
                                            diverge_boundary_pts_pred_atk, target_boundary_pts, device=device
                                        ).detach().item()
                                    elif cfg.attack.loss == 'eta':
                                        loss_value = outward_inward_loss_interpolated(
                                            diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor,
                                            target_boundary_pts, reference_boundary_pts_tensor, visualize=False
                                        ).detach().item()
                                    else:
                                        raise ValueError(f'Unknown loss type: {cfg.attack.loss}')

                                if loss_value < best_loss.item():
                                    best_loss = torch.tensor(loss_value, dtype=torch.float32, device=device)
                                    best_attack_locs_pair = (best_loc1, attack_loc2)

                                progress_msg = (
                                    f'\rStage2 Loc {loc_idx+1}/{len(stage2_candidates)}: '
                                    f'Loss={loss_value:.4f}, Best={best_loss.item():.4f}, Stage1={best_loss_stage1:.4f}'
                                )
                                print(progress_msg, end='', flush=True)

                                if cfg.attack.loss == 'eta' and loss_value <= -20.0:
                                    stop_search_stage2 = True
                                    future_to_idx_loc.clear()

                                del result
                                torch.cuda.empty_cache()

                            try:
                                next_idx, next_loc2 = next(stage2_iter)
                                fut_new = executor.submit(build_adv_stage2, next_loc2)
                                future_to_idx_loc[fut_new] = (next_idx, next_loc2)
                            except StopIteration:
                                pass
                
                print(f'\n\nStage 2 completed - Best dual light positions: Loc1={best_attack_locs_pair[0]}, Loc2={best_attack_locs_pair[1]}')
                print(f'Stage1 Loss: {best_loss_stage1:.4f}, Final Loss: {best_loss.item():.4f}, Improvement: {best_loss_stage1 - best_loss.item():.4f}')
            else:
                # 如果第一阶段没找到有效点，使用clean result
                best_loss = torch.tensor(clean_loss_value, dtype=torch.float32, device=device)
                best_attack_locs_pair = None
            
            # Print final summary for this sample
            best_loss_value = best_loss.detach().item()
            
            # Print final summary for this sample (already printed in stage 2)
            if best_attack_locs_pair is None:
                print(f'\n\nSample {sample_token} completed - Best loss: {best_loss_value:.4f} (using clean result)')
            else:
                print(f'\n\nSample {sample_token} completed - Best loss: {best_loss_value:.4f}')
                print(f'Best dual light positions: Loc1={best_attack_locs_pair[0]}, Loc2={best_attack_locs_pair[1]}')
        
        losses.append(best_loss_value)
        best_attack_locs[sample_token] = best_attack_locs_pair
        # Release best_loss tensor to avoid keeping GPU memory between samples
        del best_loss
        
        ''' Evaluation '''
        # Move all tensors to CPU helper function
        def move_to_cpu(obj):
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu()
            if isinstance(obj, dict):
                return {k: move_to_cpu(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(move_to_cpu(v) for v in obj)
            return obj

        # Re-apply best attack for evaluation
        if best_attack_locs_pair is not None:
            imgs_adv = imgs.clone().detach().to(device)
            light_positions = list(best_attack_locs_pair)
            for loc in light_positions:
                light_source_params = {
                    'position': loc,
                    'power': light_power,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    imgs_adv = generate_invisible_light_blind(
                        imgs_adv, img_metas, light_source_params,
                        img_norm_cfg, cam_idx, (img_h, img_w)
                    )

            # Save combined adversarial image (6 cams) like blind attack
            combined_adv_imgs = []
            for img_idx in range(6):
                img_adv_save = imgs_adv[0, img_idx].clone()
                img_adv_save = denormalize_img(img_adv_save, img_norm_cfg).permute(1, 2, 0)
                img_adv_save = img_adv_save.detach().cpu().numpy()
                img_adv_save = np.clip(img_adv_save, 0, 255).astype(np.uint8)
                img_adv_save = cv2.cvtColor(img_adv_save, cv2.COLOR_RGB2BGR)
                combined_adv_imgs.append(img_adv_save)
            row1 = np.hstack([combined_adv_imgs[2], combined_adv_imgs[0], combined_adv_imgs[1]])
            row2 = np.hstack([combined_adv_imgs[4], combined_adv_imgs[3], combined_adv_imgs[5]])
            combined_adv_imgs = np.vstack([row1, row2])
            adv_imgs_path = os.path.join(cams_dir, f'{sample_token}.png')
            cv2.imwrite(adv_imgs_path, combined_adv_imgs)
            print(f'Save adv images to: {adv_imgs_path}')
            
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            del imgs_adv
            result = model(return_loss=False, rescale=True, **data)
            result_cpu = move_to_cpu(result)
            del result
        else:
            # 如果 best_attack_locs_pair 是 None，直接使用 clean_result（已经是 CPU 版本）
            result_cpu = clean_result
        
        # clean_result 已经在前面移动到 CPU 了，这里直接使用
        clean_result_cpu = clean_result

        torch.cuda.empty_cache()

        # visualization (在添加到列表之前进行，使用 CPU 版本的数据)
        # Enable visualization if show is True or if out_dir is provided (for backward compatibility)
        if show or out_dir is not None:
            # 准备可视化所需的数据
            gt_data = (gt_bboxes_3d, gt_labels_3d)
            # Ensure we have valid results for visualization
            if len(clean_result_cpu) > 0 and len(result_cpu) > 0:
                try:
                    visualize_attack_results(
                        gt_data, clean_result_cpu[0], result_cpu[0], 
                        vis_seg_dir, sample_token,
                        pc_range, car_img, colors_plt, 
                        segment=target_boundary_pts.detach().cpu().numpy(), show_score_thr=show_score_thr
                    )
                    # 清理 matplotlib 缓存
                    import matplotlib
                    matplotlib.pyplot.close('all')
                    import gc
                    gc.collect()
                except Exception as e:
                    print(f'\nWarning: Failed to visualize results for sample {sample_token}: {e}')
                    print('Continuing without visualization...')

        results.extend(result_cpu)
        clean_results.extend(clean_result_cpu)
        
        # save ground truth map for planning
        gt_bboxes = [bbox.tolist() for bbox in gt_bboxes_3d.fixed_num_sampled_points]
        gt_labels = [label.item() for label in gt_labels_3d]
        gt_data = {
            'bboxes': gt_bboxes,
            'labels': gt_labels
        }
        with open(os.path.join(gt_dir, f'{sample_token}.json'), 'w') as f:
            json.dump(gt_data, f)

        # 可视化后再释放 boundary / target 张量（visualize 需要 target_boundary_pts）
        del diverge_boundary_pts_tensor, reference_boundary_pts_tensor
        if cfg.attack.loss == 'rsa' or cfg.attack.loss == 'eta':
            del target_boundary_pts
        torch.cuda.empty_cache()
        
        # 定期清理内存，避免累积
        if (i + 1) % 10 == 0:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        
        prog_bar.update()
    
    def _ser_loc_pair(v):
        if v is None:
            return None
        if isinstance(v, (tuple, list)):
            return [_ser_loc_pair(x) for x in v]
        if hasattr(v, 'tolist'):
            return v.tolist()
        return v

    per_rows = []
    for ti, cl, at in zip(sample_tokens_order, clean_losses, losses):
        row = {
            'sample_token': ti,
            'clean_rsa_chamfer': float(cl),
            'attack_rsa_chamfer': float(at),
        }
        if ti in best_attack_locs:
            row['attack_lights_xyz'] = _ser_loc_pair(best_attack_locs[ti])
        per_rows.append(row)
    with open(os.path.join(attack_dir, 'per_sample_rsa.json'), 'w', encoding='utf-8') as f:
        json.dump(per_rows, f, indent=2)
    print(f'[Attack] Wrote per-sample RSA metrics: {attack_dir}/per_sample_rsa.json')

    return results, clean_results
