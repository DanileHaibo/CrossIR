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
from mmdet3d.core import LiDARInstance3DBoxes

from attack_toolkit.src.utils.utils_attack import (
    setup_dirs, denormalize_img,
    get_asymmetry_anchors, get_target_boundary_pts, find_best_matching_boundary,
    sample_boundary_at_interval, generate_sampled_points,
    chamfer_distance, outward_inward_loss_interpolated,
    visualize_attack_results,
    find_optimal_light_positions_from_gt_diff,
    sample_second_light_candidates_along_opposite_lane_edge,
    sample_second_light_candidates_reference_second_curve,
    sample_second_light_candidates_by_attack_loss,
    load_map_ann_boundaries,
)
from attack_toolkit.src.utils.utils_blind_attack import (
    calculate_combined_score,
    stage1_feasibility_with_turn_bias,
)
from attack_toolkit.src.utils.utils_invisible_dual_attack import (
    generate_invisible_light_blind
)

np.set_printoptions(precision=3, suppress=True)


def single_gpu_attack_invisible_dual_mask2map(model,
                    data_loader,
                    cfg,
                    show=False,
                    out_dir=None,
                    show_score_thr=0.3,
                    eval_only=False):
    """Test Mask2Map model with single gpu using invisible light dual-point attack.

    This method tests Mask2Map model with single gpu and gives the 'show' option.
    By setting ``show=True``, it saves the visualization results under
    ``out_dir``.

    Args:
        model (nn.Module): Mask2Map model to be tested.
        data_loader (nn.Dataloader): Pytorch data loader.
        cfg (dict): Configuration dictionary containing attack parameters.
        show (bool): Whether to save viualization results.
            Default: True.
        out_dir (str): The path to save visualization results.
            Default: None.
        show_score_thr (float): Score threshold for visualization.
            Default: 0.3.
        eval_only (bool): If True, skip attack and only evaluate clean predictions.
            Default: False.

    Returns:
        tuple: (attack_results, clean_results) - Both are bbox_results format from Mask2Map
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
    
    # Get project root directory for dataset paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
    
    
    ''' loop '''
    results = []
    clean_results = []
    losses = []
    clean_losses = []
    best_attack_locs = {}
    
    model.eval()
    dataset = data_loader.dataset
    prog_bar = mmcv.ProgressBar(len(dataset))
    
    # Helper for dummy result
    def get_dummy_result():
        return {
            'boxes_3d': LiDARInstance3DBoxes(torch.tensor([], device='cpu'), box_dim=9),
            'scores_3d': torch.tensor([], device='cpu'),
            'labels_3d': torch.tensor([], device='cpu'),
            'pts_3d': torch.tensor([], device='cpu')
        }

    for i, data in enumerate(data_loader):
        
        ''' debug '''
        sample_token = data['img_metas'][0].data[0][0]['sample_idx']
        
        ''' data init '''
        imgs = data['img'][0].data[0]  # shape (1, 6, 3, 480, 800)
        img_metas = data['img_metas'][0].data[0][0]
        
        ### image related ###
        img_h, img_w, img_c = img_metas['img_shape'][0]
        ori_h, ori_w, _ = img_metas['ori_shape'][0]
        img_norm_cfg = img_metas['img_norm_cfg']
        
        # Get transformation matrices if available
        lidar2img = torch.tensor(img_metas.get('lidar2img', []), dtype=torch.float32).to(device) if 'lidar2img' in img_metas else None
        lidar2global = img_metas.get('lidar2global', None)
        global2img = img_metas.get('global2img', None)
        
        if global2img is None and lidar2img is not None and lidar2global is not None:
            lidar2global_tensor = torch.tensor(lidar2global, dtype=torch.float32).to(device)
            global2lidar = torch.inverse(lidar2global_tensor)
            global2img = []
            for cam_idx in range(6):
                if cam_idx < len(lidar2img):
                    global2img_cam = lidar2img[cam_idx] @ global2lidar
                    global2img.append(global2img_cam.cpu().numpy())
                else:
                    global2img.append(np.eye(4, dtype=np.float32))
            img_metas['global2img'] = global2img
        ### image related ###
        
        ### map related ###
        gt_bboxes_3d = data['gt_bboxes_3d'].data[0][0]
        gt_labels_3d = data['gt_labels_3d'].data[0][0]
            
        dataset_dir = os.path.join(project_root, 'dataset')
        scene_data_path = os.path.join(dataset_dir, f'scenes_{cfg.attack.dataset}', f'{sample_token}.json')
        
        if not os.path.exists(scene_data_path):
            print(f'\nWarning: Scene data file not found: {scene_data_path}')
            print(f'  Skipping attack for this sample, using clean result only')
            with torch.no_grad():
                try:
                    clean_result = model(return_loss=False, rescale=True, **data)
                except Exception as e:
                    print(f'  Error during clean inference: {e}')
                    results.append(get_dummy_result())
                    clean_results.append(get_dummy_result())
                    prog_bar.update()
                    continue
                
                if isinstance(clean_result, tuple) and len(clean_result) == 2:
                    _, clean_bbox_list = clean_result
                    clean_bbox_results = [item['pts_bbox'] for item in clean_bbox_list if 'pts_bbox' in item]
                elif isinstance(clean_result, list) and len(clean_result) > 0 and isinstance(clean_result[0], dict) and 'pts_bbox' in clean_result[0]:
                    clean_bbox_results = [item['pts_bbox'] for item in clean_result if 'pts_bbox' in item]
                else:
                    clean_bbox_results = clean_result if isinstance(clean_result, list) else [clean_result]
                
                def move_to_cpu(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.detach().cpu()
                    if isinstance(obj, dict):
                        return {k: move_to_cpu(v) for k, v in obj.items()}
                    if isinstance(obj, (list, tuple)):
                        return type(obj)(move_to_cpu(v) for v in obj)
                    return obj
                
                clean_bbox_results_cpu = move_to_cpu(clean_bbox_results)
                if len(clean_bbox_results_cpu) == 0:
                    clean_bbox_results_cpu = [get_dummy_result()]

                results.extend(clean_bbox_results_cpu)
                clean_results.extend(clean_bbox_results_cpu)
                prog_bar.update()
                continue
        
        with open(scene_data_path, 'r') as f:
            scene_label = json.load(f)
            
        left_boundary_pts = None
        right_boundary_pts = None
        for boundary in scene_label['map_elements']:
            if boundary['tag'] == 'left':
                left_boundary_pts = np.array(boundary['coordinates'])
            elif boundary['tag'] == 'right':
                right_boundary_pts = np.array(boundary['coordinates'])
        
        diverge_boundary_tag, _, _, _ = scene_label['diverge_boundary_tag']
        
        if diverge_boundary_tag == 'left':
            diverge_boundary_pts = left_boundary_pts
            reference_boundary_pts = right_boundary_pts
        else:
            diverge_boundary_pts = right_boundary_pts
            reference_boundary_pts = left_boundary_pts
        diverge_boundary_pts_tensor = torch.tensor(diverge_boundary_pts).to(device)
        reference_boundary_pts_tensor = torch.tensor(reference_boundary_pts).to(device)
                
        asymmetry_anchors = get_asymmetry_anchors(diverge_boundary_pts, reference_boundary_pts, CURVATURE_DIFF_THRESHOLD=0.1, top_k=5)
        asymmetry_anchors = np.hstack([asymmetry_anchors, np.ones((asymmetry_anchors.shape[0], 1)) * -1.84])
        ### map related ###
        
        ### attack related ###    
        if cfg.attack.loss == 'rsa':
            target_boundary_pts = get_target_boundary_pts(diverge_boundary_pts, reference_boundary_pts, diverge_boundary_tag, cfg.attack.dataset, step=5)
            target_boundary_pts = torch.tensor(target_boundary_pts).to(device)
        elif cfg.attack.loss == 'eta':
            centerline_path = os.path.join(dataset_dir, f'diverge_route_centerlines_{cfg.attack.dataset}', f'{sample_token}.json')
            with open(centerline_path, 'r') as f:
                diverge_route_centerlines = json.load(f)
            target_boundary_pts = torch.tensor(diverge_route_centerlines).to(device)
        ### attack related ###
        
        
        ''' inference wo attack '''
        clean_loss_value = 20.0
        clean_bbox_results_cpu = [get_dummy_result()]

        with torch.no_grad():
            try:
                clean_result = model(return_loss=False, rescale=True, **data)
            except Exception as e:
                print(f'\nUnexpected error during clean forward pass for sample {sample_token}: {e}')
                print('Skipping this sample and continuing...')
                results.append(get_dummy_result())
                clean_results.append(get_dummy_result())
                prog_bar.update()
                continue
            
            if isinstance(clean_result, tuple) and len(clean_result) == 2:
                _, clean_bbox_list = clean_result
                clean_bbox_results = [item['pts_bbox'] for item in clean_bbox_list if 'pts_bbox' in item]
            elif isinstance(clean_result, list) and len(clean_result) > 0 and isinstance(clean_result[0], dict) and 'pts_bbox' in clean_result[0]:
                clean_bbox_results = [item['pts_bbox'] for item in clean_result if 'pts_bbox' in item]
            else:
                clean_bbox_results = clean_result if isinstance(clean_result, list) else [clean_result]
            
            def move_to_cpu(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.detach().cpu()
                if isinstance(obj, dict):
                    return {k: move_to_cpu(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return type(obj)(move_to_cpu(v) for v in obj)
                return obj
            
            clean_bbox_results_cpu = move_to_cpu(clean_bbox_results)
            if len(clean_bbox_results_cpu) == 0:
                clean_bbox_results_cpu = [get_dummy_result()]
            
            if len(clean_bbox_results) == 0 or 'pts_3d' not in clean_bbox_results[0]:
                print(f'\nWarning: No valid predictions for sample {sample_token}')
                clean_loss_value = 20.0
                clean_losses.append(clean_loss_value)
                if eval_only:
                    results.extend(clean_bbox_results_cpu)
                    clean_results.extend(clean_bbox_results_cpu)
                prog_bar.update()
                continue
                
            pred_pts_3d = clean_bbox_results[0]['pts_3d'].to(device)
            scores_3d = clean_bbox_results[0]['scores_3d']
            labels_3d = clean_bbox_results[0]['labels_3d']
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
                
                try:
                    if cfg.attack.loss == 'rsa':
                        clean_loss = chamfer_distance(diverge_boundary_pts_pred_clean, target_boundary_pts, device=device)
                    elif cfg.attack.loss == 'eta':
                        clean_loss = outward_inward_loss_interpolated(diverge_boundary_pts_pred_clean, diverge_boundary_pts_tensor, target_boundary_pts, reference_boundary_pts_tensor, visualize=False)
                    else:
                        raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
                except (ZeroDivisionError, ValueError) as e:
                    print(f'\nError calculating clean loss for sample {sample_token}: {e}')
                    clean_loss = torch.tensor(20, dtype=torch.float32, device=device)
            
            clean_loss_value = clean_loss.detach().item()
            clean_losses.append(clean_loss_value)
            del clean_loss
            torch.cuda.empty_cache()
        
        if eval_only:
            print(f'\nEval-only mode: Skipping attack for sample {sample_token}')
            losses.append(clean_loss_value)
            best_attack_locs[sample_token] = None
            results.extend(clean_bbox_results_cpu)
            clean_results.extend(clean_bbox_results_cpu)
            
            gt_bboxes = [bbox.tolist() for bbox in gt_bboxes_3d.fixed_num_sampled_points]
            gt_labels = [label.item() for label in gt_labels_3d]
            gt_data = {
                'bboxes': gt_bboxes,
                'labels': gt_labels
            }
            with open(os.path.join(gt_dir, f'{sample_token}.json'), 'w') as f:
                json.dump(gt_data, f)
            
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
        use_gt_diff = getattr(cfg.attack.invisible_dual, 'use_gt_diff', False)
        
        if use_gt_diff:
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
                )
                diff_info = {}
                if cfg.attack.loss == 'rsa':
                    print(
                        f'Found {len(second_light_candidates)} second-light candidates on '
                        f'same-bend opposite edge (RSA: force reference to straight lane)'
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
            elif second_light_mode in ('reference_second_curve', 'ref_second_curve'):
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
                print(
                    f'Found {len(second_light_candidates)} second-light candidates on '
                    f'reference boundary high-curvature arc (second bend, away from fork); '
                    f'percentile={_pct}, fork_sep_m={_sep}'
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
            print(f'Stage 1: Will search for first light using blind attack method (along diverge boundary)')
            dense_attack_locs = sample_boundary_at_interval(diverge_boundary_pts, interval=sample_interval)
            
            if cfg.attack.invisible_dual.sample:
                all_attack_locs = dense_attack_locs.copy()
                for attack_loc in dense_attack_locs:
                    sampled_points = generate_sampled_points(attack_loc, sample_range, samples_per_loc, mode='random')
                    all_attack_locs = np.vstack([all_attack_locs, sampled_points])
            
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
            first_light_candidates = np.array([p for p, _ in attack_loc_candidates[:total_locs]])
            
            second_light_candidates_gt_diff = second_light_candidates
            top_attack_locs = first_light_candidates
            print(f'Stage 1: {len(top_attack_locs)} candidate positions for first light (blind method)')
            _s2 = (
                'RSA=same-bend opposite / ETA=opposite straight'
                if second_light_mode in ('attack_adaptive', 'rsa_eta_adaptive')
                else (
                    'opposite lane: RSA=max GT chamfer / ETA=min outward_inward'
                    if second_light_mode == 'opposite_edge_max_gt_chamfer'
                    else (
                        'reference second curve (edge bend, not lane center)'
                        if second_light_mode in ('reference_second_curve', 'ref_second_curve')
                        else 'along target boundary'
                    )
                )
            )
            print(
                f'Stage 2: {len(second_light_candidates_gt_diff)} candidate positions for second light ({_s2})\n'
            )
        else:
            dense_attack_locs = sample_boundary_at_interval(diverge_boundary_pts, interval=sample_interval)
            
            if cfg.attack.invisible_dual.sample:
                all_attack_locs = dense_attack_locs.copy()
                for attack_loc in dense_attack_locs:
                    sampled_points = generate_sampled_points(attack_loc, sample_range, samples_per_loc, mode='random')
                    all_attack_locs = np.vstack([all_attack_locs, sampled_points])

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
        
        
        ''' Attack '''
        if cfg.attack.loss in ['rsa', 'eta']:
            best_loss = torch.tensor(1e10, dtype=torch.float32, device=device)
        else:
            raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
        best_attack_locs_pair = None
        
        search_combo = getattr(cfg.attack.invisible_dual, 'search_combo', True)
        ablation_mode = getattr(cfg.attack.invisible_dual, 'ablation_mode', 'none')
        ablation_num_points = int(getattr(cfg.attack.invisible_dual, 'ablation_num_points', 2))
        if ablation_num_points < 1:
            ablation_num_points = 1
        
        if not search_combo:
            print(f'\nSkipping combo search for sample {sample_token}, using clean result directly...\n')
            best_loss = torch.tensor(clean_loss_value, dtype=torch.float32, device=device)
            best_loss_value = clean_loss_value
            best_attack_locs_pair = None
        elif use_gt_diff and 'second_light_candidates_gt_diff' in locals():
            print(f'\n=== Stage 1: Finding First Light Using Blind Attack Method ===')
            print(f'Searching {len(top_attack_locs)} candidate locations for first light...\n')
            
            base_imgs_cpu = imgs.detach().cpu()
            max_workers = int(getattr(cfg.attack.invisible_dual, 'max_workers', 1))
            max_workers = max(1, min(max_workers, len(top_attack_locs)))
            
            best_loss_stage1 = float('inf')
            best_loc1 = None
            cuda_error_occurred = False
            stage1_rankings = []
            
            def build_adv_stage1(attack_loc):
                local_imgs = base_imgs_cpu.clone()
                light_source_params = {
                    'position': attack_loc,
                    'power': 3000.0,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    # Use img_h, img_w
                    local_imgs = generate_invisible_light_blind(
                        local_imgs, img_metas, light_source_params,
                        img_norm_cfg, cam_idx, (img_h, img_w)
                    )
                return local_imgs
            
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
                while future_to_idx_loc and not stop_search_stage1 and not cuda_error_occurred:
                    for fut in as_completed(list(future_to_idx_loc.keys())):
                        if fut not in future_to_idx_loc or cuda_error_occurred:
                            continue
                        loc_idx, attack_loc = future_to_idx_loc.pop(fut)
                        processed += 1
                        try:
                            imgs_adv_cpu = fut.result()
                        except Exception as e:
                            print(f'\nStage1 build error at {loc_idx+1}: {e}')
                            imgs_adv_cpu = None
                        
                        if imgs_adv_cpu is not None:
                            data['img'][0].data[0] = imgs_adv_cpu
                            result = None
                            try:
                                result = model(return_loss=False, rescale=True, **data)
                            except RuntimeError as e:
                                error_str = str(e)
                                if 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                                    print(f'\nCUDA error during Stage1 attack at loc {loc_idx+1}: {e}')
                                    cuda_error_occurred = True
                                    stop_search_stage1 = True
                                    future_to_idx_loc.clear()
                                    break
                                else:
                                    raise
                            
                            if result is None or cuda_error_occurred:
                                continue
                            
                            if isinstance(result, tuple) and len(result) == 2:
                                _, bbox_list = result
                                bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                            elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict) and 'pts_bbox' in result[0]:
                                bbox_results = [item['pts_bbox'] for item in result if 'pts_bbox' in item]
                            else:
                                bbox_results = result if isinstance(result, list) else [result]
                            
                            if len(bbox_results) == 0 or 'pts_3d' not in bbox_results[0]:
                                continue
                            
                            try:
                                pred_pts_3d = bbox_results[0]['pts_3d'].to(device)
                                scores_3d = bbox_results[0]['scores_3d']
                                labels_3d = bbox_results[0]['labels_3d']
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
                            except Exception as e:
                                print(f'\nError calculating loss at Stage1 loc {loc_idx+1}: {e}')
                                loss_value = 20.0
                            
                            stage1_rankings.append((loss_value, attack_loc.copy()))
                            if loss_value < best_loss_stage1:
                                best_loss_stage1 = loss_value
                                best_loc1 = attack_loc
                            
                            progress_msg = (
                                f'\rStage1 Loc {loc_idx+1}/{len(top_attack_locs)}: '
                                f'Loss={loss_value:.4f}, Best={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
                            )
                            print(progress_msg, end='', flush=True)
                            
                            if not cuda_error_occurred:
                                del result
                                torch.cuda.empty_cache()
                        
                        if not stop_search_stage1 and not cuda_error_occurred:
                            try:
                                next_idx, next_loc = next(loc_iter)
                                fut_new = executor.submit(build_adv_stage1, next_loc)
                                future_to_idx_loc[fut_new] = (next_idx, next_loc)
                            except StopIteration:
                                pass
            
            if cuda_error_occurred:
                print(f'\n\nStage 1 interrupted due to CUDA error - Skipping Stage 2 for this sample')
                best_attack_locs_pair = None
                best_loss = torch.tensor(clean_loss_value, dtype=torch.float32, device=device)
            else:
                if best_loc1 is None:
                    best_loss_stage1 = clean_loss_value
                    print(f'\n\nStage 1 completed - No valid location found, using clean loss: {best_loss_stage1:.4f}')
                else:
                    print(f'\n\nStage 1 completed - Best first light location: {best_loc1}, Loss: {best_loss_stage1:.4f}, Clean: {clean_loss_value:.4f}')
            
            if best_loc1 is not None and not cuda_error_occurred and ablation_mode == 'independent_topk':
                k = max(1, ablation_num_points)
                force_fill_topk = bool(getattr(cfg.attack.invisible_dual, 'force_fill_topk', False))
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
                        3000.0
                        if idx_k < full_power_points
                        else 3000.0 * extra_power_scale
                    )
                    power_used.append(power_k)
                    light_k = {
                        'position': loc_k,
                        'power': power_k,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        imgs_topk = generate_invisible_light_blind(
                            imgs_topk, img_metas, light_k, img_norm_cfg, cam_idx, (img_h, img_w)
                        )
                data['img'][0].data[0] = imgs_topk.detach().cpu()
                result_topk = model(return_loss=False, rescale=True, **data)
                if isinstance(result_topk, tuple) and len(result_topk) == 2:
                    _, bbox_list = result_topk
                    bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                elif isinstance(result_topk, list) and len(result_topk) > 0 and isinstance(result_topk[0], dict) and 'pts_bbox' in result_topk[0]:
                    bbox_results = [item['pts_bbox'] for item in result_topk if 'pts_bbox' in item]
                else:
                    bbox_results = result_topk if isinstance(result_topk, list) else [result_topk]

                if len(bbox_results) == 0 or 'pts_3d' not in bbox_results[0]:
                    best_loss_value = clean_loss_value
                    best_attack_locs_pair = tuple(selected_locs)
                else:
                    pred_pts_3d = bbox_results[0]['pts_3d'].to(device)
                    scores_3d = bbox_results[0]['scores_3d']
                    labels_3d = bbox_results[0]['labels_3d']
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

            elif best_loc1 is not None and not cuda_error_occurred:
                second_light_mode_s2 = getattr(
                    cfg.attack.invisible_dual,
                    'second_light_mode',
                    'along_target_min_attack_loss',
                )
                if second_light_mode_s2 in ('attack_adaptive', 'rsa_eta_adaptive'):
                    ngoal = int(getattr(cfg.attack.invisible_dual, 'num_candidates_second_light', 400))
                    fh = float(getattr(cfg.attack.invisible_dual, 'fixed_height', -1.84))
                    map_anns = getattr(cfg.attack.invisible_dual, 'map_anns_json', None)
                    if not map_anns:
                        map_anns = f'dataset/nuscenes_map_anns_val_{cfg.attack.dataset}.json'
                    extra_boundaries = load_map_ann_boundaries(map_anns, sample_token)
                    second_light_candidates_gt_diff = sample_second_light_candidates_by_attack_loss(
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
                    )
                    print(
                        f'\n[attack_adaptive] Resampled Stage2 near L1: '
                        f'{len(second_light_candidates_gt_diff)} candidates '
                        f'(loss={cfg.attack.loss}, map_bounds={len(extra_boundaries)})'
                    )
                opposite_edge_mode = second_light_mode_s2 == 'opposite_edge_max_gt_chamfer'
                rsa_max_gt_on_opposite = opposite_edge_mode and cfg.attack.loss == 'rsa'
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
                        '(accept only if strictly better than Stage1) ==='
                    )
                print(
                    f'First light fixed: ({best_loc1[0]:.2f}, {best_loc1[1]:.2f}, {best_loc1[2]:.2f})'
                )
                print(
                    f'Searching {len(second_light_candidates_gt_diff)} candidate positions for second light...\n'
                )

                best_loc2 = None

                imgs_base_cpu = base_imgs_cpu.clone()
                light1_params = {
                    'position': best_loc1,
                    'power': 3000.0,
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
                        'power': 3000.0,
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
                    while future_to_idx_loc2 and not stop_search_stage2 and not cuda_error_occurred:
                        for fut in as_completed(list(future_to_idx_loc2.keys())):
                            if fut not in future_to_idx_loc2 or cuda_error_occurred:
                                continue
                            loc_idx, attack_loc = future_to_idx_loc2.pop(fut)
                            processed2 += 1
                            try:
                                imgs_adv_cpu = fut.result()
                            except Exception as e:
                                print(f'\nStage2 build error at {loc_idx+1}: {e}')
                                imgs_adv_cpu = None

                            if imgs_adv_cpu is not None:
                                data['img'][0].data[0] = imgs_adv_cpu
                                result = None
                                try:
                                    result = model(return_loss=False, rescale=True, **data)
                                except RuntimeError as e:
                                    error_str = str(e)
                                    if 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                                        print(f'\nCUDA error during Stage2 attack at loc {loc_idx+1}: {e}')
                                        cuda_error_occurred = True
                                        stop_search_stage2 = True
                                        future_to_idx_loc2.clear()
                                        break
                                    else:
                                        raise

                                if result is None or cuda_error_occurred:
                                    continue

                                if isinstance(result, tuple) and len(result) == 2:
                                    _, bbox_list = result
                                    bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                                else:
                                    bbox_results = result if isinstance(result, list) else [result]

                                if len(bbox_results) == 0 or 'pts_bbox' not in bbox_results[0]:
                                    continue

                                try:
                                    pred_pts_3d = bbox_results[0]['pts_bbox']['pts_3d'].to(device)
                                    scores_3d = bbox_results[0]['pts_bbox']['scores_3d']
                                    labels_3d = bbox_results[0]['pts_bbox']['labels_3d']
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
                                except Exception as e:
                                    print(f'\nError calculating loss at Stage2 loc {loc_idx+1}: {e}')
                                    loss_value = None if opposite_edge_mode else 20.0

                                if loss_value is not None:
                                    d12 = float(
                                        np.linalg.norm(
                                            np.asarray(attack_loc, dtype=np.float64)[:2]
                                            - np.asarray(best_loc1, dtype=np.float64)[:2]
                                        )
                                    )
                                    if d12 < min_light_distance:
                                        pass
                                    elif rsa_max_gt_on_opposite and loss_value > best_loss_stage2:
                                        best_loss_stage2 = loss_value
                                        best_loc2 = (
                                            attack_loc.copy()
                                            if hasattr(attack_loc, 'copy')
                                            else np.array(attack_loc)
                                        )
                                    elif (not rsa_max_gt_on_opposite) and loss_value < best_loss_stage2:
                                        best_loss_stage2 = loss_value
                                        best_loc2 = (
                                            attack_loc.copy()
                                            if hasattr(attack_loc, 'copy')
                                            else np.array(attack_loc)
                                        )

                                lv_str = 'n/a' if loss_value is None else f'{loss_value:.4f}'
                                progress_msg = (
                                    f'\rStage2 Loc {loc_idx+1}/{len(second_light_candidates_gt_diff)}: '
                                    f'Loss={lv_str}, Best={best_loss_stage2:.4f}, '
                                    f'Stage1={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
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

                                if not cuda_error_occurred:
                                    del result
                                    torch.cuda.empty_cache()

                            if not stop_search_stage2 and not cuda_error_occurred:
                                try:
                                    next_idx, next_loc2 = next(loc_iter2)
                                    fut_new = executor2.submit(build_adv_stage2, next_loc2)
                                    future_to_idx_loc2[fut_new] = (next_idx, next_loc2)
                                except StopIteration:
                                    pass

                if (
                    opposite_edge_mode
                    and best_loc2 is None
                    and len(second_light_candidates_gt_diff) > 0
                ):
                    print(
                        '\nStage2: no scored second light better than Stage1; '
                        'skip opposite-edge forced fallback'
                    )

                print(
                    f'\n\nStage 2 completed - Best second light location: {best_loc2}, '
                    f'Loss: {best_loss_stage2:.4f}, Clean: {clean_loss_value:.4f}'
                )

                accept_dual = best_loc2 is not None
                if accept_dual:
                    if rsa_max_gt_on_opposite:
                        accept_dual = best_loss_stage2 > best_loss_stage1
                    else:
                        accept_dual = best_loss_stage2 < best_loss_stage1

                if accept_dual:
                    best_attack_locs_pair = (best_loc1, best_loc2)
                    best_loss_value = best_loss_stage2
                    print(
                        f'Stage2 accepted: dual improves Stage1 '
                        f'({best_loss_stage1:.4f} -> {best_loss_stage2:.4f})'
                    )
                else:
                    best_attack_locs_pair = (best_loc1,)
                    best_loss_value = best_loss_stage1
                    print(
                        f'Stage2: keep first light only '
                        f'(no dual beat Stage1={best_loss_stage1:.4f})'
                    )
            else:
                best_loss_value = clean_loss_value if cuda_error_occurred or best_loc1 is None else best_loss_stage1
                best_attack_locs_pair = None if cuda_error_occurred or best_loc1 is None else (best_loc1,)
            
            if cuda_error_occurred:
                print(f'\n\nSample {sample_token} completed - Attack interrupted due to CUDA error, using clean loss: {clean_loss_value:.4f}')
            else:
                print(f'\n\nSample {sample_token} completed - Best loss: {best_loss_value:.4f}, Clean loss: {clean_loss_value:.4f}')
                if best_attack_locs_pair:
                    loc_str = ", ".join([f"Loc{i+1}={loc}" for i, loc in enumerate(best_attack_locs_pair)])
                    print(f'Best selected light positions: {loc_str}')
        else:
            # Fallback to original greedy strategy (simplified)
            best_loss_value = clean_loss_value
            best_attack_locs_pair = None
            print(f'\nSkipping non-GT-diff strategy for now (not implemented in this fix)')
        
        losses.append(best_loss_value)
        best_attack_locs[sample_token] = best_attack_locs_pair
        torch.cuda.empty_cache()
        
        
        ''' Evaluation '''
        result_cpu = clean_bbox_results_cpu
        if best_attack_locs_pair is not None and not cuda_error_occurred:
            imgs_adv = imgs.clone().detach().to(device)
            light_positions = list(best_attack_locs_pair)
            for loc in light_positions:
                light_source_params = {
                    'position': loc,
                    'power': 3000.0,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    imgs_adv = generate_invisible_light_blind(
                        imgs_adv, img_metas, light_source_params,
                        img_norm_cfg, cam_idx, (img_h, img_w)
                    )

            # Save combined adversarial image
            combined_adv_imgs = []
            for img_idx in range(6):
                img_adv_save = imgs_adv[0, img_idx].clone()
                img_adv_save = denormalize_img(img_adv_save, img_norm_cfg).permute(1, 2, 0)
                
                # Convert to numpy and uint8
                img_adv_save = img_adv_save.detach().cpu().numpy()
                img_adv_save = np.clip(img_adv_save, 0, 255).astype(np.uint8)
                
                img_adv_save = cv2.cvtColor(img_adv_save, cv2.COLOR_RGB2BGR)
                combined_adv_imgs.append(img_adv_save)
            row1 = np.hstack([combined_adv_imgs[2], combined_adv_imgs[0], combined_adv_imgs[1]])
            row2 = np.hstack([combined_adv_imgs[4], combined_adv_imgs[3], combined_adv_imgs[5]])
            combined_adv_imgs = np.vstack([row1, row2])
            adv_imgs_path = os.path.join(cams_dir, f'{sample_token}.png')
            cv2.imwrite(adv_imgs_path, combined_adv_imgs)
            
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            del imgs_adv
            try:
                result = model(return_loss=False, rescale=True, **data)
                if isinstance(result, tuple) and len(result) == 2:
                    _, bbox_list = result
                    bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                else:
                    bbox_results = result if isinstance(result, list) else [result]
                result_cpu = move_to_cpu(bbox_results)
                if len(result_cpu) == 0:
                    result_cpu = [get_dummy_result()]
            except RuntimeError as e:
                print(f'\nError during final evaluation: {e}')
                result_cpu = clean_bbox_results_cpu

        torch.cuda.empty_cache()

        # visualization
        if show or out_dir is not None:
            gt_data = (gt_bboxes_3d, gt_labels_3d)
            if len(clean_bbox_results_cpu) > 0 and len(result_cpu) > 0:
                visualize_attack_results(
                    gt_data, clean_bbox_results_cpu[0], result_cpu[0], 
                    vis_seg_dir, sample_token,
                    pc_range, car_img, colors_plt, 
                    segment=target_boundary_pts.detach().cpu().numpy(), show_score_thr=show_score_thr
                )
            import matplotlib
            matplotlib.pyplot.close('all')
            import gc
            gc.collect()

        results.extend(result_cpu)
        clean_results.extend(clean_bbox_results_cpu)
        
        # save ground truth map for planning
        gt_bboxes = [bbox.tolist() for bbox in gt_bboxes_3d.fixed_num_sampled_points]
        gt_labels = [label.item() for label in gt_labels_3d]
        gt_data = {
            'bboxes': gt_bboxes,
            'labels': gt_labels
        }
        with open(os.path.join(gt_dir, f'{sample_token}.json'), 'w') as f:
            json.dump(gt_data, f)
        
        if (i + 1) % 10 == 0:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        
        prog_bar.update()
    
    return results, clean_results
