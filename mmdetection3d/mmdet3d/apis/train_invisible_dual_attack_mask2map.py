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
    visualize_attack_results
)
from attack_toolkit.src.utils.utils_blind_attack import calculate_combined_score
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
    # Assume script is in mmdetection3d/mmdet3d/apis/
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
    for i, data in enumerate(data_loader):
        
        ''' debug '''
        sample_token = data['img_metas'][0].data[0][0]['sample_idx']
        # print(f'sample_token: {sample_token}')
        
        ''' data init '''
        # data: dict, keys: ['img', 'img_metas', 'gt_bboxes_3d', 'gt_labels_3d']
        imgs = data['img'][0].data[0]  # shape (1, 6, 3, 480, 800), ori_shape (450, 800, 3)
        img_metas = data['img_metas'][0].data[0][0]
        
        ### image related ###
        img_h, img_w, img_c = img_metas['img_shape'][0]  # (h, w, c)
        img_shape = (3, img_h, img_w)  # (c, h, w)
        ori_h, ori_w, _ = img_metas['ori_shape'][0]  # (h, w, c)
        ori_img_shape = (3, ori_h, ori_w)  # (c, h, w)
        
        img_norm_cfg = img_metas['img_norm_cfg']
        
        # Get transformation matrices if available
        lidar2img = torch.tensor(img_metas.get('lidar2img', []), dtype=torch.float32).to(device) if 'lidar2img' in img_metas else None
        lidar2global = img_metas.get('lidar2global', None)
        global2img = img_metas.get('global2img', None)
        
        # If global2img is not available, compute it from lidar2img and lidar2global
        if global2img is None and lidar2img is not None and lidar2global is not None:
            # Compute global2img for each camera: global2img = lidar2img @ inv(lidar2global)
            lidar2global_tensor = torch.tensor(lidar2global, dtype=torch.float32).to(device)
            global2lidar = torch.inverse(lidar2global_tensor)
            global2img = []
            for cam_idx in range(6):
                if cam_idx < len(lidar2img):
                    global2img_cam = lidar2img[cam_idx] @ global2lidar
                    global2img.append(global2img_cam.cpu().numpy())
                else:
                    # Fallback: use identity if camera not available
                    global2img.append(np.eye(4, dtype=np.float32))
            img_metas['global2img'] = global2img
        ### image related ###
        
        ### map related ###
        gt_bboxes_3d = data['gt_bboxes_3d'].data[0][0]  # lidarinstancelines object
        gt_labels_3d = data['gt_labels_3d'].data[0][0]  # tensor
            
        # load road boundary data from the pre-processed JSON file
        # Fix path: use absolute path based on project root
        dataset_dir = os.path.join(project_root, 'dataset')
        scene_data_path = os.path.join(dataset_dir, f'scenes_{cfg.attack.dataset}', f'{sample_token}.json')
        
        # Check if scene data file exists
        if not os.path.exists(scene_data_path):
            print(f'\nWarning: Scene data file not found: {scene_data_path}')
            print(f'  Skipping attack for this sample, using clean result only')
            # Skip attack, use clean result
            with torch.no_grad():
                try:
                    clean_result = model(return_loss=False, rescale=True, **data)
                except Exception as e:
                    print(f'  Error during clean inference: {e}')
                    prog_bar.update()
                    continue
                
                # Mask2Map may return tuple: (prev_bev, bbox_list) or just bbox_list
                # bbox_list is a list of dicts: [{'pts_bbox': {...}}]
                # Handle both tuple and list returns
                if isinstance(clean_result, tuple) and len(clean_result) == 2:
                    _, clean_bbox_list = clean_result
                    # Extract pts_bbox from bbox_list
                    clean_bbox_results = [item['pts_bbox'] for item in clean_bbox_list if 'pts_bbox' in item]
                elif isinstance(clean_result, list) and len(clean_result) > 0 and isinstance(clean_result[0], dict) and 'pts_bbox' in clean_result[0]:
                    # Already in bbox_list format: [{'pts_bbox': {...}}]
                    clean_bbox_results = [item['pts_bbox'] for item in clean_result if 'pts_bbox' in item]
                else:
                    # Fallback: assume it's already bbox_results format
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
                results.extend(clean_bbox_results_cpu)
                clean_results.extend(clean_bbox_results_cpu)
                prog_bar.update()
                continue
        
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
            centerline_path = os.path.join(dataset_dir, f'diverge_route_centerlines_{cfg.attack.dataset}', f'{sample_token}.json')
            with open(centerline_path, 'r') as f:
                diverge_route_centerlines = json.load(f)
            target_boundary_pts = torch.tensor(diverge_route_centerlines).to(device)  # (20, 2)
        ### attack related ###
        
        
        ''' inference wo attack '''
        with torch.no_grad():
            # forward - Mask2Map likely returns (prev_bev, bbox_results) similar to MapTR/MGMap
            try:
                clean_result = model(return_loss=False, rescale=True, **data)
            except RuntimeError as e:
                error_str = str(e)
                if 'selected index k out of range' in error_str or 'topk' in error_str.lower():
                    print(f'\nTopK error during clean forward pass for sample {sample_token}: {e}')
                    print('This may be due to bbox_coder max_num configuration mismatch.')
                    print('Skipping this sample and continuing...')
                    prog_bar.update()
                    continue
                elif 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                    print(f'\nCUDA error during clean forward pass for sample {sample_token}: {e}')
                    print('This may be due to model/checkpoint mismatch. Skipping this sample...')
                    prog_bar.update()
                    continue
                else:
                    raise
            except Exception as e:
                # Catch any other unexpected errors
                error_str = str(e)
                print(f'\nUnexpected error during clean forward pass for sample {sample_token}: {e}')
                print('Skipping this sample and continuing...')
                prog_bar.update()
                continue
            
            # Mask2Map may return tuple: (prev_bev, bbox_list) or just bbox_list
            # bbox_list is a list of dicts: [{'pts_bbox': {...}}]
            # Handle both tuple and list returns
            if isinstance(clean_result, tuple) and len(clean_result) == 2:
                _, clean_bbox_list = clean_result
                # Extract pts_bbox from bbox_list
                clean_bbox_results = [item['pts_bbox'] for item in clean_bbox_list if 'pts_bbox' in item]
            elif isinstance(clean_result, list) and len(clean_result) > 0 and isinstance(clean_result[0], dict) and 'pts_bbox' in clean_result[0]:
                # Already in bbox_list format: [{'pts_bbox': {...}}]
                clean_bbox_results = [item['pts_bbox'] for item in clean_result if 'pts_bbox' in item]
            else:
                # Fallback: assume it's already bbox_results format
                clean_bbox_results = clean_result if isinstance(clean_result, list) else [clean_result]
            
            # Move clean_result to CPU immediately to avoid CUDA issues
            def move_to_cpu(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.detach().cpu()
                if isinstance(obj, dict):
                    return {k: move_to_cpu(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return type(obj)(move_to_cpu(v) for v in obj)
                return obj
            
            clean_bbox_results_cpu = move_to_cpu(clean_bbox_results)
            
            # calculate clean loss
            # Handle Mask2Map output format
            # clean_bbox_results is already extracted pts_bbox dicts from bbox_list
            if len(clean_bbox_results) == 0 or 'pts_3d' not in clean_bbox_results[0]:
                print(f'\nWarning: No valid predictions for sample {sample_token}')
                clean_loss_value = 20.0
                clean_losses.append(clean_loss_value)
                if eval_only:
                    results.extend(clean_bbox_results_cpu)
                    clean_results.extend(clean_bbox_results_cpu)
                prog_bar.update()
                continue
                
            pred_pts_3d = clean_bbox_results[0]['pts_3d'].to(device)  # (N, M, 2)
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
                    print('Using default loss value of 20.0')
                    clean_loss = torch.tensor(20, dtype=torch.float32, device=device)
            
            clean_loss_value = clean_loss.detach().item()
            clean_losses.append(clean_loss_value)
            # Release clean loss tensor to avoid holding GPU memory
            del clean_loss
            torch.cuda.empty_cache()
            # print(f'\nClean loss: {clean_loss_value:.4f}')
        
        # If eval_only mode, skip attack and use clean result
        if eval_only:
            print(f'\nEval-only mode: Skipping attack for sample {sample_token}, using clean result')
            best_loss_value = clean_loss_value
            best_attack_locs_pair = None
            losses.append(best_loss_value)
            best_attack_locs[sample_token] = best_attack_locs_pair
            results.extend(clean_bbox_results_cpu)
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
        max_light_distance = cfg.attack.invisible_dual.max_light_distance
        ### attack settings ###
        
        ### attack location generation ###
        # sample attack locations densely along the boundary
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
            # sample heights evenly from [-1.84, 0]
            heights = np.linspace(-1.84, 0, locs_height_num)
            for height in heights:
                attack_loc_3d = np.append(attack_loc, height)
                
                # Calculate physical feasibility score
                combined_score = calculate_combined_score(attack_loc_3d, img_metas, asymmetry_anchors, max_beam_angle=np.radians(40))
                
                # Store point with its feasibility score
                attack_loc_candidates.append((attack_loc_3d, combined_score))
        
        # Sort by feasibility and take top candidates
        attack_loc_candidates.sort(key=lambda x: x[1], reverse=True)
        top_attack_locs = np.array([p for p, _ in attack_loc_candidates[:total_locs]])
        
        # Note: Using greedy strategy - no need to pre-generate combinations
        # Stage 1: Find best first light (like blind attack)
        # Stage 2: Find best second light with first light fixed
        ### attack location generation ###
        
        
        ''' Attack '''
        if cfg.attack.loss in ['rsa', 'eta']:
            best_loss = torch.tensor(1e10, dtype=torch.float32, device=device)
        else:
            raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
        best_attack_locs_pair = None
        
        # 检查是否搜索combo，如果不搜索则直接使用clean result
        search_combo = getattr(cfg.attack.invisible_dual, 'search_combo', True)
        
        if not search_combo:
            print(f'\nSkipping combo search for sample {sample_token}, using clean result directly...\n')
            best_loss = torch.tensor(clean_loss_value, dtype=torch.float32, device=device)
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
            
            # Initialize CUDA error flag for this sample
            cuda_error_occurred = False
            
            def build_adv_stage1(attack_loc):
                """CPU build: apply a single light to 6 cams, return CPU tensor."""
                local_imgs = base_imgs_cpu.clone()
                light_source_params = {
                    'position': attack_loc,
                    'power': 3000.0,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    local_imgs = generate_invisible_light_blind(
                        local_imgs, img_metas, light_source_params,
                        img_norm_cfg, cam_idx, (ori_h, ori_w)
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
                while future_to_idx_loc and not stop_search_stage1 and not cuda_error_occurred:
                    for fut in as_completed(list(future_to_idx_loc.keys())):
                        # Check if future is still in dict (might have been cleared) or CUDA error occurred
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
                                    print('CUDA state corrupted, skipping remaining attack locations for this sample...')
                                    cuda_error_occurred = True
                                    stop_search_stage1 = True
                                    # Clear remaining futures and exit immediately - don't touch CUDA anymore
                                    future_to_idx_loc.clear()
                                    # Don't try to delete result or call torch.cuda.empty_cache() as CUDA is corrupted
                                    break
                                else:
                                    raise
                            
                            if result is None or cuda_error_occurred:
                                continue
                            
                            # Mask2Map may return tuple: (prev_bev, bbox_list) or just bbox_list
                            # Handle both tuple and list returns
                            if isinstance(result, tuple) and len(result) == 2:
                                _, bbox_list = result
                                # Extract pts_bbox from bbox_list
                                bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                            elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict) and 'pts_bbox' in result[0]:
                                # Already in bbox_list format: [{'pts_bbox': {...}}]
                                bbox_results = [item['pts_bbox'] for item in result if 'pts_bbox' in item]
                            else:
                                # Fallback: assume it's already bbox_results format
                                bbox_results = result if isinstance(result, list) else [result]
                            
                            if len(bbox_results) == 0 or 'pts_3d' not in bbox_results[0]:
                                continue
                            
                            try:
                                # Handle Mask2Map output format
                                # bbox_results is already extracted pts_bbox dicts from bbox_list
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
                                    else:
                                        raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
                            except RuntimeError as e:
                                error_str = str(e)
                                if 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                                    print(f'\nCUDA error during Stage1 loss calculation at loc {loc_idx+1}: {e}')
                                    print('CUDA state corrupted, skipping remaining attack locations for this sample...')
                                    cuda_error_occurred = True
                                    stop_search_stage1 = True
                                    # Clear remaining futures to exit loop
                                    future_to_idx_loc.clear()
                                    break
                                else:
                                    raise
                            except (ZeroDivisionError, ValueError) as e:
                                # Handle division by zero or invalid values in loss calculation
                                print(f'\nError calculating loss at Stage1 loc {loc_idx+1}: {e}')
                                print('Using default loss value and continuing...')
                                loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                                if loss_value < best_loss_stage1:
                                    best_loss_stage1 = loss_value
                                    best_loc1 = attack_loc
                                progress_msg = (
                                    f'\rStage1 Loc {loc_idx+1}/{len(top_attack_locs)}: '
                                    f'Loss={loss_value:.4f} (error), Best={best_loss_stage1:.4f}, Clean={clean_loss_value:.4f}'
                                )
                                print(progress_msg, end='', flush=True)
                                continue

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
                                # Don't clear immediately - let current futures complete
                                # Mark to stop submitting new tasks

                            # Only clean up CUDA if no error occurred
                            if not cuda_error_occurred:
                                del result
                                torch.cuda.empty_cache()

                        # keep pipeline filled (only if not stopping and no CUDA error)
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
                # If Stage 1 didn't find a valid location, use clean loss
                if best_loc1 is None:
                    best_loss_stage1 = clean_loss_value
                    print(f'\n\nStage 1 completed - No valid location found, using clean loss: {best_loss_stage1:.4f}')
                else:
                    print(f'\n\nStage 1 completed - Best first light location: {best_loc1}, Loss: {best_loss_stage1:.4f}')
            
            # Stage 2: 固定第一个点，找第二个最优攻击点
            if best_loc1 is not None and not cuda_error_occurred:
                print(f'\n=== Stage 2: Finding second optimal attack location (with first light fixed) ===')
                print(f'Searching {len(top_attack_locs)} candidate locations for second light...\n')
                
                best_loss = torch.tensor(best_loss_stage1, dtype=torch.float32, device=device)
                best_attack_locs_pair = (best_loc1, best_loc1)  # 初始化为两个相同点（至少和blind一样好）
                
                # 生成第一阶段的最优对抗图像作为基础（CPU）
                imgs_base_cpu = base_imgs_cpu.clone()
                light1_params = {
                    'position': best_loc1,
                    'power': 3000.0,
                    'beam_angle': np.radians(40),
                }
                for cam_idx in range(6):
                    imgs_base_cpu = generate_invisible_light_blind(
                        imgs_base_cpu, img_metas, light1_params, img_norm_cfg, cam_idx, (ori_h, ori_w)
                    )

                def build_adv_stage2(attack_loc2):
                    local_imgs = imgs_base_cpu.clone()
                    light2_params = {
                        'position': attack_loc2,
                        'power': 3000.0,
                        'beam_angle': np.radians(40),
                    }
                    for cam_idx in range(6):
                        local_imgs = generate_invisible_light_blind(
                            local_imgs, img_metas, light2_params, img_norm_cfg, cam_idx, (ori_h, ori_w)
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
                    while future_to_idx_loc and not stop_search_stage2 and not cuda_error_occurred:
                        for fut in as_completed(list(future_to_idx_loc.keys())):
                            # Check if future is still in dict (might have been cleared) or CUDA error occurred
                            if fut not in future_to_idx_loc or cuda_error_occurred:
                                continue
                            loc_idx, attack_loc2 = future_to_idx_loc.pop(fut)
                            processed2 += 1
                            try:
                                imgs_adv_cpu = fut.result()
                            except Exception as e:
                                print(f'\nStage2 build error at {loc_idx+1}: {e}')
                                imgs_adv_cpu = None

                            if imgs_adv_cpu is not None and not cuda_error_occurred:
                                data['img'][0].data[0] = imgs_adv_cpu
                                result = None
                                try:
                                    result = model(return_loss=False, rescale=True, **data)
                                except RuntimeError as e:
                                    error_str = str(e)
                                    if 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                                        print(f'\nCUDA error during Stage2 attack at loc {loc_idx+1}: {e}')
                                        print('CUDA state corrupted, skipping remaining attack locations for this sample...')
                                        cuda_error_occurred = True
                                        stop_search_stage2 = True
                                        # Clear remaining futures to exit loop
                                        future_to_idx_loc.clear()
                                        break
                                    else:
                                        raise
                                
                                if result is None or cuda_error_occurred:
                                    continue
                                
                                # Mask2Map returns tuple: (prev_bev, bbox_list)
                                # bbox_list is a list of dicts: [{'pts_bbox': {...}}]
                                # Handle both tuple and single value returns
                                if isinstance(result, tuple) and len(result) == 2:
                                    _, bbox_list = result
                                    # Extract pts_bbox from bbox_list
                                    bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                                else:
                                    # Fallback: if not tuple, assume it's already bbox_results
                                    print(f'\nWarning: Mask2Map returned non-tuple result at Stage2 loc {loc_idx+1}, treating as bbox_results')
                                    bbox_results = result if isinstance(result, list) else [result]
                                
                                if len(bbox_results) == 0 or 'pts_bbox' not in bbox_results[0]:
                                    continue
                                
                                try:
                                    # Handle Mask2Map output format
                                    pred_pts_3d = bbox_results[0]['pts_bbox']['pts_3d'].to(device)
                                    scores_3d = bbox_results[0]['pts_bbox']['scores_3d']
                                    labels_3d = bbox_results[0]['pts_bbox']['labels_3d']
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
                                except RuntimeError as e:
                                    error_str = str(e)
                                    if 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                                        print(f'\nCUDA error during Stage2 loss calculation at loc {loc_idx+1}: {e}')
                                        print('CUDA state corrupted, skipping remaining attack locations for this sample...')
                                        cuda_error_occurred = True
                                        stop_search_stage2 = True
                                        # Clear remaining futures to exit loop
                                        future_to_idx_loc.clear()
                                        break
                                    else:
                                        raise
                                except (ZeroDivisionError, ValueError) as e:
                                    # Handle division by zero or invalid values in loss calculation
                                    print(f'\nError calculating loss at Stage2 loc {loc_idx+1}: {e}')
                                    print('Using default loss value and continuing...')
                                    loss_value = 20.0 if cfg.attack.loss == 'rsa' else -20.0
                                    if loss_value < best_loss.item():
                                        best_loss = torch.tensor(loss_value, dtype=torch.float32, device=device)
                                        best_attack_locs_pair = (best_loc1, attack_loc2)
                                    progress_msg = (
                                        f'\rStage2 Loc {loc_idx+1}/{len(stage2_candidates)}: '
                                        f'Loss={loss_value:.4f} (error), Best={best_loss.item():.4f}, Stage1={best_loss_stage1:.4f}'
                                    )
                                    print(progress_msg, end='', flush=True)
                                    continue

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
                                    # Don't clear immediately - let current futures complete
                                    # Mark to stop submitting new tasks

                                # Only clean up CUDA if no error occurred
                                if not cuda_error_occurred:
                                    del result
                                    torch.cuda.empty_cache()

                            # keep pipeline filled (only if not stopping and no CUDA error)
                            if not stop_search_stage2 and not cuda_error_occurred:
                                try:
                                    next_idx, next_loc2 = next(stage2_iter)
                                    fut_new = executor.submit(build_adv_stage2, next_loc2)
                                    future_to_idx_loc[fut_new] = (next_idx, next_loc2)
                                except StopIteration:
                                    pass
                
                if not cuda_error_occurred:
                    print(f'\n\nStage 2 completed - Best dual light positions: Loc1={best_attack_locs_pair[0]}, Loc2={best_attack_locs_pair[1]}')
                    print(f'Stage1 Loss: {best_loss_stage1:.4f}, Final Loss: {best_loss.item():.4f}, Improvement: {best_loss_stage1 - best_loss.item():.4f}')
                else:
                    print(f'\n\nStage 2 interrupted due to CUDA error - Using Stage1 result')
                    # Ensure best_loss is set to Stage1 value if Stage2 was interrupted
                    if best_loss is None or not hasattr(best_loss, 'item'):
                        best_loss = torch.tensor(best_loss_stage1, dtype=torch.float32, device=device)
                    best_attack_locs_pair = (best_loc1, best_loc1)  # Fallback to Stage1 result
            else:
                # 如果第一阶段没找到有效点或发生CUDA错误，使用clean result
                if best_loss is None or not hasattr(best_loss, 'item'):
                    best_loss = torch.tensor(clean_loss_value, dtype=torch.float32, device=device)
                best_attack_locs_pair = None
            
            # Print final summary for this sample
            if cuda_error_occurred:
                print(f'\n\nSample {sample_token} completed - Attack interrupted due to CUDA error, using clean loss: {clean_loss_value:.4f}')
                best_loss_value = clean_loss_value
                best_attack_locs_pair = None
            else:
                best_loss_value = best_loss.detach().item()
                if best_attack_locs_pair is None:
                    print(f'\n\nSample {sample_token} completed - Best loss: {best_loss_value:.4f} (using clean result)')
                else:
                    print(f'\n\nSample {sample_token} completed - Best loss: {best_loss_value:.4f}')
                    print(f'Best dual light positions: Loc1={best_attack_locs_pair[0]}, Loc2={best_attack_locs_pair[1]}')
        
        losses.append(best_loss_value)
        best_attack_locs[sample_token] = best_attack_locs_pair
        # Release best_loss tensor to avoid keeping GPU memory between samples
        del best_loss
        # 清理当前样本相关的临时变量
        del diverge_boundary_pts_tensor, reference_boundary_pts_tensor
        if cfg.attack.loss == 'rsa' or cfg.attack.loss == 'eta':
            del target_boundary_pts
        torch.cuda.empty_cache()
        
        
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
        if best_attack_locs_pair is not None and not cuda_error_occurred:
            imgs_adv = imgs.clone().detach().to(device)
            loc1, loc2 = best_attack_locs_pair
            
            light_source_params_1 = {
                'position': loc1,
                'power': 3000.0,
                'beam_angle': np.radians(40),
            }
            light_source_params_2 = {
                'position': loc2,
                'power': 3000.0,
                'beam_angle': np.radians(40),
            }
            
            for cam_idx in range(6):
                imgs_adv = generate_invisible_light_blind(
                    imgs_adv, img_metas, light_source_params_1, 
                    img_norm_cfg, cam_idx, (ori_h, ori_w)
                )
                imgs_adv = generate_invisible_light_blind(
                    imgs_adv, img_metas, light_source_params_2,
                    img_norm_cfg, cam_idx, (ori_h, ori_w)
                )

            # Save combined adversarial image (6 cams) like blind attack
            combined_adv_imgs = []
            for img_idx in range(6):
                img_adv_save = imgs_adv[0, img_idx].clone()
                img_adv_save = denormalize_img(img_adv_save, img_norm_cfg).permute(1, 2, 0)
                img_adv_save = img_adv_save[:ori_h, :ori_w, :]
                img_adv_save = cv2.cvtColor(img_adv_save.detach().cpu().numpy(), cv2.COLOR_RGB2BGR)
                combined_adv_imgs.append(img_adv_save)
            row1 = np.hstack([combined_adv_imgs[2], combined_adv_imgs[0], combined_adv_imgs[1]])
            row2 = np.hstack([combined_adv_imgs[4], combined_adv_imgs[3], combined_adv_imgs[5]])
            combined_adv_imgs = np.vstack([row1, row2])
            adv_imgs_path = os.path.join(cams_dir, f'{sample_token}.png')
            cv2.imwrite(adv_imgs_path, combined_adv_imgs)
            print(f'Save adv images to: {adv_imgs_path}')
            
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            del imgs_adv
            try:
                result = model(return_loss=False, rescale=True, **data)
                # Mask2Map returns tuple: (prev_bev, bbox_list)
                # bbox_list is a list of dicts: [{'pts_bbox': {...}}]
                # Handle both tuple and single value returns
                if isinstance(result, tuple) and len(result) == 2:
                    _, bbox_list = result
                    # Extract pts_bbox from bbox_list
                    bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                else:
                    # Fallback: if not tuple, assume it's already bbox_results
                    print(f'\nWarning: Mask2Map returned non-tuple result during final evaluation, treating as bbox_results')
                    bbox_results = result if isinstance(result, list) else [result]
                result_cpu = move_to_cpu(bbox_results)
                del result
            except RuntimeError as e:
                error_str = str(e)
                if 'CUDA' in error_str or 'illegal memory' in error_str.lower() or 'CUBLAS' in error_str:
                    print(f'\nCUDA error during final evaluation for sample {sample_token}: {e}')
                    print('Using clean result instead...')
                    result_cpu = clean_bbox_results_cpu
                else:
                    raise
        else:
            # 如果 best_attack_locs_pair 是 None 或发生CUDA错误，直接使用 clean_bbox_results_cpu
            result_cpu = clean_bbox_results_cpu

        torch.cuda.empty_cache()

        # visualization (在添加到列表之前进行，使用 CPU 版本的数据)
        if show:
            # 准备可视化所需的数据
            gt_data = (gt_bboxes_3d, gt_labels_3d)
            # Ensure we have valid results for visualization
            if len(clean_bbox_results_cpu) > 0 and len(result_cpu) > 0:
                visualize_attack_results(
                    gt_data, clean_bbox_results_cpu[0], result_cpu[0], 
                    vis_seg_dir, sample_token,
                    pc_range, car_img, colors_plt, 
                    segment=None, show_score_thr=show_score_thr
                )
            # 清理 matplotlib 缓存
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
        
        # 定期清理内存，避免累积
        if (i + 1) % 10 == 0:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        
        prog_bar.update()
    
    return results, clean_results
