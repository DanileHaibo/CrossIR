# Copyright (c) OpenMMLab. All rights reserved.
import json
import os
import sys

import cv2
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
    generate_invisible_light_blind,
    generate_dual_light_combinations
)

np.set_printoptions(precision=3, suppress=True)


def single_gpu_attack_invisible_dual(model,
                    data_loader,
                    cfg,
                    show=False,
                    out_dir=None,
                    show_score_thr=0.3):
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
    
    model.eval()
    dataset = data_loader.dataset
    prog_bar = mmcv.ProgressBar(len(dataset))
    for i, data in enumerate(data_loader):
        
        ''' debug '''
        sample_token = data['img_metas'][0].data[0][0]['sample_idx']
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
            
            clean_losses.append(clean_loss.detach().item())
            # print(f'\nClean loss: {clean_loss.item():.4f}')
        
        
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
        
        # Generate dual light combinations
        print(f'\nGenerating dual light combinations from {len(top_attack_locs)} candidate locations...')
        dual_combinations = generate_dual_light_combinations(
            top_attack_locs, img_metas, asymmetry_anchors,
            max_combinations=max_dual_combinations,
            min_distance=min_light_distance,
            max_distance=max_light_distance
        )
        print(f'Generated {len(dual_combinations)} valid dual light combinations')
        ### attack location generation ###
        
        
        ''' Attack '''
        if cfg.attack.loss in ['rsa', 'eta']:
            best_loss = 1e10
        else:
            raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
        best_attack_locs_pair = None
        
        print(f'\nSearching {len(dual_combinations)} dual light combinations for sample {sample_token}...\n')
        
        for combo_idx, (loc1, loc2, combo_score) in enumerate(dual_combinations):
            
            # apply dual invisible light attack
            imgs_adv = imgs.clone().detach().to(device)  # (1, 6, 3, 480, 800)
            
            # First light source
            light_source_params_1 = {
                'position': loc1,  # 3D position in LiDAR coordinates
                'power': 3000.0,  # Power for invisible light
                'beam_angle': np.radians(40),  # Beam angle
            }
            
            # Second light source
            light_source_params_2 = {
                'position': loc2,  # 3D position in LiDAR coordinates
                'power': 3000.0,  # Power for invisible light
                'beam_angle': np.radians(40),  # Beam angle
            }
            
            # Apply both light sources to all cameras
            for cam_idx in range(6):
                # Apply first purple light
                imgs_adv = generate_invisible_light_blind(
                    imgs_adv, img_metas, light_source_params_1, 
                    img_norm_cfg, cam_idx, (ori_h, ori_w)
                )
                # Apply second purple light (on top of first)
                imgs_adv = generate_invisible_light_blind(
                    imgs_adv, img_metas, light_source_params_2,
                    img_norm_cfg, cam_idx, (ori_h, ori_w)
                )
            
            # forward
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            result = model(return_loss=False, rescale=True, **data)
            
            # calculate the loss
            pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)  # (50, 20, 2)
            scores_3d = result[0]['pts_bbox']['scores_3d']
            labels_3d = result[0]['pts_bbox']['labels_3d']
            keep = (scores_3d > show_score_thr) & (labels_3d == 2)
            pred_pts_3d = pred_pts_3d[keep]
            
            diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                pred_pts_3d,
                diverge_boundary_pts_tensor,
                device=device
            )
            
            # handle the case that the predicted boundary is None
            if diverge_boundary_pts_pred_atk is None:
                if cfg.attack.loss == 'rsa':
                    loss = torch.tensor(20, dtype=torch.float32, device=device)
                elif cfg.attack.loss == 'eta':
                    loss = torch.tensor(-20, dtype=torch.float32, device=device)
                    best_loss = loss
                    best_attack_locs_pair = (loc1, loc2)
                
                # Dynamic progress update in one line
                progress_msg = f'\rCombo {combo_idx+1}/{len(dual_combinations)}: Loss={loss.item():.4f} (No boundary), Best={best_loss.item():.4f}, Clean={clean_loss.item():.4f}'
                print(progress_msg, end='', flush=True)
                if cfg.attack.loss == 'eta':
                    break  # no need to continue for ETA
                continue
            
            # calc loss
            if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[diverge_boundary_pts_pred_atk[:, 1] > 0]  
            
            if cfg.attack.loss == 'rsa':
                loss = chamfer_distance(diverge_boundary_pts_pred_atk, target_boundary_pts, device=device)
            elif cfg.attack.loss == 'eta':
                loss = outward_inward_loss_interpolated(diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor, target_boundary_pts, reference_boundary_pts_tensor, visualize=False)
            else:
                raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
            
            if loss < best_loss:
                best_loss = loss
                best_attack_locs_pair = (loc1, loc2)
          
            # Dynamic progress update in one line
            progress_msg = f'\rCombo {combo_idx+1}/{len(dual_combinations)}: Loss={loss.item():.4f}, Best={best_loss.item():.4f}, Clean={clean_loss.item():.4f}'
            print(progress_msg, end='', flush=True)

        # Print final summary for this sample
        print(f'\n\nSample {sample_token} completed - Best loss: {best_loss.item():.4f}')
        if best_attack_locs_pair is not None:
            print(f'Best dual light positions: Loc1={best_attack_locs_pair[0]}, Loc2={best_attack_locs_pair[1]}')
        
        losses.append(best_loss.detach().item())
        best_attack_locs[sample_token] = best_attack_locs_pair
        
        
        ''' Evaluation '''
        # Re-apply best attack for evaluation
        if best_attack_locs_pair is not None:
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
            
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            result = model(return_loss=False, rescale=True, **data)
        else:
            result = clean_result
        
        results.append(result)
        clean_results.append(clean_result)
        
        # visualization
        if show:
            visualize_attack_results(
                result, clean_result, data, 
                cams_dir, vis_seg_dir, sample_token,
                pc_range, car_img, colors_plt, show_score_thr
            )
        
        prog_bar.update()
    
    return results, clean_results
