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
from mmdet3d.core import LiDARInstance3DBoxes

from attack_toolkit.src.utils.utils_attack import (
    setup_dirs, denormalize_img,
    get_asymmetry_anchors, get_target_boundary_pts, find_best_matching_boundary,
    sample_boundary_at_interval, generate_sampled_points,
    chamfer_distance, outward_inward_loss_interpolated,
    visualize_attack_results
)
from attack_toolkit.src.utils.utils_blind_attack import (
    calculate_combined_score, generate_lens_flare
)

np.set_printoptions(precision=3, suppress=True)


def single_gpu_attack_camera_blind_mask2map(model,
                    data_loader,
                    cfg,
                    show=False,
                    out_dir=None,
                    show_score_thr=0.3,
                    eval_only=False):
    """Test Mask2Map model with single gpu using blind attack.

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
        tuple: (attack_results, clean_results)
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
    for i, data in enumerate(data_loader):
        
        ''' debug '''
        sample_token = data['img_metas'][0].data[0][0]['sample_idx']
        
        ''' data init '''
        imgs = data['img'][0].data[0]  # shape (1, 6, 3, 480, 800)
        img_metas = data['img_metas'][0].data[0][0]
        
        ### image related ###
        # Use runtime tensor size as source of truth for flare projection.
        # Some model pipelines may keep img_metas['img_shape'] inconsistent
        # with the actually forwarded tensor size.
        _, _, _, img_h, img_w = imgs.shape
        img_c = imgs.shape[2]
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
        
        # Helper for dummy result
        def get_dummy_result():
            return {
                'boxes_3d': LiDARInstance3DBoxes(torch.tensor([], device='cpu'), box_dim=9),
                'scores_3d': torch.tensor([], device='cpu'),
                'labels_3d': torch.tensor([], device='cpu'),
                'pts_3d': torch.tensor([], device='cpu')
            }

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
                    print(f'\nError calculating clean loss: {e}, using default 20.0')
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
        total_locs = cfg.attack.blind.total_locs
        sample_interval = cfg.attack.blind.sample_interval
        locs_height_num = cfg.attack.blind.locs_height_num
        
        samples_per_loc = cfg.attack.blind.samples_per_loc -1
        sample_range = cfg.attack.blind.sample_range
        ### attack settings ###
        
        ### attack location generation ###
        dense_attack_locs = sample_boundary_at_interval(diverge_boundary_pts, interval=sample_interval)
        
        if cfg.attack.blind.sample:
            all_attack_locs = dense_attack_locs.copy()
            for attack_loc in dense_attack_locs:
                sampled_points = generate_sampled_points(attack_loc, sample_range, samples_per_loc, mode='random')
                all_attack_locs = np.vstack([all_attack_locs, sampled_points])

        attack_loc_candidates = []
        for attack_loc in all_attack_locs:
            heights = np.linspace(-1.84, 0, locs_height_num)
            for height in heights:
                attack_loc_3d = np.append(attack_loc, height)
                combined_score = calculate_combined_score(attack_loc_3d, img_metas, asymmetry_anchors, max_beam_angle=np.radians(40))
                attack_loc_candidates.append((attack_loc_3d, combined_score))
        
        attack_loc_candidates.sort(key=lambda x: x[1], reverse=True)
        top_attack_locs = np.array([p for p, _ in attack_loc_candidates[:total_locs]])
        ### attack location generation ###
        
        
        ''' Attack '''
        if cfg.attack.loss in ['rsa', 'eta']:
            best_loss = 1e10
        else:
            raise ValueError(f'Unknown loss type: {cfg.attack.loss}')
        best_attack_loc = None
        
        print(f'\nSearching {len(top_attack_locs)} attack locations for sample {sample_token}...\n')
        
        for loc_idx, attack_loc in enumerate(top_attack_locs):
            
            # apply patch
            imgs_adv = imgs.clone().detach().to(device)
            
            flare_power = 1000.0 if cfg.attack.loss == 'eta' else 3000.0
            light_source_params = {
                'position': attack_loc,
                'power': flare_power,
                'beam_angle': np.radians(40),
            }
            for cam_idx in range(6):
                # Use img_h, img_w (augmented size) instead of ori_h, ori_w
                imgs_adv = generate_lens_flare(imgs_adv, img_metas, light_source_params, img_norm_cfg, cam_idx, (img_h, img_w))
            
            # forward
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            try:
                result = model(return_loss=False, rescale=True, **data)
            except RuntimeError as e:
                print(f'\nError during attack: {e}. Skipping location.')
                continue

            if isinstance(result, tuple) and len(result) == 2:
                _, bbox_list = result
                bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
            elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict) and 'pts_bbox' in result[0]:
                bbox_results = [item['pts_bbox'] for item in result if 'pts_bbox' in item]
            else:
                bbox_results = result if isinstance(result, list) else [result]
            
            if len(bbox_results) == 0 or 'pts_3d' not in bbox_results[0]:
                loss = torch.tensor(20, dtype=torch.float32, device=device)
            else:
                pred_pts_3d = bbox_results[0]['pts_3d'].to(device)
                scores_3d = bbox_results[0]['scores_3d']
                labels_3d = bbox_results[0]['labels_3d']
                keep = (scores_3d > show_score_thr) & (labels_3d == 2)
                pred_pts_3d = pred_pts_3d[keep]
                
                diverge_boundary_pts_pred_atk = find_best_matching_boundary(
                    pred_pts_3d,
                    diverge_boundary_pts_tensor,
                    device=device
                )
                
                if diverge_boundary_pts_pred_atk is None:
                    if cfg.attack.loss == 'rsa':
                        loss = torch.tensor(20, dtype=torch.float32, device=device)
                    elif cfg.attack.loss == 'eta':
                        loss = torch.tensor(-20, dtype=torch.float32, device=device)
                        best_loss = loss.item()
                        best_attack_loc = attack_loc
                        print(f'\rLocation {loc_idx+1}/{len(top_attack_locs)}: Loss={loss.item():.4f}, Best={best_loss:.4f}', end='', flush=True)
                        break
                else:
                    if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                        diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[diverge_boundary_pts_pred_atk[:, 1] > 0]  
                    
                    if cfg.attack.loss == 'rsa':
                        loss = chamfer_distance(diverge_boundary_pts_pred_atk, target_boundary_pts, device=device)
                    elif cfg.attack.loss == 'eta':
                        loss = outward_inward_loss_interpolated(diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor, target_boundary_pts, reference_boundary_pts_tensor, visualize=False)
            
            loss_val = loss.item()
            if loss_val < best_loss:
                best_loss = loss_val
                best_attack_loc = attack_loc
            
            print(f'\rLocation {loc_idx+1}/{len(top_attack_locs)}: Loss={loss_val:.4f}, Best={best_loss:.4f}, Clean={clean_loss_value:.4f}', end='', flush=True)
            del result
            torch.cuda.empty_cache()

        print(f'\n\nSample {sample_token} completed - Best loss: {best_loss:.4f}, Clean loss: {clean_loss_value:.4f}')
        
        losses.append(best_loss)
        
        ''' Evaluation '''
        result_cpu = clean_bbox_results_cpu # Default fallback
        if best_attack_loc is not None:
            imgs_adv = imgs.clone().detach().to(device)
            flare_power = 1000.0 if cfg.attack.loss == 'eta' else 3000.0
            light_source_params = {
                'position': best_attack_loc,
                'power': flare_power,
                'beam_angle': np.radians(40),
            }
            for cam_idx in range(6):
                # Use img_h, img_w
                imgs_adv = generate_lens_flare(imgs_adv, img_metas, light_source_params, img_norm_cfg, cam_idx, (img_h, img_w))
            
            data['img'][0].data[0] = imgs_adv.detach().cpu()
            
            # Save adv images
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
            
            del imgs_adv
            try:
                result = model(return_loss=False, rescale=True, **data)
                if isinstance(result, tuple) and len(result) == 2:
                    _, bbox_list = result
                    bbox_results = [item['pts_bbox'] for item in bbox_list if 'pts_bbox' in item]
                elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict) and 'pts_bbox' in result[0]:
                    bbox_results = [item['pts_bbox'] for item in result if 'pts_bbox' in item]
                else:
                    bbox_results = result if isinstance(result, list) else [result]
                result_cpu = move_to_cpu(bbox_results)
                if len(result_cpu) == 0:
                    result_cpu = [get_dummy_result()]
            except Exception as e:
                print(f"Error evaluating best attack: {e}")
                result_cpu = clean_bbox_results_cpu
        else:
            result_cpu = clean_bbox_results_cpu

        ''' Visualization '''
        if show or out_dir is not None:
            gt_data = (gt_bboxes_3d, gt_labels_3d)
            if len(clean_bbox_results_cpu) > 0 and len(result_cpu) > 0:
                visualize_attack_results(gt_data, clean_bbox_results_cpu[0], result_cpu[0], \
                    vis_seg_dir, f'{sample_token}', pc_range, car_img, colors_plt, segment=target_boundary_pts.detach().cpu().numpy(), show_score_thr=show_score_thr)
                import matplotlib
                matplotlib.pyplot.close('all')

        ''' save '''
        best_attack_locs[sample_token] = best_attack_loc.tolist() if best_attack_loc is not None else None
        
        results.extend(result_cpu)
        clean_results.extend(clean_bbox_results_cpu)
        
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
    
    with open(os.path.join(attack_dir, 'best_attack_locs.json'), 'w') as f:
        json.dump(best_attack_locs, f)

    return results, clean_results
