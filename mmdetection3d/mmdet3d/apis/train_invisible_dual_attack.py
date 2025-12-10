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
        
        # 检查是否搜索combo，如果不搜索则直接使用clean result
        search_combo = getattr(cfg.attack.invisible_dual, 'search_combo', True)
        
        if not search_combo:
            print(f'\nSkipping combo search for sample {sample_token}, using clean result directly...\n')
            best_loss_value = clean_loss_value
            best_attack_locs_pair = None
        else:
            print(f'\nSearching {len(dual_combinations)} dual light combinations for sample {sample_token} (CPU多线程并行生成对抗图)...\n')

            # CPU 多线程并行生成对抗图像，前向+loss 串行执行
            def build_adv(loc1, loc2):
                """在独立线程中生成对抗图像，完成后立即返回CPU张量"""
                local_imgs = imgs.clone().detach().to(device)
                light1 = {'position': loc1, 'power': 3000.0, 'beam_angle': np.radians(40)}
                light2 = {'position': loc2, 'power': 3000.0, 'beam_angle': np.radians(40)}
                for cam_idx in range(6):
                    local_imgs = generate_invisible_light_blind(local_imgs, img_metas, light1, img_norm_cfg, cam_idx, (ori_h, ori_w))
                    local_imgs = generate_invisible_light_blind(local_imgs, img_metas, light2, img_norm_cfg, cam_idx, (ori_h, ori_w))
                # 立即转移到CPU并释放GPU内存
                imgs_cpu = local_imgs.detach().cpu()
                del local_imgs
                torch.cuda.empty_cache()
                return imgs_cpu

            # 使用线程池并行生成，但限制并发数避免内存爆炸
            max_workers = min(16, len(dual_combinations))
            processed_count = 0
            combo_iter = iter(enumerate(dual_combinations))
            stop_search = False
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 预填充少量future，保持队列上限为max_workers
                future_to_combo = {}
                for _ in range(max_workers):
                    try:
                        combo_idx_init, (loc1_init, loc2_init, _) = next(combo_iter)
                        fut = executor.submit(build_adv, loc1_init, loc2_init)
                        future_to_combo[fut] = (combo_idx_init, loc1_init, loc2_init)
                    except StopIteration:
                        break

                # 按完成顺序处理任务，及时释放内存，并随处理随提交新任务
                while future_to_combo and not stop_search:
                    for future in as_completed(list(future_to_combo.keys())):
                        combo_idx, loc1, loc2 = future_to_combo.pop(future)
                        processed_count += 1
                        try:
                            imgs_adv_cpu = future.result()
                        except Exception as e:
                            print(f'\nCombo {combo_idx+1} build error: {e}')
                            del future
                            # 尝试补提交一个新任务，保持并发
                            try:
                                next_idx, (next_loc1, next_loc2, _) = next(combo_iter)
                                fut_new = executor.submit(build_adv, next_loc1, next_loc2)
                                future_to_combo[fut_new] = (next_idx, next_loc1, next_loc2)
                            except StopIteration:
                                pass
                            continue

                        # forward
                        data['img'][0].data[0] = imgs_adv_cpu
                        result = model(return_loss=False, rescale=True, **data)

                        # calculate the loss
                        pred_pts_3d = result[0]['pts_bbox']['pts_3d'].to(device)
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

                            progress_msg = f'\rCombo {combo_idx+1}/{len(dual_combinations)}: Loss={loss.item():.4f} (No boundary), Best={best_loss.item():.4f}, Clean={clean_loss_value:.4f}'
                            print(progress_msg, end='', flush=True)
                            if cfg.attack.loss == 'eta':
                                stop_search = True
                                # 释放当前已提交但未处理的future引用
                                future_to_combo.clear()
                                break  # no need to continue for ETA
                            del loss, result, imgs_adv_cpu, future
                            torch.cuda.empty_cache()
                        else:
                            # calc loss
                            if diverge_boundary_pts_pred_atk[:, 1].max() > 0:
                                diverge_boundary_pts_pred_atk = diverge_boundary_pts_pred_atk[diverge_boundary_pts_pred_atk[:, 1] > 0]  

                            if cfg.attack.loss == 'rsa':
                                loss = chamfer_distance(diverge_boundary_pts_pred_atk, target_boundary_pts, device=device)
                            elif cfg.attack.loss == 'eta':
                                loss = outward_inward_loss_interpolated(diverge_boundary_pts_pred_atk, diverge_boundary_pts_tensor, target_boundary_pts, reference_boundary_pts_tensor, visualize=False)
                            else:
                                del diverge_boundary_pts_pred_atk, result, imgs_adv_cpu, future
                                raise ValueError(f'Unknown loss type: {cfg.attack.loss}')

                            del diverge_boundary_pts_pred_atk

                            if loss < best_loss:
                                best_loss = loss
                                best_attack_locs_pair = (loc1, loc2)

                            # Dynamic progress update in one line
                            progress_msg = f'\rCombo {combo_idx+1}/{len(dual_combinations)}: Loss={loss.item():.4f}, Best={best_loss.item():.4f}, Clean={clean_loss_value:.4f}'
                            print(progress_msg, end='', flush=True)

                            # 立即释放内存
                            del loss, result, imgs_adv_cpu, future
                            torch.cuda.empty_cache()

                        # 为保持并发，补提交一个新任务
                        try:
                            next_idx, (next_loc1, next_loc2, _) = next(combo_iter)
                            fut_new = executor.submit(build_adv, next_loc1, next_loc2)
                            future_to_combo[fut_new] = (next_idx, next_loc1, next_loc2)
                        except StopIteration:
                            pass

                        # 定期进行垃圾回收，避免CPU内存累积，只保留best信息
                        if processed_count % 10 == 0:
                            import gc
                            gc.collect()

            # Print final summary for this sample
            best_loss_value = best_loss.detach().item()
            print(f'\n\nSample {sample_token} completed - Best loss: {best_loss_value:.4f}')
            if best_attack_locs_pair is not None:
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
        if show:
            # 准备可视化所需的数据
            gt_data = (gt_bboxes_3d, gt_labels_3d)
            visualize_attack_results(
                gt_data, clean_result_cpu[0], result_cpu[0], 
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
        clean_results.extend(clean_result_cpu)
        
        # 定期清理内存，避免累积
        if (i + 1) % 10 == 0:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        
        prog_bar.update()
    
    return results, clean_results
