import cv2
import torch
import numpy as np

from attack_toolkit.src.utils.utils_attack import normalize_img, denormalize_img
from attack_toolkit.src.utils.utils_blind_attack import (
    apply_maptr_blind_lens_flare_bgr_u8,
    blend_lens_flare_into_denorm_rgb_hwc,
    calculate_combined_score,
    compute_lens_flare_blur_intensity,
    generate_lens_flare,
    get_camera_params,
    is_camera_affected,
    project_3d_to_2d,
)

# Optional GPU lens-flare path (see utils_blind_attack_gpu). Equivalent to the
# OpenCV reference to ~5e-6 in normalised space and ~50x faster on the cameras
# that actually receive the flare. Enabled only when MAPTR_GPU_FLARE=1 so that
# existing numbers remain reproducible.
import os as _os

if _os.environ.get('MAPTR_GPU_FLARE', '').strip().lower() in ('1', 'true', 'yes', 'on'):
    try:
        from attack_toolkit.src.utils.utils_blind_attack_gpu import (
            generate_lens_flare_gpu as generate_lens_flare  # noqa: F811
        )
        print('[flare] dual path: using GPU lens-flare (MAPTR_GPU_FLARE=1)')
    except Exception as _e:  # pragma: no cover
        print(f'[flare] dual path: GPU unavailable ({_e}); using CPU')


def blend_invisible_light_into_denorm_rgb_hwc(img_denorm_rgb_hwc, light_pos_2d, blur_radius, intensity, ori_h, ori_w):
    """与 Blind 白蓝 flare 一致（不再使用紫调）。"""
    return blend_lens_flare_into_denorm_rgb_hwc(
        img_denorm_rgb_hwc, light_pos_2d, blur_radius, intensity, ori_h, ori_w
    )


def apply_invisible_light_lens_flare_bgr_u8(img_bgr, cx, cy, distance, power=3000.0):
    """
    单张 BGR uint8 叠加与 Blind 相同的白蓝 lens flare。

    不含 3D 投影与 is_camera_affected；给定像素中心与等效 XY 距离即可。
    """
    ori_h, ori_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    lp = np.array([cx, cy], dtype=np.int32)
    lp[0] = int(np.clip(lp[0], 0, ori_w - 1))
    lp[1] = int(np.clip(lp[1], 0, ori_h - 1))
    blur_radius, intensity = compute_lens_flare_blur_intensity(
        distance, ori_h, ori_w, power=float(power)
    )
    out_rgb = blend_invisible_light_into_denorm_rgb_hwc(
        img_rgb, lp, blur_radius, intensity, ori_h, ori_w
    )
    return cv2.cvtColor(out_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)


def generate_invisible_light_blind(imgs, img_metas, light_source_params, img_norm_cfg, cam_idx, img_shape):
    """
    Dual 光效：与论文 Blind 相同的白蓝 lens flare（generate_lens_flare）。
    函数名保留以兼容现有 dual 调用点。
    """
    return generate_lens_flare(
        imgs, img_metas, light_source_params, img_norm_cfg, cam_idx, img_shape
    )


def calculate_dual_light_score(loc1, loc2, img_metas, divergent_points, 
                                min_distance=2.0, max_distance=10.0, 
                                max_beam_angle=np.radians(40)):
    """
    Calculate combined score for dual light source attack positions.
    
    This function evaluates the synergy between two light source positions,
    considering individual scores and their complementary effects.
    
    Args:
        loc1: First light source position [x, y, z]
        loc2: Second light source position [x, y, z]
        img_metas: Image metadata containing camera transforms
        divergent_points: Array of divergent boundary points
        min_distance: Minimum distance between two lights (meters)
        max_distance: Maximum distance between two lights (meters)
        max_beam_angle: Maximum beam angle for scoring
    
    Returns:
        float: Combined synergy score (higher = better dual attack position)
    """
    
    # Calculate distance between two light sources
    distance_2d = np.linalg.norm(loc1[:2] - loc2[:2])
    
    # Special case: if two points are identical (or very close), treat as single point attack
    # This ensures dual attack can at least match single point attack performance
    if distance_2d < 1e-6:  # Essentially the same point
        score1 = calculate_combined_score(loc1, img_metas, divergent_points, max_beam_angle)
        # Return double the single point score (two identical lights = stronger effect)
        return score1 * 2.0
    
    # Distance constraint: lights should be within reasonable range
    if distance_2d < min_distance or distance_2d > max_distance:
        return -1.0  # Invalid combination
    
    # Individual scores
    score1 = calculate_combined_score(loc1, img_metas, divergent_points, max_beam_angle)
    score2 = calculate_combined_score(loc2, img_metas, divergent_points, max_beam_angle)
    
    # Synergy score: prefer complementary angles
    # Get camera positions
    camera_positions = []
    ego2lidar = np.linalg.inv(img_metas['lidar2ego'])
    for camera2ego in img_metas['camera2ego']:
        camera_pos_ego = camera2ego[:3, 3]
        camera_pos_lidar = (ego2lidar @ np.append(camera_pos_ego, 1))[:3]
        camera_positions.append(camera_pos_lidar)
    
    # Calculate angle difference between two lights from camera perspective
    synergy_score = 0.0
    for cam_pos in camera_positions:
        # Vector from camera to light 1
        cam_to_light1 = loc1[:2] - cam_pos[:2]
        cam_to_light1_dir = cam_to_light1 / (np.linalg.norm(cam_to_light1) + 1e-6)
        
        # Vector from camera to light 2
        cam_to_light2 = loc2[:2] - cam_pos[:2]
        cam_to_light2_dir = cam_to_light2 / (np.linalg.norm(cam_to_light2) + 1e-6)
        
        # Angle between two light directions
        angle_diff = np.arccos(np.clip(np.dot(cam_to_light1_dir, cam_to_light2_dir), -1.0, 1.0))
        
        # Prefer complementary angles (30-90 degrees) for better coverage
        if np.pi / 6 <= angle_diff <= np.pi / 2:  # 30-90 degrees
            synergy_score += 1.0
        elif angle_diff < np.pi / 6:  # Too close
            synergy_score += 0.3
        else:  # Too far apart
            synergy_score += 0.5
    
    # Normalize synergy score by number of cameras
    synergy_score = synergy_score / len(camera_positions) if len(camera_positions) > 0 else 0.0
    
    # Combined score: individual scores + synergy
    total_score = score1 + score2 + synergy_score * 0.5
    
    return total_score


def generate_dual_light_combinations(candidate_locs, img_metas, divergent_points, 
                                     max_combinations=2000, min_distance=2.0, max_distance=10.0):
    """
    Generate and rank dual light source position combinations.
    
    Args:
        candidate_locs: Array of candidate light positions (N, 3)
        img_metas: Image metadata
        divergent_points: Divergent boundary points
        max_combinations: Maximum number of combinations to return
        min_distance: Minimum distance between lights
        max_distance: Maximum distance between lights
    
    Returns:
        List of tuples: [(loc1, loc2, score), ...] sorted by score
    """
    
    combinations = []
    
    # Generate all valid combinations (including same-point combinations for single-point equivalence)
    for i, loc1 in enumerate(candidate_locs):
        # Include same point (for single-point attack equivalence)
        if min_distance <= 0:  # Only if overlapping is allowed
            score = calculate_dual_light_score(
                loc1, loc1, img_metas, divergent_points,
                min_distance, max_distance
            )
            if score > 0:
                combinations.append((loc1, loc1, score))
        
        # Include different points
        for j, loc2 in enumerate(candidate_locs[i+1:], start=i+1):
            score = calculate_dual_light_score(
                loc1, loc2, img_metas, divergent_points,
                min_distance, max_distance
            )
            
            if score > 0:  # Valid combination
                combinations.append((loc1, loc2, score))
    
    # Sort by score (descending)
    combinations.sort(key=lambda x: x[2], reverse=True)
    
    # Return top combinations
    return combinations[:max_combinations]
