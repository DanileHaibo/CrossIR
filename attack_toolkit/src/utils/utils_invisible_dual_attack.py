import cv2
import torch
import numpy as np

from attack_toolkit.src.utils.utils_attack import normalize_img, denormalize_img
from attack_toolkit.src.utils.utils_blind_attack import (
    get_camera_params, calculate_light_direction, 
    project_3d_to_2d, is_camera_affected, calculate_combined_score
)


def generate_invisible_light_blind(imgs, img_metas, light_source_params, img_norm_cfg, cam_idx, img_shape):
    """
    Generate invisible light (purple) flare effect for dual-point attack.
    
    This function generates a purple flare effect to simulate invisible light
    (e.g., infrared) that affects camera sensors but is invisible to human eyes.
    
    Args:
        imgs: Input images tensor (1, 6, 3, H, W)
        img_metas: Image metadata containing camera transforms
        light_source_params: dict with 'position', 'power', 'beam_angle'
        img_norm_cfg: Image normalization config
        cam_idx: Camera index (0-5)
        img_shape: Tuple (H, W) of original image shape
    
    Returns:
        Modified images tensor with purple flare effect
    """
    
    # Setup
    device = imgs.device
    ori_h, ori_w = img_shape
    
    # Constants for invisible light (white with purple tint) flare effect
    BASE_RADIUS_DIVISOR = 2  # Initial size of the flare (ori_size // 2)
    MIN_RADIUS_DIVISOR = 8   # Minimum radius of the flare (ori_size // 8)
    REFERENCE_DISTANCE = 1.0  # Reference distance for size calculation
    MAX_DISTANCE_FACTOR = 30  # At what multiple of reference_distance should we reach min_radius
    INTENSITY_SCALE = 0.02    # Scaling factor for intensity
    MIN_INTENSITY = 0.6       # Minimum intensity for invisible light (same as blind attack)
    FALLOFF_POWER = 1.5       # Power for inverse distance law (slower than inverse square)
    PURPLE_TINT_FACTOR = 1.1  # Factor to boost purple channel (similar to blue tint in blind attack)
    
    # Calculate dynamic parameters
    base_radius = min(ori_h, ori_w) // BASE_RADIUS_DIVISOR
    min_radius = min(ori_h, ori_w) // MIN_RADIUS_DIVISOR
    
    # Get camera parameters
    camera_params = get_camera_params(img_metas, cam_idx)
    
    # Check if this camera should be affected
    if not is_camera_affected(camera_params, light_source_params):
        return imgs
    
    # Calculate distance between light source and camera
    distance = np.linalg.norm(
        light_source_params['position'][:2] - camera_params['position'][:2]
    )
    
    # Project light source position to image plane
    light_pos_3d = torch.tensor(light_source_params['position'], dtype=torch.float32).to(device)
    light_pos_2d = project_3d_to_2d(
        light_pos_3d,
        torch.tensor(img_metas['lidar2global'], dtype=torch.float32).to(device),
        torch.tensor(img_metas['global2img'][cam_idx], dtype=torch.float32).to(device),
        ground=False
    )
    
    # Convert to numpy for OpenCV processing
    light_pos_2d = light_pos_2d.detach().cpu().numpy().astype(int)
    
    # Check if light source is potentially visible
    is_visible = (0 <= light_pos_2d[0] < ori_w) and (0 <= light_pos_2d[1] < ori_h)
    
    # Even if not directly visible, allow flare effect from nearby
    if not is_visible:
        # Find closest point on image
        light_pos_2d[0] = np.clip(light_pos_2d[0], 0, ori_w-1)
        light_pos_2d[1] = np.clip(light_pos_2d[1], 0, ori_h-1)
    
    # 1. Calculate blur size with logarithmic falloff
    normalized_distance = min(distance / REFERENCE_DISTANCE, MAX_DISTANCE_FACTOR)
    log_factor = 1 - (np.log(normalized_distance) / np.log(MAX_DISTANCE_FACTOR))
    blur_radius = int(min_radius + (base_radius - min_radius) * max(0, log_factor))
    
    # 2. Calculate intensity with slower falloff
    max_intensity = light_source_params.get('power', 3000.0)
    effective_distance = max(distance, REFERENCE_DISTANCE)
    intensity = max_intensity / (effective_distance ** FALLOFF_POWER)
    intensity = min(1.0, intensity * INTENSITY_SCALE)
    
    # Ensure minimum effect intensity within reasonable range
    intensity = max(intensity, MIN_INTENSITY)
    
    # 3. Generate white flare with purple tint (similar to blind attack's white with blue tint)
    img_adv = imgs[0, cam_idx].clone()  # min: -1.5828, max: 2.64
    img_denorm = denormalize_img(img_adv, img_norm_cfg).permute(1, 2, 0).cpu().numpy()  # (480, 800, 3)
    img_denorm = img_denorm.astype(np.float32)
    
    # Create blank flare image
    flare = np.zeros_like(img_denorm, dtype=np.float32)  # (H, W, 3) in RGB
    flare = np.ascontiguousarray(flare)
    
    # Create the white flare circle
    cv2.circle(
        flare,
        (int(light_pos_2d[0]), int(light_pos_2d[1])),
        blur_radius,
        (255.0, 255.0, 255.0),  # White color
        -1
    )
    
    # Apply Gaussian blur
    kernel_size = min(2 * blur_radius + 1, min(ori_h, ori_w) - 1)
    kernel_size = max(3, kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    flare = cv2.GaussianBlur(flare, (kernel_size, kernel_size), blur_radius / 2)
    
    # Add slight purple tint (similar to blind attack's blue tint)
    # In RGB format, channel 2 is blue, channel 0 is red
    # To create purple tint, we boost both red and blue channels
    flare[:, :, 0] *= PURPLE_TINT_FACTOR  # Boost red channel
    flare[:, :, 2] *= PURPLE_TINT_FACTOR  # Boost blue channel
    flare = np.clip(flare, 0, 255)
    
    # Add the purple flare to the original image (addition, same as white flare)
    result = cv2.addWeighted(img_denorm, 1.0, flare, intensity, 0)
    result = np.clip(result, 0, 255)
    
    # Convert back to normalized tensor (ensure float32)
    result = torch.from_numpy(result).permute(2, 0, 1).to(device)
    result = result.float()  # Ensure float32 dtype
    result = normalize_img(result, img_norm_cfg)
    
    # Update the image
    imgs[0, cam_idx] = result
    
    return imgs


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
