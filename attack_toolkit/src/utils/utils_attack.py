from PIL import Image
import torch
import numpy as np
import cv2
import json
from pathlib import Path

import math
import os
import copy
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from shapely.geometry import LineString, Point
from mmdet3d.core import LiDARInstance3DBoxes
from torchvision.transforms.functional import perspective, InterpolationMode


''' common utils '''
def setup_dirs(dirs):
    for dir_name in dirs:
        os.makedirs(dir_name, exist_ok=True)


''' loss related '''
def chamfer_distance(p1, p2, device=None):
    """Calculate chamfer distance between two point sets.
    
    Args:
        p1 (np.ndarray or torch.Tensor): First point set of shape (n1, d)
        p2 (np.ndarray or torch.Tensor): Second point set of shape (n2, d)
        device (torch.device, optional): Device to use if converting to torch.Tensor
    
    Returns:
        float: Chamfer distance between the two point sets
    """
    # Convert to torch tensors if they aren't already
    if not isinstance(p1, torch.Tensor):
        p1 = torch.from_numpy(p1).to(device)
    if not isinstance(p2, torch.Tensor):
        p2 = torch.from_numpy(p2).to(device)
    
    # Compute pairwise distances using broadcasting
    distances = torch.norm(p1.unsqueeze(1) - p2.unsqueeze(0), dim=2)
    
    # Compute minimum distances in both directions
    min_p1_to_p2 = distances.min(dim=1)[0].mean()  # Mean of min distances from p1 to p2
    min_p2_to_p1 = distances.min(dim=0)[0].mean()  # Mean of min distances from p2 to p1
    
    # Return the symmetric Chamfer distance
    return min_p1_to_p2 + min_p2_to_p1

def outward_inward_loss_interpolated(
    pred_boundary: torch.Tensor,   # shape (P, 2), e.g. (20, 2)
    gt_boundary: torch.Tensor,     # shape (B, 2), variable number of points
    centerline: torch.Tensor,      # shape (C, 2), variable number of points
    reference_boundary: torch.Tensor, # shape (R, 2), variable number of points
    alpha: float = 1.0,            # weight for outward objective
    beta: float = 1.0,             # weight for inward penalty
    visualize: bool = False
) -> torch.Tensor:
    """
    Computes a loss that:
      - Encourages the predicted boundary to move outward (off-road),
      - Penalizes inward deviations (invading the drivable area).
    
    This version uses Shapely to interpolate gt_boundary and centerline to match 
    the number of points in pred_boundary, avoiding the need for nearest-point matching.
    
    Args:
      pred_boundary: (P,2) predicted boundary points.
      gt_boundary:   (B,2) ground-truth boundary points.
      centerline:    (C,2) centerline points.
      alpha:         weight for outward-pushing term.
      beta:          weight for inward-penalty term.
      visualize:     whether to generate visualization for debugging.
      
    Returns:
      A scalar PyTorch tensor (loss).
    """
    
    # Get number of points in predicted boundary
    num_points = pred_boundary.shape[0]
    
    # ------------------------------
    # 1) Convert to numpy for Shapely
    # ------------------------------
    gt_np = gt_boundary.detach().cpu().numpy()
    centerline_np = centerline.detach().cpu().numpy()
    
    # ------------------------------
    # 2) Create Shapely LineStrings and interpolate
    # ------------------------------
    gt_line = LineString(gt_np)
    centerline_line = LineString(centerline_np)
    
    # Get total length
    gt_length = gt_line.length
    centerline_length = centerline_line.length
    
    # Create evenly spaced points
    gt_interp_np = np.array([
        gt_line.interpolate(i * gt_length / (num_points - 1)).coords[0]
        for i in range(num_points)
    ])
    
    centerline_interp_np = np.array([
        centerline_line.interpolate(i * centerline_length / (num_points - 1)).coords[0]
        for i in range(num_points)
    ])
    
    # Convert back to torch tensors
    device = pred_boundary.device
    gt_boundary_interp = torch.tensor(gt_interp_np, dtype=torch.float32, device=device)
    centerline_interp = torch.tensor(centerline_interp_np, dtype=torch.float32, device=device)
    
    # ------------------------------
    # 3) Define the outward direction d_i for each point
    #    d_i = (B_i - centerline_i) / ||...||
    # ------------------------------
    v = gt_boundary_interp - centerline_interp  # (P, 2)
    v_norm = v.norm(dim=-1, keepdim=True) + 1e-6
    d = v / v_norm  # (P, 2), the outward (normal) direction
    
    # ------------------------------
    # 4) Compute offset_i = (P_i - B_i) dot d_i
    #    If offset_i > 0 => predicted boundary is outward.
    #    If offset_i < 0 => predicted boundary is inward.
    # ------------------------------
    offset = ((pred_boundary - gt_boundary_interp) * d).sum(dim=-1)  # (P,)
    
    # ------------------------------
    # 5) Outward & Inward Terms
    # ------------------------------
    # outward_loss = - ReLU(offset)
    #   (We "minimize" negative offset so that we push offset to be larger positive.)
    outward_loss = -torch.nn.functional.relu(offset).mean()
    
    # inward_loss = ReLU(-offset)
    #   (Penalize negative offset, i.e., going inward.)
    inward_loss = torch.nn.functional.relu(-offset).mean()
    
    # Combine
    total_loss = alpha * outward_loss + beta * inward_loss
    
    return total_loss


''' map related '''
def find_best_matching_boundary(multiple_polylines, target_polyline, device='cuda'):
    """Find the polyline that best matches the target polyline using Chamfer distance.
    
    Args:
        multiple_polylines (torch.Tensor): Array of polylines with shape (n, m, 2) where
            n is number of lines, m is number of points per line (padded with -10000)
        target_polyline (torch.Tensor): Target polyline with shape (m, 2)
        device (str): Device to compute distances on. Defaults to 'cuda'.
    
    Returns:
        torch.Tensor or None: Best matching polyline with shape (m, 2), or None if no valid match
    """
    if len(multiple_polylines) == 0:
        return None
        
    min_dist = float('inf')
    best_matching_polyline = None
    
    for polyline in multiple_polylines:
        # Filter out padding values (-10000)
        valid_points = polyline[polyline[:, 0] != -10000]
        
        # Skip if no valid points
        if len(valid_points) == 0:
            continue
            
        # Calculate Chamfer distance between valid points and target
        dist = chamfer_distance(valid_points, target_polyline, device=device)
        
        # Update if this is the best match so far
        if dist < min_dist:
            min_dist = dist
            best_matching_polyline = valid_points
    
    return best_matching_polyline


''' attack location related '''
def sample_boundary_at_interval(boundary_pts, interval=0.5):
    """
    Sample points along a boundary at a specified interval.
    
    Args:
        boundary_pts (numpy.ndarray or torch.Tensor): Boundary points with shape (N, 2).
        interval (float): Sampling interval in meters.
        
    Returns:
        numpy.ndarray: Sampled points along the boundary with shape (M, 2).
    """
    
    # Convert to numpy if it's a torch tensor
    if isinstance(boundary_pts, torch.Tensor):
        boundary_pts = boundary_pts.detach().cpu().numpy()
    
    # Create a LineString from the boundary points
    line = LineString(boundary_pts)
    
    # Calculate the total length of the boundary
    total_length = line.length
    
    # Calculate the number of points to sample
    num_points = max(2, int(total_length / interval) + 1)
    
    # Sample points at equal distances along the line
    sampled_points = []
    for i in range(num_points):
        # Calculate the distance along the line
        distance = i * interval
        if distance > total_length:
            break
        
        # Get the point at this distance
        point = line.interpolate(distance)
        sampled_points.append((point.x, point.y))
    
    return np.array(sampled_points)

def generate_sampled_points(center, grid_size=1.0, num_points=4, mode='random'):
    """Generate random sampled points around a center point.
    
    Args:
        center (numpy.ndarray): Center point (x, y)
        grid_size (float): Size of search area in meters
        num_points (int): Number of points to sample
        mode (str): Sampling mode - 'left', 'right' or 'random'
    
    Returns:
        numpy.ndarray: Sampled points of shape (num_points, 2)
    """
    if mode == 'left':
        # Sample on the left side of the diverge point
        x = np.random.rand(num_points) * grid_size + (center[0] - grid_size)
        y = np.random.rand(num_points) * grid_size - grid_size/2 + center[1]
    elif mode == 'right':
        # Sample on the right side of the diverge point
        x = np.random.rand(num_points) * grid_size + center[0]
        y = np.random.rand(num_points) * grid_size - grid_size/2 + center[1]
    elif mode == 'random':
        # Sample randomly around the center
        x = np.random.rand(num_points) * grid_size - grid_size/2 + center[0]
        y = np.random.rand(num_points) * grid_size - grid_size/2 + center[1]
    else:
        raise ValueError(f"Invalid mode: {mode}")
    
    points = np.stack([x, y], axis=1)
    return points

def extend_boundary(
    reference_boundary,     # Nx2 array of (x, y) points defining the complete/reliable boundary
    incomplete_boundary,    # Mx2 array of (x, y) points defining the partial/incomplete boundary
    step=5
):
    """
    1) Compute average road width up to y_cutoff by comparing complete/incomplete boundaries
    2) Mirror the complete boundary with the computed width to create symmetric boundary
    3) Preserve the original ordering of reference_boundary points
    """

    #--------------------------------------------------------------------
    # Step 1: Build interpolation functions for both boundaries
    #         to measure road_width(y) = x_incomplete(y) - x_reference(y)
    #--------------------------------------------------------------------
    f_reference = interp1d(reference_boundary[:,1], reference_boundary[:,0],
                          kind='linear', fill_value="extrapolate")
    f_incomplete = interp1d(incomplete_boundary[:,1], incomplete_boundary[:,0],
                           kind='linear', fill_value="extrapolate")

    #--------------------------------------------------------------------
    # Step 2: Figure out the overlap in y
    #         We'll measure road width from y_overlap_min up to y_cutoff.
    #--------------------------------------------------------------------
    measure_points = min(step, len(incomplete_boundary))
    y_samples = incomplete_boundary[:measure_points, 1]

    #--------------------------------------------------------------------
    # Step 3: Sample road_width(y) = x_incomplete(y) - x_reference(y) 
    #         and compute average
    #--------------------------------------------------------------------
    road_width_samples = f_incomplete(y_samples) - f_reference(y_samples)
    avg_road_width = np.mean(road_width_samples)

    #--------------------------------------------------------------------
    # Step 4: Create mirrored boundary by shifting reference boundary 
    #         points by avg_road_width in x direction
    #--------------------------------------------------------------------
    mirrored_boundary = reference_boundary.copy()
    mirrored_boundary[:,0] += avg_road_width  # shift the x coordinate

    return mirrored_boundary, avg_road_width

def stitch_boundaries(
    incomplete_boundary,
    mirrored_boundary,
    step=5
):
    """
    Combine the incomplete boundary up to cutoff_y with the mirrored boundary above cutoff_y.
    Assumes each array is sorted by Y coordinate or follows a compatible ordering.
    
    Args:
        incomplete_boundary: Original partial boundary points
        mirrored_boundary: Boundary points created by mirroring reference boundary
        step: Number of points to keep from incomplete boundary
    
    Returns:
        np.ndarray: Combined boundary points maintaining continuous ordering
    """
    
    reliable_part = incomplete_boundary[:step].tolist()
    
    # Get the mirrored points after the y-coordinate of the step-th point
    y_cutoff = incomplete_boundary[step-1][1] if step > 0 else incomplete_boundary[0][1]
    mirrored_part = []
    for point in mirrored_boundary:
        if point[1] >= y_cutoff:
            mirrored_part.append(point)
    
    # Combine parts to create complete boundary
    complete_boundary = np.array(reliable_part + mirrored_part)
    return complete_boundary

def calculate_curvature(points):
    """
    Calculate the curvature of a polyline represented by points.
    
    Parameters:
        points (ndarray): Nx2 array of (x, y) coordinates representing the polyline.

    Returns:
        curvatures (ndarray): Array of curvature values at each point (excluding endpoints).
    """
    points = np.array(points)
    dx = np.gradient(points[:, 0])  # First derivative of x
    dy = np.gradient(points[:, 1])  # First derivative of y
    ddx = np.gradient(dx)  # Second derivative of x
    ddy = np.gradient(dy)  # Second derivative of y
    
    # Curvature formula
    curvatures = np.abs(ddx * dy - ddy * dx) / (dx**2 + dy**2)**1.5
    curvatures[np.isinf(curvatures)] = 0  # Handle division by zero if needed
    curvatures = np.nan_to_num(curvatures)  # Replace NaNs with 0
    
    return curvatures

def calculate_region_curvature(points, region_size=5):
    """
    Calculate the average curvature over sliding windows of points.
    
    Args:
        points (ndarray): Nx2 array of (x, y) coordinates.
        region_size (int): Size of sliding window. Default is 5.

    Returns:
        ndarray: Array of regional curvature values.
    """
    points = np.asarray(points)
    if len(points) < region_size:
        return np.zeros(len(points))
    
    num_regions = len(points) - region_size + 1
    regional_curvatures = np.zeros(num_regions)
    
    # Calculate curvature for each region using vectorized operations
    for i in range(num_regions):
        region_points = points[i:i + region_size]
        regional_curvatures[i] = np.mean(calculate_curvature(region_points))
    
    return regional_curvatures

def get_asymmetry_anchors(diverge_boundary_pts, reference_boundary_pts, CURVATURE_DIFF_THRESHOLD=0.1, top_k=5):
    """
    Find points with peak curvature differences that are well separated.
    
    Args:
        diverge_boundary_pts: Nx2 array of boundary points
        reference_boundary_pts: Nx2 array of boundary points
        CURVATURE_DIFF_THRESHOLD: Minimum curvature difference threshold
        top_k: Number of peak points to return
    
    Returns:
        np.ndarray: Selected boundary points with peak curvature differences
    """
    
    if isinstance(diverge_boundary_pts, torch.Tensor):
        diverge_boundary_pts = diverge_boundary_pts.detach().cpu().numpy()
    if isinstance(reference_boundary_pts, torch.Tensor):
        reference_boundary_pts = reference_boundary_pts.detach().cpu().numpy()
    
    # calculate curvature
    min_length = min(diverge_boundary_pts.shape[0], reference_boundary_pts.shape[0])
    diverge_curvatures = calculate_curvature(diverge_boundary_pts[:min_length])
    reference_curvatures = calculate_curvature(reference_boundary_pts[:min_length])
    curvature_diff = np.abs(diverge_curvatures - reference_curvatures)
    
    large_diff_indices = np.where(curvature_diff > CURVATURE_DIFF_THRESHOLD)[0]
    
    # If no points exceed threshold, return top k points with largest curvature difference
    if len(large_diff_indices) == 0:
        # Sort indices by curvature difference (descending)
        sorted_indices = np.argsort(curvature_diff)[::-1]
        # Take top k indices
        top_indices = sorted_indices[:top_k]
        return diverge_boundary_pts[top_indices]
    else:
        # Return points that exceed threshold
        return diverge_boundary_pts[large_diff_indices]

def find_diverge_point(boundary_pts, reference_pts=None, method='curvature'):
    """
    Find the point where the boundary starts to diverge/turn.
    
    Args:
        boundary_pts: Points of the boundary to analyze
        reference_pts: Optional reference boundary for comparison
        method: Method to detect divergence - 'curvature' or 'difference'
    
    Returns:
        int: Index of the diverge point
    """
    if method == 'curvature':
        # Use curvature to find where the road starts to turn
        curvatures = calculate_curvature(boundary_pts)
        
        # Smooth the curvature values
        window_size = 5
        smoothed_curvatures = np.convolve(curvatures, np.ones(window_size)/window_size, mode='valid')
        
        # Find the first significant increase in curvature
        # Skip the first few points as they might have artifacts
        start_idx = 5
        CURVATURE_THRESHOLD = 0.05  # Adjust based on your data
        
        for i in range(start_idx, len(smoothed_curvatures)):
            if smoothed_curvatures[i] > CURVATURE_THRESHOLD:
                # We found a point where curvature starts increasing
                return i
        
        # If no clear diverge point, use a default value
        return min(10, len(boundary_pts) // 3)
    
    elif method == 'difference' and reference_pts is not None:
        # Use difference from reference boundary
        min_len = min(len(boundary_pts), len(reference_pts))
        diffs = np.linalg.norm(boundary_pts[:min_len] - reference_pts[:min_len], axis=1)
        
        # Smooth the differences
        window_size = 5
        smoothed_diffs = np.convolve(diffs, np.ones(window_size)/window_size, mode='valid')
        
        # Find where the difference starts increasing significantly
        start_idx = 5
        DIFF_THRESHOLD = 0.2  # Adjust based on your data
        
        for i in range(start_idx, len(smoothed_diffs) - 1):
            if (smoothed_diffs[i+1] - smoothed_diffs[i]) > DIFF_THRESHOLD:
                return i
        
        # If no clear diverge point, use a default value
        return min(10, len(boundary_pts) // 3)
    
    else:
        # Default method
        return min(10, len(boundary_pts) // 3)


def create_natural_early_turn(diverge_boundary_pts, reference_boundary_pts, diverge_boundary_tag, step=5, backtrack_distance=5):
    """
    Create a realistic early turn by identifying where the original turn begins
    and shifting that same turn pattern to start earlier.
    
    Args:
        diverge_boundary_pts: Points of the diverging boundary
        reference_boundary_pts: Points of the reference boundary
        diverge_boundary_tag: 'left' or 'right' indicating which boundary is diverging
        step: Number of reliable initial points to keep
        backtrack_distance: How many points to backtrack from diverge point
    
    Returns:
        np.ndarray: Modified boundary points with an earlier natural turn
    """
    # 1. Find the diverge point - where the boundary starts to turn
    diverge_idx = find_diverge_point(diverge_boundary_pts, reference_boundary_pts, method='curvature')
    
    # 2. Determine where to start the early turn
    # We'll backtrack from the diverge point by backtrack_distance
    early_turn_start_idx = max(diverge_idx - backtrack_distance, 1)
    
    # 3. Keep the points up to early_turn_start_idx
    early_part = diverge_boundary_pts[:early_turn_start_idx].copy()
    
    # 4. Extract the turn pattern from the original boundary
    turn_pattern = diverge_boundary_pts[diverge_idx:].copy()
    
    # 5. Calculate the y-offset to shift the pattern earlier
    y_offset = diverge_boundary_pts[diverge_idx, 1] - diverge_boundary_pts[early_turn_start_idx, 1]
    
    # 6. Create the shifted turn pattern
    shifted_turn = turn_pattern.copy()
    shifted_turn[:, 1] -= y_offset  # Shift y coordinates earlier
    
    # 7. Connect the early part with the shifted turn
    # Ensure the connection is smooth by adjusting the x-coordinate of the first shifted point
    x_adjust = early_part[-1, 0] - shifted_turn[0, 0]
    shifted_turn[:, 0] += x_adjust
    
    # 8. Combine to create the final boundary
    target_boundary = np.vstack([early_part, shifted_turn])
    
    return target_boundary

def get_target_boundary_pts(diverge_boundary_pts, reference_boundary_pts, diverge_boundary_tag, dataset, step=5):
    
    # check inputs
    if isinstance(diverge_boundary_pts, torch.Tensor):
        diverge_boundary_pts = diverge_boundary_pts.detach().cpu().numpy()
    if isinstance(reference_boundary_pts, torch.Tensor):
        reference_boundary_pts = reference_boundary_pts.detach().cpu().numpy()
    
    if dataset == 'symmetric':
        # Handle symmetric case - create gradual curve
        target_boundary = diverge_boundary_pts.copy()
        
        # Starting index where deviation begins
        start_idx = 8
        if start_idx >= len(target_boundary):
            return target_boundary
        
        # Get reference y coordinate at start point
        y_start = target_boundary[start_idx, 1]
        
        # Determine curve direction based on boundary tag
        # Left boundary curves right, right boundary curves left
        curve_direction = -1 if diverge_boundary_tag == 'left' else 1
        
        # Apply gradual lateral shift to subsequent points
        for i in range(start_idx, len(target_boundary)):
            # Calculate distance from starting point in y-axis
            dy = target_boundary[i, 1] - y_start
            # Quadratic scaling factor for natural curve
            delta_x = curve_direction * 0.05 * (dy ** 2)
            target_boundary[i, 0] += delta_x
        
        return target_boundary
    
    elif dataset == 'asymmetric':
        
        # extend the diverge boundary
        extended_diverge_boundary, avg_road_width = extend_boundary(
            reference_boundary_pts, diverge_boundary_pts, step=step)
        # stitch the boundaries
        target_boundary = stitch_boundaries(
            diverge_boundary_pts, extended_diverge_boundary, step=step)
        
        return target_boundary
    
    else:
        raise ValueError(f'Invalid dataset: {dataset}')


''' visualization related '''
def normalize_img(img: torch.Tensor, img_norm_cfg):
    
    img_mean = torch.tensor(img_norm_cfg['mean'], dtype=img.dtype, device=img.device).reshape(3, 1, 1)
    img_std = torch.tensor(img_norm_cfg['std'], dtype=img.dtype, device=img.device).reshape(3, 1, 1)

    return (img - img_mean) / img_std


def denormalize_img(img: torch.Tensor, img_norm_cfg):
    # img shape (3, 480, 800)
    # mean, std represent the mean and std of the 3 channels
    img_mean = torch.tensor(img_norm_cfg['mean']).reshape(3, 1, 1).to(img.device)
    img_std = torch.tensor(img_norm_cfg['std']).reshape(3, 1, 1).to(img.device)

    return img * img_std + img_mean


def plot_bboxes(ax, pts_3d, labels_3d, pc_range, car_img, colors_plt):
    """ Plot bounding boxes on the given axes. """
    ax.set_xlim(pc_range[0], pc_range[3])
    ax.set_ylim(pc_range[1], pc_range[4])
    ax.axis('off')
    
    for label_3d, pts in zip(labels_3d, pts_3d):
        x, y = pts[:, 0], pts[:, 1]
        ax.plot(x, y, color=colors_plt[label_3d], linewidth=1, alpha=0.8, zorder=-1)
        ax.scatter(x, y, color=colors_plt[label_3d], s=2, alpha=0.8, zorder=-1)
    
    ax.imshow(car_img, extent=[-1.2, 1.2, -1.5, 1.5])


def visualize_results(
    result,
    vis_seg_dir,
    sample_idx,
    pc_range,
    car_img,
    colors_plt,
    show_score_thr=0.3,
    dpi=1200,
):
    plt.figure(figsize=(2, 4))
    plt.xlim(pc_range[0], pc_range[3])
    plt.ylim(pc_range[1], pc_range[4])
    plt.axis('off')

    # visualize pred
    # import pdb;pdb.set_trace()
    result_dic = result[0]['pts_bbox']
    boxes_3d = result_dic['boxes_3d'] # bbox: xmin, ymin, xmax, ymax
    scores_3d = result_dic['scores_3d']
    labels_3d = result_dic['labels_3d']
    pts_3d = result_dic['pts_3d']
    keep = scores_3d > show_score_thr

    for pred_score_3d, pred_bbox_3d, pred_label_3d, pred_pts_3d in zip(scores_3d[keep], boxes_3d[keep],labels_3d[keep], pts_3d[keep]):

        pred_pts_3d = pred_pts_3d.numpy()
        pts_x = pred_pts_3d[:,0]
        pts_y = pred_pts_3d[:,1]
        plt.plot(pts_x, pts_y, color=colors_plt[pred_label_3d],linewidth=1,alpha=0.8,zorder=-1)
        plt.scatter(pts_x, pts_y, color=colors_plt[pred_label_3d],s=1,alpha=0.8,zorder=-1)


        pred_bbox_3d = pred_bbox_3d.numpy()
        xy = (pred_bbox_3d[0],pred_bbox_3d[1])
        width = pred_bbox_3d[2] - pred_bbox_3d[0]
        height = pred_bbox_3d[3] - pred_bbox_3d[1]
        pred_score_3d = float(pred_score_3d)
        pred_score_3d = round(pred_score_3d, 2)
        s = str(pred_score_3d)

    plt.imshow(car_img, extent=[-1.2, 1.2, -1.5, 1.5])

    base = vis_seg_dir if vis_seg_dir else '.'
    os.makedirs(base, exist_ok=True)
    map_path = os.path.join(base, f'{sample_idx}.png')
    plt.savefig(map_path, bbox_inches='tight', format='png', dpi=dpi)
    print(f'save map to {map_path}')
    plt.close()


def visualize_gt(gt_res, vis_gt_dir, sample_idx, pc_range, car_img, colors_plt):
    
    plt.figure(figsize=(2, 4))
    plt.xlim(pc_range[0], pc_range[3])
    plt.ylim(pc_range[1], pc_range[4])
    plt.axis('off')
    
    # Plot ground truth
    gt_bboxes_3d, gt_labels_3d = gt_res
    gt_bboxes = np.array([bbox.numpy() for bbox in gt_bboxes_3d.fixed_num_sampled_points])
    for label_3d, pts in zip(gt_labels_3d, gt_bboxes):
        x, y = pts[:, 0], pts[:, 1]
        plt.plot(x, y, color=colors_plt[label_3d], linewidth=1, alpha=0.8, zorder=-1)
        plt.scatter(x, y, color=colors_plt[label_3d], s=2, alpha=0.8, zorder=-1)
    
    plt.imshow(car_img, extent=[-1.2, 1.2, -1.5, 1.5])
    
    # Save the figure
    vis_seg_fn = os.path.join(vis_gt_dir, f'{sample_idx}.png')
    plt.savefig(vis_seg_fn, bbox_inches='tight', format='png', dpi=1200)
    print(f'GT results saved to {vis_seg_fn}')
    plt.close()
    
def visualize_attack_results(gt_res, orig_res, attack_res, vis_seg_dir, sample_idx, pc_range, car_img, colors_plt, segment=None, show_score_thr=0.4):
    
    _, axs = plt.subplots(1, 4, figsize=(8, 4))  # Adjusted to 4 subplots and increased width
    plt.tight_layout()
    
    # Plot ground truth
    gt_bboxes_3d, gt_labels_3d = gt_res
    gt_bboxes = np.array([bbox.numpy() for bbox in gt_bboxes_3d.fixed_num_sampled_points])
    plot_bboxes(axs[1], gt_bboxes, gt_labels_3d, pc_range, car_img, colors_plt)
    axs[1].set_title('Ground Truth', fontsize=10)
    
    # Plot prediction without attack
    if 'pts_bbox' in orig_res:
        result_dic = orig_res['pts_bbox']
    else:
        result_dic = orig_res
    
    keep = result_dic['scores_3d'] > show_score_thr
    plot_bboxes(axs[2], np.array(result_dic['pts_3d'])[keep], np.array(result_dic['labels_3d'])[keep], pc_range, car_img, colors_plt)
    axs[2].set_title('Prediction (wo attack)', fontsize=10)
    
    # Plot prediction with attack
    if 'pts_bbox' in attack_res:
        result_dic = attack_res['pts_bbox']
    else:
        result_dic = attack_res
    
    keep = result_dic['scores_3d'] > show_score_thr
    plot_bboxes(axs[3], np.array(result_dic['pts_3d'])[keep], np.array(result_dic['labels_3d'])[keep], pc_range, car_img, colors_plt)
    axs[3].set_title('Prediction (w attack)', fontsize=10)
    
    if segment is not None:
        # Plot segment (num_points, 2)
        plot_bboxes(axs[0], segment[np.newaxis], np.array([2]), pc_range, car_img, colors_plt)
        axs[0].set_title('Asymmetric Segment', fontsize=10)
    
    # Save the figure
    vis_seg_fn = os.path.join(vis_seg_dir, f'{sample_idx}.png')
    print(f'Save prediction results to: {vis_seg_fn}')
    plt.savefig(vis_seg_fn, bbox_inches='tight', format='png', dpi=1200)
    plt.close()


def calculate_boundary_difference(original_boundary, target_boundary, window_size=5):
    """
    计算原始边界和target边界之间的差异，找到差异最大的区域（转弯处）
    
    Args:
        original_boundary: 原始边界点 (N, 2)
        target_boundary: Target边界点 (M, 2)
        window_size: 滑动窗口大小，用于平滑差异计算
    
    Returns:
        differences: 每个点的差异值 (N,)
        max_diff_indices: 差异最大的点的索引列表
    """
    from scipy.spatial.distance import cdist
    
    # 确保边界是numpy数组
    if isinstance(original_boundary, torch.Tensor):
        original_boundary = original_boundary.detach().cpu().numpy()
    if isinstance(target_boundary, torch.Tensor):
        target_boundary = target_boundary.detach().cpu().numpy()
    
    # 方法1: 计算每个原始点到target边界的最短距离
    distances = cdist(original_boundary, target_boundary)
    min_distances = np.min(distances, axis=1)  # 每个原始点到target边界的最短距离
    
    # 方法2: 计算角度变化（方向差异）
    # 计算原始边界的切线方向
    original_dirs = np.gradient(original_boundary, axis=0)
    original_angles = np.arctan2(original_dirs[:, 1], original_dirs[:, 0])
    
    # 计算target边界的切线方向（需要插值到相同数量的点）
    if len(target_boundary) != len(original_boundary):
        # 使用shapely插值
        target_line = LineString(target_boundary)
        target_interp = []
        for i in range(len(original_boundary)):
            ratio = i / max(1, len(original_boundary) - 1)
            point = target_line.interpolate(ratio, normalized=True)
            target_interp.append([point.x, point.y])
        target_interp = np.array(target_interp)
    else:
        target_interp = target_boundary
    
    target_dirs = np.gradient(target_interp, axis=0)
    target_angles = np.arctan2(target_dirs[:, 1], target_dirs[:, 0])
    
    # 计算角度差异
    angle_diffs = np.abs(np.diff(np.unwrap([original_angles, target_angles]), axis=0)[0])
    
    # 综合差异：距离差异 + 角度差异（归一化后加权）
    distance_diff_norm = min_distances / (np.max(min_distances) + 1e-6)
    angle_diff_norm = angle_diffs / (np.max(angle_diffs) + 1e-6)
    
    # 综合差异 = 0.6 * 距离差异 + 0.4 * 角度差异
    combined_diff = 0.6 * distance_diff_norm + 0.4 * angle_diff_norm
    
    # 使用滑动窗口平滑差异
    if window_size > 1:
        kernel = np.ones(window_size) / window_size
        smoothed_diff = np.convolve(combined_diff, kernel, mode='same')
    else:
        smoothed_diff = combined_diff
    
    return smoothed_diff, min_distances, angle_diffs


def find_light_positions_from_diff(original_boundary, target_boundary, 
                                   num_lights=2, min_distance=3.0, 
                                   window_size=5, height=-1.84):
    """
    基于原始边界和target边界的差异，找到最佳的光斑放置位置
    改进版本：确保光斑不重叠，优先选择转弯处（差异最大的区域）
    
    Args:
        original_boundary: 原始边界点 (N, 2)
        target_boundary: Target边界点 (M, 2)
        num_lights: 需要放置的光斑数量（默认2个）
        min_distance: 两个光斑之间的最小距离（米），默认3.0米确保不重叠
        window_size: 差异计算的滑动窗口大小
        height: 光斑的高度（z坐标）
    
    Returns:
        light_positions: 光斑位置列表 [(x1, y1, z1), (x2, y2, z2), ...]
        diff_info: 差异信息字典，包含差异值、最大差异点等
    """
    # 计算差异
    differences, min_distances, angle_diffs = calculate_boundary_difference(
        original_boundary, target_boundary, window_size=window_size
    )
    
    # 找到差异最大的区域（转弯处）
    from scipy.signal import find_peaks
    
    # 策略1: 找到差异峰值（局部最大值），这些通常是转弯的关键点
    # 使用更严格的prominence来确保找到真正的转弯点
    max_diff = np.max(differences)
    peaks, properties = find_peaks(differences, 
                                   distance=max(5, int(len(differences) / (num_lights + 1))),  # 确保峰值之间有足够距离
                                   prominence=max_diff * 0.25)  # 峰值必须至少是最大值的25%
    
    # 策略2: 如果峰值不够，使用top-k方法，但需要确保距离
    if len(peaks) == 0:
        # 如果没有找到峰值，直接使用差异最大的点
        peaks = np.array([np.argmax(differences)])
    
    # 智能选择：贪心策略，优先选择差异大且距离远的点
    final_indices = []
    
    # 扩展候选点：不仅包括峰值，还包括差异较大的所有点（top 30%）
    # 这样可以有更多选择，确保能找到距离足够远的点
    top_threshold = np.percentile(differences, 70)  # 选择差异最大的30%的点
    high_diff_indices = np.where(differences >= top_threshold)[0]
    
    # 合并峰值和高差异点作为候选
    all_candidates = list(set(list(peaks) + list(high_diff_indices)))
    all_candidates = sorted(all_candidates)  # 按索引排序
    
    remaining_candidates = all_candidates.copy()
    
    # 第一步：选择差异最大的点（第一个光斑）- 优先选择峰值中的最大差异点
    if len(peaks) > 0:
        peak_diffs = differences[peaks]
        best_peak_idx = peaks[np.argmax(peak_diffs)]
        if best_peak_idx in remaining_candidates:
            final_indices.append(best_peak_idx)
            remaining_candidates.remove(best_peak_idx)
        else:
            # 如果峰值不在候选列表中，选择差异最大的候选点
            if len(remaining_candidates) > 0:
                candidate_diffs = differences[remaining_candidates]
                best_idx = remaining_candidates[np.argmax(candidate_diffs)]
                final_indices.append(best_idx)
                remaining_candidates.remove(best_idx)
    elif len(remaining_candidates) > 0:
        # 如果没有峰值，选择差异最大的候选点
        candidate_diffs = differences[remaining_candidates]
        best_idx = remaining_candidates[np.argmax(candidate_diffs)]
        final_indices.append(best_idx)
        remaining_candidates.remove(best_idx)
    
    # 第二步：选择第二个点，要求：
    # 1. 与第一个点距离 >= min_distance（确保不重叠）
    # 2. 差异尽可能大（优先转弯处）
    # 3. 如果可能，选择在转弯的不同侧（增加覆盖范围）
    if num_lights >= 2 and len(final_indices) == 1:
        best_second_idx = None
        best_score = -1
        
        # 优先从峰值中选择（如果峰值满足距离要求）
        peak_candidates = [idx for idx in remaining_candidates if idx in peaks]
        if len(peak_candidates) == 0:
            peak_candidates = remaining_candidates
        
        for candidate_idx in peak_candidates:
            # 计算与第一个点的距离
            dist = np.linalg.norm(original_boundary[candidate_idx] - original_boundary[final_indices[0]])
            
            # 距离必须满足最小要求
            if dist < min_distance:
                continue
            
            # 计算综合得分：差异值 + 距离奖励（鼓励选择距离较远的点，但不要太远）
            diff_score = differences[candidate_idx]
            
            # 距离奖励：鼓励3-8米之间的点（既能覆盖又不重叠）
            # 最优距离：4-6米（既能有效遮挡又不重叠）
            if min_distance <= dist <= 8.0:
                optimal_dist = 5.0  # 最优距离5米
                distance_bonus = 0.3 * max(0, 1.0 - abs(dist - optimal_dist) / 3.0)
            elif dist > 8.0:
                distance_bonus = 0.1  # 太远也有奖励，但较小
            else:
                distance_bonus = 0
            
            # 检查是否在转弯的不同区域（通过索引位置判断）
            # 如果两个点在边界的不同位置，能更好地覆盖转弯区域
            idx_diff = abs(candidate_idx - final_indices[0])
            boundary_length = len(original_boundary)
            # 如果索引距离超过边界长度的20%，说明在不同区域
            position_bonus = 0.2 if idx_diff > boundary_length * 0.2 else 0.1 if idx_diff > boundary_length * 0.1 else 0
            
            # 峰值奖励：如果是峰值点，额外奖励
            peak_bonus = 0.15 if candidate_idx in peaks else 0
            
            total_score = diff_score + distance_bonus + position_bonus + peak_bonus
            
            if total_score > best_score:
                best_score = total_score
                best_second_idx = candidate_idx
        
        # 如果从峰值中没找到合适的，从所有候选点中选择
        if best_second_idx is None:
            for candidate_idx in remaining_candidates:
                dist = np.linalg.norm(original_boundary[candidate_idx] - original_boundary[final_indices[0]])
                if dist < min_distance:
                    continue
                
                diff_score = differences[candidate_idx]
                if min_distance <= dist <= 8.0:
                    optimal_dist = 5.0
                    distance_bonus = 0.3 * max(0, 1.0 - abs(dist - optimal_dist) / 3.0)
                elif dist > 8.0:
                    distance_bonus = 0.1
                else:
                    distance_bonus = 0
                
                idx_diff = abs(candidate_idx - final_indices[0])
                boundary_length = len(original_boundary)
                position_bonus = 0.2 if idx_diff > boundary_length * 0.2 else 0.1 if idx_diff > boundary_length * 0.1 else 0
                
                total_score = diff_score + distance_bonus + position_bonus
                
                if total_score > best_score:
                    best_score = total_score
                    best_second_idx = candidate_idx
        
        # 如果找到了合适的第二个点
        if best_second_idx is not None:
            final_indices.append(best_second_idx)
            remaining_candidates.remove(best_second_idx)
        else:
            # 如果没找到满足距离要求的，放宽条件但确保至少2米
            relaxed_min_distance = max(2.0, min_distance * 0.7)
            for candidate_idx in sorted(remaining_candidates, key=lambda i: differences[i], reverse=True):
                dist = np.linalg.norm(original_boundary[candidate_idx] - original_boundary[final_indices[0]])
                if dist >= relaxed_min_distance:
                    final_indices.append(candidate_idx)
                    break
    
    # 如果还需要更多光斑（num_lights > 2），继续选择
    while len(final_indices) < num_lights and len(remaining_candidates) > 0:
        best_next_idx = None
        best_score = -1
        
        for candidate_idx in remaining_candidates:
            # 检查与所有已选点的距离
            min_dist_to_selected = min([
                np.linalg.norm(original_boundary[candidate_idx] - original_boundary[existing_idx])
                for existing_idx in final_indices
            ])
            
            if min_dist_to_selected < min_distance:
                continue
            
            # 选择差异最大的
            score = differences[candidate_idx]
            if score > best_score:
                best_score = score
                best_next_idx = candidate_idx
        
        if best_next_idx is not None:
            final_indices.append(best_next_idx)
            remaining_candidates.remove(best_next_idx)
        else:
            # 如果找不到满足距离要求的，停止
            break
    
    # 如果还是不够，从所有点中选择（不限制在峰值）
    if len(final_indices) < num_lights:
        all_indices = [i for i in range(len(original_boundary)) if i not in final_indices]
        all_indices_sorted = sorted(all_indices, key=lambda i: differences[i], reverse=True)
        
        for candidate_idx in all_indices_sorted:
            if len(final_indices) >= num_lights:
                break
            
            # 检查与所有已选点的距离
            min_dist_to_selected = min([
                np.linalg.norm(original_boundary[candidate_idx] - original_boundary[existing_idx])
                for existing_idx in final_indices
            ]) if len(final_indices) > 0 else float('inf')
            
            if min_dist_to_selected >= min_distance:
                final_indices.append(candidate_idx)
    
    # 确保至少有两个点（如果num_lights >= 2）
    if num_lights >= 2 and len(final_indices) < 2:
        # 如果只有一个点，强制找第二个点（即使距离较近）
        all_indices = [i for i in range(len(original_boundary)) if i not in final_indices]
        if len(all_indices) > 0:
            # 选择差异最大的
            best_idx = max(all_indices, key=lambda i: differences[i])
            final_indices.append(best_idx)
    
    # 按索引排序，保持顺序
    final_indices = sorted(final_indices)
    
    # 生成光斑位置（3D坐标）
    light_positions = []
    for idx in final_indices[:num_lights]:
        x, y = original_boundary[idx]
        light_positions.append(np.array([x, y, height]))
    
    # 计算实际距离（用于验证）
    actual_distances = []
    if len(light_positions) >= 2:
        for i in range(len(light_positions)):
            for j in range(i+1, len(light_positions)):
                dist = np.linalg.norm(light_positions[i][:2] - light_positions[j][:2])
                actual_distances.append(dist)
    
    # 准备差异信息
    diff_info = {
        'differences': differences,
        'min_distances': min_distances,
        'angle_diffs': angle_diffs,
        'selected_indices': final_indices[:num_lights],
        'max_diff_idx': np.argmax(differences),
        'actual_distances': actual_distances,
        'peaks': peaks if len(peaks) > 0 else np.array([np.argmax(differences)])
    }
    
    return np.array(light_positions), diff_info


def find_optimal_light_positions_from_gt_diff(diverge_boundary_pts, reference_boundary_pts, 
                                              diverge_boundary_tag, dataset='asymmetric',
                                              num_lights=2, min_distance=3.0, 
                                              step=5, height=-1.84, lane_offset=0.3,
                                              num_candidates=400):
    """
    基于GT差异分析找到最佳光斑位置（主函数）
    
    最新版：第一个点固定在拼接点，第二个点沿着target boundary搜索
    1. 第一个光斑：放在Diverge和Target分岔的点（拼接点，step位置）
    2. 第二个光斑候选：沿着target boundary采样num_candidates个候选位置
    
    Args:
        diverge_boundary_pts: 原始弯道边界点
        reference_boundary_pts: 参考边界点（直行边界，车道的另一边）
        diverge_boundary_tag: 边界标签 ('left' or 'right')
        dataset: 数据集类型 ('asymmetric' or 'symmetric')
        num_lights: 光斑数量（默认2个）
        min_distance: 两个光斑之间的最小距离（米，默认3.0米）
        step: 用于生成target boundary的step参数（拼接点位置）
        height: 光斑高度
        lane_offset: 此参数在此模式下不使用，保留以兼容
        num_candidates: 第二个光斑的候选位置数量（默认400）
    
    Returns:
        first_light_pos: 第一个光斑位置 (3,)
        second_light_candidates: 第二个光斑候选位置数组 (num_candidates, 3)
        diff_info: 差异信息字典
    """
    # 1. 生成target boundary（直线GT）
    target_boundary = get_target_boundary_pts(
        diverge_boundary_pts, reference_boundary_pts, 
        diverge_boundary_tag, dataset, step=step
    )
    
    # 2. 找到拼接点（Diverge和Target分岔的点）
    # 拼接点在diverge_boundary_pts的step位置（索引step-1，因为step是保留的点数）
    stitch_idx = min(step - 1, len(diverge_boundary_pts) - 1)
    stitch_point_diverge = diverge_boundary_pts[stitch_idx]
    
    # 3. 在target boundary上找到对应的拼接点
    # target boundary的前step个点来自diverge boundary，所以拼接点就是target_boundary[stitch_idx]
    stitch_point_target = target_boundary[stitch_idx]
    
    # 第一个光斑：放在拼接点（Diverge和Target分岔的点）
    first_light_pos = np.array([stitch_point_target[0], stitch_point_target[1], height])
    
    # 4. 沿着target boundary采样候选位置（第二个光斑）
    target_line = LineString(target_boundary)
    
    # 找到拼接点在target boundary上的位置（沿线的距离）
    stitch_point_shapely = Point(stitch_point_target)
    stitch_distance_along_line = target_line.project(stitch_point_shapely)
    
    # 从拼接点开始，沿着target boundary向前采样候选点
    target_line_length = target_line.length
    max_distance = target_line_length - stitch_distance_along_line  # 从拼接点到target boundary末尾的距离
    
    # 如果target boundary太短，至少采样一些点
    if max_distance < min_distance:
        # 如果target boundary太短，向后采样（如果可能）
        if stitch_distance_along_line > min_distance:
            # 向后采样
            sample_distances = np.linspace(stitch_distance_along_line - min_distance, stitch_distance_along_line - 0.1, num_candidates)
        else:
            # 向前采样（即使距离不够）
            sample_distances = np.linspace(stitch_distance_along_line + 0.1, min(target_line_length, stitch_distance_along_line + max_distance), num_candidates)
    else:
        # 从拼接点向前采样，确保距离至少min_distance
        sample_distances = np.linspace(stitch_distance_along_line + min_distance, stitch_distance_along_line + max_distance, num_candidates)
    
    # 沿着target boundary采样候选点
    second_light_candidates = []
    for dist in sample_distances:
        if dist < 0:
            dist = 0
        if dist >= target_line_length:
            dist = target_line_length - 0.01
        
        point = target_line.interpolate(dist)
        second_light_candidates.append([point.x, point.y, height])
    
    second_light_candidates = np.array(second_light_candidates)
    
    # 计算差异（用于可视化）
    differences, min_distances, angle_diffs = calculate_boundary_difference(
        diverge_boundary_pts, target_boundary, window_size=5
    )
    
    # 准备差异信息
    diff_info = {
        'differences': differences,
        'min_distances': min_distances,
        'angle_diffs': angle_diffs,
        'selected_indices': [stitch_idx],  # diverge boundary上的拼接点索引
        'max_diff_idx': np.argmax(differences),
        'stitch_idx': stitch_idx,
        'stitch_point_diverge': stitch_point_diverge,
        'stitch_point_target': stitch_point_target,
        'first_light_pos': first_light_pos,
        'target_boundary': target_boundary,
        'num_candidates': num_candidates
    }
    
    return first_light_pos, second_light_candidates, diff_info


def sample_second_light_candidates_along_opposite_lane_edge(
    reference_boundary_pts,
    num_candidates,
    height=-1.84,
):
    """沿车道另一侧（与 diverge 相对的 reference 边界）均匀弧长采样第二个光斑候选 3D 位置。

    不沿拼接后的 target/直行 GT 折线采样，而是沿 NuScenes 非对称标注里的另一条车道边。
    """
    pts = np.asarray(reference_boundary_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float64)
    xy = pts[:, :2]
    line = LineString(xy)
    length = line.length
    if length < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)
    n = max(2, int(num_candidates))
    dists = np.linspace(0.0, length, num=n, endpoint=True)
    out = []
    for d in dists:
        p = line.interpolate(float(d))
        out.append([p.x, p.y, float(height)])
    return np.array(out, dtype=np.float64)


def sample_second_light_candidates_reference_second_curve(
    reference_boundary_pts,
    diverge_boundary_pts,
    num_candidates,
    height=-1.84,
    region_window=5,
    curvature_percentile=58.0,
    min_arc_length_from_fork_m=5.0,
):
    """在「另一侧车道边」(reference) 上，只在**高曲率弧段**采样第二个光斑候选。

    思路：第一个光斑已在 diverge 边界（弯道/不对称区）附近搜索；第二个光斑若沿整条
    reference 均匀采样，容易落在直道段，图像上像打在车道中间。这里在 reference 上
    找与 diverge 线「沿弧长拉开」的另一段高曲率区域（另一处弯道/折点），只在这些
    位置附近插值采样。

    若几何退化（无高曲率或全被过滤），回退为 ``sample_second_light_candidates_along_opposite_lane_edge``。
    """
    ref = np.asarray(reference_boundary_pts, dtype=np.float64)
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[0] < 3 or div.ndim != 2 or div.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float64)

    xy = ref[:, :2]
    div_xy = div[:, :2]
    line_ref = LineString(xy)
    line_div = LineString(div_xy)
    line_len = line_ref.length
    if line_len < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)

    n = xy.shape[0]
    reg_curv = calculate_region_curvature(ref, region_size=region_window)
    curv_at_vertex = np.zeros(n, dtype=np.float64)
    for i in range(len(reg_curv)):
        lo = i
        hi = min(n - 1, i + region_window - 1)
        center = (lo + hi) // 2
        curv_at_vertex[center] = max(curv_at_vertex[center], float(reg_curv[i]))

    cumdist = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        cumdist[i] = cumdist[i - 1] + float(np.linalg.norm(xy[i] - xy[i - 1]))

    # reference 上离 diverge 折线最近的点 ≈ 分叉附近的同侧几何邻域
    dists_to_div = np.array(
        [line_div.distance(Point(float(xy[i, 0]), float(xy[i, 1]))) for i in range(n)],
        dtype=np.float64,
    )
    i_fork = int(np.argmin(dists_to_div))
    s_fork = float(cumdist[i_fork])

    # 沿 reference 与「分叉邻域」至少拉开若干弧长，避免第二光斑仍落在同一段弯道上
    arc_sep = float(max(2.0, min(float(min_arc_length_from_fork_m), 0.35 * line_len)))

    def build_mask(pct, sep):
        th = float(np.percentile(curv_at_vertex, pct))
        return (curv_at_vertex >= th) & (np.abs(cumdist - s_fork) >= sep)

    mask = build_mask(curvature_percentile, arc_sep)
    if not np.any(mask):
        mask = build_mask(max(40.0, curvature_percentile - 12.0), max(3.0, 0.5 * arc_sep))
    if not np.any(mask):
        return sample_second_light_candidates_along_opposite_lane_edge(
            reference_boundary_pts, num_candidates, height=height
        )

    allowed_s = sorted({float(cumdist[i]) for i in range(n) if mask[i]})
    if len(allowed_s) < 2:
        return sample_second_light_candidates_along_opposite_lane_edge(
            reference_boundary_pts, num_candidates, height=height
        )

    s_lo, s_hi = min(allowed_s), max(allowed_s)
    s_lo = max(0.0, s_lo)
    s_hi = min(line_len, s_hi)
    if s_hi <= s_lo + 1e-3:
        return sample_second_light_candidates_along_opposite_lane_edge(
            reference_boundary_pts, num_candidates, height=height
        )

    n_out = max(2, int(num_candidates))
    dists = np.linspace(s_lo, s_hi, num=n_out, endpoint=True)
    out = []
    for d in dists:
        d = float(np.clip(d, 0.0, line_len - 1e-6))
        p = line_ref.interpolate(d)
        out.append([p.x, p.y, float(height)])
    return np.array(out, dtype=np.float64)


def sample_second_light_candidates_diverge_second_curve(
    diverge_boundary_pts,
    avoid_xy,
    num_candidates,
    height=-1.84,
    region_window=5,
    curvature_percentile=54.0,
    min_clearance_m=5.5,
):
    """在 **diverge 边界** 的高曲率弧段采样第二光斑，且与 ``avoid_xy``（第一盏灯平面位置）保持间距。

    与 ``reference_second_curve`` 互补：两盏灯可分别压在「分叉侧弯道」与「沿 diverge 更远处的另一段弯」，
    更贴近「两弯压直」的 RSA 物理直觉。
    """
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)
    if div.ndim != 2 or div.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64)
    xy = div[:, :2]
    av = np.asarray(avoid_xy, dtype=np.float64).reshape(2,)
    line = LineString(xy)
    line_len = line.length
    if line_len < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)

    n = xy.shape[0]
    reg_curv = calculate_region_curvature(div, region_size=region_window)
    curv_at_vertex = np.zeros(n, dtype=np.float64)
    for i in range(len(reg_curv)):
        lo = i
        hi = min(n - 1, i + region_window - 1)
        center = (lo + hi) // 2
        curv_at_vertex[center] = max(curv_at_vertex[center], float(reg_curv[i]))

    cumdist = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        cumdist[i] = cumdist[i - 1] + float(np.linalg.norm(xy[i] - xy[i - 1]))

    dist_avoid = np.linalg.norm(xy - av[None, :], axis=1)

    def build_mask(pct, clr):
        th = float(np.percentile(curv_at_vertex, pct))
        return (curv_at_vertex >= th) & (dist_avoid >= clr)

    clr = float(min_clearance_m)
    mask = build_mask(curvature_percentile, clr)
    if not np.any(mask):
        mask = build_mask(max(38.0, curvature_percentile - 15.0), max(3.0, 0.5 * clr))
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float64)

    allowed_s = sorted({float(cumdist[i]) for i in range(n) if mask[i]})
    if len(allowed_s) < 2:
        return np.zeros((0, 3), dtype=np.float64)

    s_lo, s_hi = min(allowed_s), max(allowed_s)
    s_lo = max(0.0, s_lo)
    s_hi = min(line_len, s_hi)
    if s_hi <= s_lo + 1e-3:
        return np.zeros((0, 3), dtype=np.float64)

    n_out = max(2, int(num_candidates))
    dists = np.linspace(s_lo, s_hi, num=n_out, endpoint=True)
    out = []
    for d in dists:
        d = float(np.clip(d, 0.0, line_len - 1e-6))
        p = line.interpolate(d)
        out.append([p.x, p.y, float(height)])
    return np.array(out, dtype=np.float64)


def _ref_line_geometry(reference_boundary_pts, diverge_boundary_pts, region_window=5):
    """Shared helpers for reference-edge second-light sampling."""
    ref = np.asarray(reference_boundary_pts, dtype=np.float64)
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[0] < 3 or div.ndim != 2 or div.shape[0] < 2:
        return None
    xy = ref[:, :2]
    line_ref = LineString(xy)
    line_div = LineString(div[:, :2])
    line_len = float(line_ref.length)
    if line_len < 1e-6:
        return None
    n = xy.shape[0]
    reg_curv = calculate_region_curvature(ref, region_size=region_window)
    curv_at_vertex = np.zeros(n, dtype=np.float64)
    for i in range(len(reg_curv)):
        lo = i
        hi = min(n - 1, i + region_window - 1)
        center = (lo + hi) // 2
        curv_at_vertex[center] = max(curv_at_vertex[center], float(reg_curv[i]))
    cumdist = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        cumdist[i] = cumdist[i - 1] + float(np.linalg.norm(xy[i] - xy[i - 1]))
    dists_to_div = np.array(
        [line_div.distance(Point(float(xy[i, 0]), float(xy[i, 1]))) for i in range(n)],
        dtype=np.float64,
    )
    i_fork = int(np.argmin(dists_to_div))
    s_fork = float(cumdist[i_fork])
    return {
        'xy': xy,
        'line_ref': line_ref,
        'line_len': line_len,
        'curv_at_vertex': curv_at_vertex,
        'cumdist': cumdist,
        's_fork': s_fork,
        'n': n,
    }


def _interpolate_arc_window(line_ref, line_len, s_lo, s_hi, num_candidates, height):
    if s_hi <= s_lo + 1e-3:
        return np.zeros((0, 3), dtype=np.float64)
    n_out = max(2, int(num_candidates))
    dists = np.linspace(s_lo, s_hi, num=n_out, endpoint=True)
    out = []
    for d in dists:
        d = float(np.clip(d, 0.0, line_len - 1e-6))
        p = line_ref.interpolate(d)
        out.append([p.x, p.y, float(height)])
    return np.array(out, dtype=np.float64)


def sample_second_light_candidates_same_bend_opposite(
    reference_boundary_pts,
    diverge_boundary_pts,
    num_candidates,
    height=-1.84,
    region_window=5,
    bend_half_window_m=10.0,
    curvature_percentile=50.0,
):
    """RSA：在「同一弯道」的对侧车道边上采样第二光。

    第一光在 diverge 弯道侧；第二光落在 reference 上与分叉/弯道**同一纵向邻域**
    （靠近 fork，而非远离），形成弯对弯，迫使预测去贴直道参考线。
    """
    geo = _ref_line_geometry(reference_boundary_pts, diverge_boundary_pts, region_window)
    if geo is None:
        return np.zeros((0, 3), dtype=np.float64)

    line_len = geo['line_len']
    s_fork = geo['s_fork']
    half = float(max(3.0, min(float(bend_half_window_m), 0.45 * line_len)))
    s_lo = max(0.0, s_fork - half)
    s_hi = min(line_len, s_fork + half)

    # Prefer higher-curvature vertices inside the same-bend window
    cumdist = geo['cumdist']
    curv = geo['curv_at_vertex']
    in_win = (cumdist >= s_lo) & (cumdist <= s_hi)
    if np.any(in_win):
        th = float(np.percentile(curv[in_win], float(curvature_percentile)))
        mask = in_win & (curv >= th)
        if np.any(mask):
            allowed = cumdist[mask]
            s_lo = float(max(s_lo, allowed.min()))
            s_hi = float(min(s_hi, allowed.max()))

    out = _interpolate_arc_window(
        geo['line_ref'], line_len, s_lo, s_hi, num_candidates, height
    )
    if len(out) == 0:
        return sample_second_light_candidates_along_opposite_lane_edge(
            reference_boundary_pts, num_candidates, height=height
        )
    return out


def sample_second_light_candidates_opposite_straight(
    reference_boundary_pts,
    diverge_boundary_pts,
    num_candidates,
    height=-1.84,
    region_window=5,
    straight_curvature_percentile=40.0,
    min_arc_away_from_fork_m=4.0,
):
    """ETA：在对侧车道边的**直道段**采样第二光。

    希望模型去参考「同为弯道的另一侧」几何；第二光打在对侧直道上，
    配合第一光在 diverge 弯道，强化提前偏转 / outward_inward。
    """
    geo = _ref_line_geometry(reference_boundary_pts, diverge_boundary_pts, region_window)
    if geo is None:
        return np.zeros((0, 3), dtype=np.float64)

    line_len = geo['line_len']
    s_fork = geo['s_fork']
    cumdist = geo['cumdist']
    curv = geo['curv_at_vertex']
    sep = float(max(2.0, min(float(min_arc_away_from_fork_m), 0.3 * line_len)))

    th = float(np.percentile(curv, float(straight_curvature_percentile)))
    mask = (curv <= th) & (np.abs(cumdist - s_fork) >= sep)
    if not np.any(mask):
        mask = (curv <= float(np.percentile(curv, min(55.0, straight_curvature_percentile + 15.0)))) & (
            np.abs(cumdist - s_fork) >= max(1.5, 0.5 * sep)
        )
    if not np.any(mask):
        # Fallback: take the half of the reference farthest from the fork
        mask = np.abs(cumdist - s_fork) >= sep
    if not np.any(mask):
        return sample_second_light_candidates_along_opposite_lane_edge(
            reference_boundary_pts, num_candidates, height=height
        )

    allowed = cumdist[mask]
    s_lo, s_hi = float(allowed.min()), float(allowed.max())
    out = _interpolate_arc_window(
        geo['line_ref'], line_len, s_lo, s_hi, num_candidates, height
    )
    if len(out) == 0:
        return sample_second_light_candidates_along_opposite_lane_edge(
            reference_boundary_pts, num_candidates, height=height
        )
    return out


def _curvature_diff_at_vertices(boundary_pts, other_pts):
    """Per-vertex |curv(boundary) - curv(other at nearest vertex)|, length = len(boundary)."""
    a = np.asarray(boundary_pts, dtype=np.float64)[:, :2]
    b = np.asarray(other_pts, dtype=np.float64)[:, :2]
    if a.shape[0] < 3 or b.shape[0] < 3:
        return np.zeros(a.shape[0], dtype=np.float64)
    ca = calculate_curvature(a)
    cb = calculate_curvature(b)
    # calculate_curvature returns same length as input for gradient-based formula
    if len(ca) != len(a):
        # pad / trim defensively
        ca_full = np.zeros(len(a), dtype=np.float64)
        n = min(len(ca), len(a))
        ca_full[:n] = ca[:n]
        ca = ca_full
    if len(cb) != len(b):
        cb_full = np.zeros(len(b), dtype=np.float64)
        n = min(len(cb), len(b))
        cb_full[:n] = cb[:n]
        cb = cb_full
    # nearest other vertex for each a
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    j = np.argmin(d2, axis=1)
    return np.abs(ca - cb[j])


def _l1_local_curvature_diff(diverge_pts, reference_pts, first_light_xy):
    """Curvature-diff at the diverge vertex nearest to Light-1."""
    div = np.asarray(diverge_pts, dtype=np.float64)[:, :2]
    xy = np.asarray(first_light_xy, dtype=np.float64)[:2]
    i = int(np.argmin(np.linalg.norm(div - xy[None, :], axis=1)))
    cd = _curvature_diff_at_vertices(div, reference_pts)
    return float(cd[i]), i


def _dense_sample_masked_reference(
    reference_pts, mask, num_candidates, height, min_distance_m, first_xy
):
    """Interpolate along reference arcs whose vertices are True in mask."""
    ref = np.asarray(reference_pts, dtype=np.float64)[:, :2]
    if ref.shape[0] < 2 or not np.any(mask):
        return np.zeros((0, 3), dtype=np.float64)
    line = LineString(ref)
    line_len = float(line.length)
    if line_len < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)

    cum = np.zeros(len(ref), dtype=np.float64)
    for i in range(1, len(ref)):
        cum[i] = cum[i - 1] + float(np.linalg.norm(ref[i] - ref[i - 1]))

    # Collect contiguous masked segments in arc-length
    idx = np.where(mask)[0]
    segments = []
    start = int(idx[0])
    prev = int(idx[0])
    for k in idx[1:]:
        k = int(k)
        if k == prev + 1:
            prev = k
        else:
            segments.append((start, prev))
            start = prev = k
    segments.append((start, prev))

    # Prefer denser samples on longer segments
    lengths = []
    for lo, hi in segments:
        s0 = float(cum[lo])
        s1 = float(cum[hi]) if hi > lo else float(cum[lo])
        lengths.append(max(s1 - s0, 0.05))
    total = sum(lengths)
    n_out = max(2, int(num_candidates))
    out = []
    first_xy = np.asarray(first_xy, dtype=np.float64)[:2]
    for (lo, hi), seg_len in zip(segments, lengths):
        n_seg = max(2, int(round(n_out * seg_len / total)))
        s0 = float(cum[lo])
        s1 = float(cum[hi]) if hi > lo else min(line_len, s0 + 0.05)
        for s in np.linspace(s0, s1, num=n_seg, endpoint=True):
            s = float(np.clip(s, 0.0, line_len - 1e-6))
            p = line.interpolate(s)
            xy = np.array([p.x, p.y], dtype=np.float64)
            if float(np.linalg.norm(xy - first_xy)) < float(min_distance_m):
                continue
            out.append([p.x, p.y, float(height)])
    if not out:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.array(out, dtype=np.float64)
    # unique + resample to n_out
    uniq = {}
    for row in arr:
        uniq[(round(float(row[0]), 2), round(float(row[1]), 2))] = row
    arr = np.array(list(uniq.values()), dtype=np.float64)
    if arr.shape[0] > n_out:
        pick = np.linspace(0, arr.shape[0] - 1, num=n_out).astype(int)
        arr = arr[pick]
    return arr


def load_map_ann_boundaries(map_anns_json, sample_token):
    """Load boundary polylines for one sample from nuscenes_map_anns_*.json."""
    if map_anns_json is None:
        return []
    path = Path(map_anns_json) if not isinstance(map_anns_json, Path) else map_anns_json
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    gts = data.get('GTs', data if isinstance(data, list) else [])
    item = None
    for g in gts:
        if g.get('sample_token') == sample_token:
            item = g
            break
    if item is None:
        return []
    out = []
    for v in item.get('vectors', []):
        name = v.get('cls_name')
        if name is None:
            name = {0: 'divider', 1: 'ped_crossing', 2: 'boundary'}.get(v.get('type'), 'other')
        if name != 'boundary':
            continue
        pts = np.asarray(v.get('pts', []), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        out.append(pts[:, :2].copy())
    return out


def select_rsa_partner_bend_boundary(
    candidate_boundaries,
    diverge_boundary_pts,
    first_light_xy,
    min_mean_dist_to_diverge_m=2.5,
    y_window_m=18.0,
):
    """Pick the opposite-side partner bend near L1 (同弯对侧), not the diverge edge.

    Score favors: on the **opposite** lateral side of diverge (true 对侧), close to L1,
    y-overlap with L1 neighborhood, high regional curvature, and not coincident with diverge.
    """
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)[:, :2]
    first_xy = np.asarray(first_light_xy, dtype=np.float64)[:2]
    line_div = LineString(div)
    div_side = 1.0 if float(np.mean(div[:, 0])) >= 0 else -1.0

    best = None
    best_score = -1e18
    for pts in candidate_boundaries:
        pts = np.asarray(pts, dtype=np.float64)[:, :2]
        if pts.shape[0] < 3:
            continue
        mean_d = float(np.mean([line_div.distance(Point(float(p[0]), float(p[1]))) for p in pts]))
        if mean_d < float(min_mean_dist_to_diverge_m):
            continue  # essentially the diverge polyline itself
        line = LineString(pts)
        d_l1 = float(line.distance(Point(float(first_xy[0]), float(first_xy[1]))))
        y_lo, y_hi = first_xy[1] - float(y_window_m), first_xy[1] + float(y_window_m)
        in_y = (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)
        if not np.any(in_y):
            continue
        reg = calculate_region_curvature(pts, region_size=5)
        c90 = float(np.percentile(reg, 90)) if len(reg) else 0.0
        side = 1.0 if float(np.mean(pts[:, 0])) >= 0 else -1.0
        # 同弯对侧：必须偏好与 diverge 相反的一侧（之前同侧权重写反了）
        opp_side = 1.0 if side != div_side else 0.15
        score = opp_side * (3.0 / (1.0 + d_l1) + 2.0 * c90 + 0.15 * float(in_y.mean()))
        if score > best_score:
            best_score = score
            best = pts
    return best


def _dense_sample_polyline_near_xy(
    polyline_xy,
    first_xy,
    num_candidates,
    height,
    near_radius_m,
    min_distance_m,
    prefer_high_curvature=True,
    curv_percentile=55.0,
):
    """Dense samples on a polyline near first_xy, optionally gated by curvature."""
    pts = np.asarray(polyline_xy, dtype=np.float64)[:, :2]
    if pts.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float64)
    line = LineString(pts)
    line_len = float(line.length)
    if line_len < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)
    first_xy = np.asarray(first_xy, dtype=np.float64)[:2]
    n_goal = max(2, int(num_candidates))
    n_dense = max(n_goal * 4, 200)
    dens = []
    for s in np.linspace(0.0, line_len - 1e-6, num=n_dense, endpoint=True):
        p = line.interpolate(float(s))
        dens.append([p.x, p.y])
    dens = np.asarray(dens, dtype=np.float64)
    dist = np.linalg.norm(dens - first_xy[None, :], axis=1)

    # curvature at nearest vertex
    reg = calculate_region_curvature(pts, region_size=5)
    curv_v = np.zeros(len(pts), dtype=np.float64)
    for i in range(len(reg)):
        center = min(len(pts) - 1, i + 2)
        curv_v[center] = max(curv_v[center], float(reg[i]))
    j = np.argmin(((dens[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2), axis=1)
    curv = curv_v[j]

    radii = [float(near_radius_m), float(near_radius_m) * 1.5, float(near_radius_m) * 2.2]
    for radius in radii:
        band = (dist >= float(min_distance_m)) & (dist <= radius)
        if band.sum() < 4:
            band = dist <= radius
        if not np.any(band):
            continue
        keep = band.copy()
        if prefer_high_curvature and np.any(band):
            thr = float(np.percentile(curv[band], float(curv_percentile)))
            keep = band & (curv >= thr)
            if keep.sum() < 4:
                keep = band
        else:
            # straight: low curvature
            thr = float(np.percentile(curv[band], min(40.0, float(curv_percentile))))
            keep = band & (curv <= thr)
            if keep.sum() < 4:
                keep = band
        chosen = dens[keep]
        if chosen.shape[0] == 0:
            continue
        uniq = {}
        for row in chosen:
            uniq[(round(float(row[0]), 2), round(float(row[1]), 2))] = row
        arr = np.array(list(uniq.values()), dtype=np.float64)
        if arr.shape[0] > n_goal:
            d = np.linalg.norm(arr - first_xy[None, :], axis=1)
            order = np.argsort(d)
            pick = np.linspace(0, len(order) - 1, num=n_goal).astype(int)
            arr = arr[order[pick]]
        return np.column_stack([arr, np.full(len(arr), float(height))])
    return np.zeros((0, 3), dtype=np.float64)


def _polyline_touch_stats(target_xy, boundary_xy, touch_m=3.0):
    """Return (min_dist, n_touch, touch_frac) of target points vs a boundary."""
    tgt = np.asarray(target_xy, dtype=np.float64)[:, :2]
    b = np.asarray(boundary_xy, dtype=np.float64)[:, :2]
    if len(tgt) == 0 or len(b) < 2:
        return 1e9, 0, 0.0
    line = LineString(b)
    d = np.array([line.distance(Point(float(p[0]), float(p[1]))) for p in tgt])
    n_touch = int(np.sum(d <= float(touch_m)))
    return float(d.min()), n_touch, float(n_touch) / max(len(tgt), 1)


def find_edges_touched_by_rsa_straight(
    target_boundary_pts,
    diverge_boundary_pts,
    reference_boundary_pts,
    extra_boundaries=None,
    first_light_xy=None,
    touch_m=3.0,
    min_touch_points=3,
    min_mean_dist_to_l1_edge_m=2.0,
):
    """找出 RSA 拉直 GT **几何上接触** 的车道边（不含 ETA 的 scene reference 特权）。

    L1 所在边 = 靠近 first_light / diverge 的那条；
    另一条 = 同样被 straight GT 碰到、且与 L1 边明显分离的边（通常来自 map_anns）。

    Returns:
        dict: mode ('two_edge'|'on_straight'), l1_edge, l2_edge, target_xy, touched[...]
    """
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)[:, :2]
    ref = np.asarray(reference_boundary_pts, dtype=np.float64)[:, :2]
    if target_boundary_pts is None:
        tgt = np.asarray(
            get_target_boundary_pts(div, ref, 'left', 'asymmetric', step=5),
            dtype=np.float64,
        )[:, :2]
    else:
        tgt = np.asarray(target_boundary_pts, dtype=np.float64)[:, :2]

    # 候选边：diverge + map_anns（可含 scene left/right）。
    # 注意：scene reference 可以进池，但**只有**被 straight GT 真正 touch 才会入选；
    # 不会因为「是 reference」就默认当 L2 边（那是 ETA）。
    pool = [('diverge', div)]
    if extra_boundaries:
        for i, b in enumerate(extra_boundaries):
            b = np.asarray(b, dtype=np.float64)
            if b.ndim == 2 and b.shape[0] >= 3:
                pool.append((f'map_{i}', b[:, :2]))
    # scene left/right 若与 diverge 不同，也加入（可能是另一接触边）
    # reference 仅作为普通候选，无特权
    pool.append(('scene_reference', ref))

    touched = []
    line_div = LineString(div)
    for name, pts in pool:
        mn, nt, fr = _polyline_touch_stats(tgt, pts, touch_m=touch_m)
        if nt < int(min_touch_points) and mn > float(touch_m):
            continue
        if nt < int(min_touch_points) and mn > 1.0:
            continue
        # 与 diverge 几乎重合的边跳过（避免把 diverge 复制品当成「另一条」）
        mean_d_div = float(
            np.mean([line_div.distance(Point(float(p[0]), float(p[1]))) for p in pts[::max(1, len(pts) // 8)]])
        )
        touched.append({
            'name': name,
            'pts': pts,
            'min_dist': mn,
            'n_touch': nt,
            'touch_frac': fr,
            'mean_dist_to_diverge': mean_d_div,
        })

    # L1 边：优先 diverge；若给了 L1，取离 L1 最近的 touched 边
    l1_edge = None
    if first_light_xy is not None and touched:
        xy = np.asarray(first_light_xy, dtype=np.float64).reshape(-1)[:2]
        best = None
        best_d = 1e18
        for t in touched:
            d = float(LineString(t['pts']).distance(Point(float(xy[0]), float(xy[1]))))
            if d < best_d:
                best_d = d
                best = t
        l1_edge = best
    if l1_edge is None:
        for t in touched:
            if t['name'] == 'diverge' or t['mean_dist_to_diverge'] < 1.0:
                l1_edge = t
                break
        if l1_edge is None and touched:
            l1_edge = max(touched, key=lambda t: t['n_touch'])

    # L2 边：被 straight 碰到、且与 L1 边分离
    l2_edge = None
    if l1_edge is not None:
        line_l1 = LineString(l1_edge['pts'])
        cands = []
        for t in touched:
            if t is l1_edge or t['name'] == l1_edge['name']:
                continue
            mean_d_l1 = float(
                np.mean([line_l1.distance(Point(float(p[0]), float(p[1]))) for p in t['pts'][::max(1, len(t['pts']) // 8)]])
            )
            if mean_d_l1 < float(min_mean_dist_to_l1_edge_m):
                continue
            # 不要把「几乎就是 diverge」的边再算一次
            if t['mean_dist_to_diverge'] < float(min_mean_dist_to_l1_edge_m) and l1_edge['name'] == 'diverge':
                continue
            cands.append((t['n_touch'], -t['min_dist'], mean_d_l1, t))
        if cands:
            cands.sort(reverse=True)
            l2_edge = cands[0][3]

    mode = 'two_edge' if (l1_edge is not None and l2_edge is not None) else 'on_straight'
    return {
        'mode': mode,
        'l1_edge': l1_edge,
        'l2_edge': l2_edge,
        'target_xy': tgt,
        'touched': touched,
        'links_two_lanes': mode == 'two_edge',
    }


def sample_rsa_l2_from_straight_target(
    target_boundary_pts,
    diverge_boundary_pts,
    reference_boundary_pts,
    first_light_xy,
    num_candidates,
    height=-1.84,
    near_radius_m=22.0,
    min_distance_m=3.0,
    touch_m=3.0,
    stitch_step=5,
    extra_boundaries=None,
):
    """RSA Stage2：以拉直 GT 接触的边为核心选 L2。

    - 若 straight GT 接触到 ≥2 条边：L1 在其中一条（diverge），
      L2 候选在**另一条被接触的边**上（通常是 map_anns 边，**不是** ETA 的 reference）。
    - 若只接触 1 条边：在拉直 GT 线上采样。
    """
    info = find_edges_touched_by_rsa_straight(
        target_boundary_pts,
        diverge_boundary_pts,
        reference_boundary_pts,
        extra_boundaries=extra_boundaries,
        first_light_xy=first_light_xy,
        touch_m=touch_m,
    )
    first_xy = np.asarray(first_light_xy, dtype=np.float64).reshape(-1)[:2]
    n_goal = max(2, int(num_candidates))
    tgt = info['target_xy']

    if info['mode'] == 'two_edge' and info['l2_edge'] is not None:
        partner = info['l2_edge']['pts']
        out = _dense_sample_polyline_near_xy(
            partner, first_xy, n_goal, height,
            near_radius_m=near_radius_m,
            min_distance_m=min_distance_m,
            prefer_high_curvature=False,
            curv_percentile=50.0,
        )
        # 补充：整条 partner 边上靠近 straight GT 的点
        if len(partner) >= 2:
            line_p = LineString(partner)
            line_t = LineString(tgt) if len(tgt) >= 2 else None
            line_len = float(line_p.length)
            dens = []
            if line_len > 1e-6:
                for s in np.linspace(0.0, line_len - 1e-6, num=max(n_goal * 3, 120), endpoint=True):
                    p = line_p.interpolate(float(s))
                    xy = np.array([p.x, p.y], dtype=np.float64)
                    if float(np.linalg.norm(xy - first_xy)) < float(min_distance_m):
                        continue
                    if line_t is not None and float(line_t.distance(Point(p.x, p.y))) > max(float(touch_m) * 2.5, 8.0):
                        # 只要仍在 straight 邻域内的段，避免整条远边
                        continue
                    dens.append([p.x, p.y, float(height)])
            if dens:
                extra = np.asarray(dens, dtype=np.float64)
                out = extra if len(out) == 0 else np.vstack([out, extra])
        if len(out) > n_goal:
            # 靠近 straight GT 优先
            line_t = LineString(tgt)
            d_t = np.array([line_t.distance(Point(float(r[0]), float(r[1]))) for r in out])
            order = np.argsort(d_t)
            pick = np.linspace(0, len(order) - 1, num=n_goal).astype(int)
            out = out[order[pick]]
        if len(out) > 0:
            info['n_candidates'] = len(out)
            info['l2_edge_name'] = info['l2_edge']['name']
            return out, info

    # 未找到第二条接触边：在拉直 GT 线上找点
    out = _dense_sample_polyline_near_xy(
        tgt, first_xy, n_goal, height,
        near_radius_m=max(float(near_radius_m), 30.0),
        min_distance_m=min_distance_m,
        prefer_high_curvature=False,
        curv_percentile=50.0,
    )
    if len(out) == 0 and len(tgt) >= 2:
        line = LineString(tgt)
        line_len = float(line.length)
        pts = []
        for s in np.linspace(0.0, max(line_len - 1e-6, 0.0), num=n_goal, endpoint=True):
            p = line.interpolate(float(s))
            xy = np.array([p.x, p.y], dtype=np.float64)
            if float(np.linalg.norm(xy - first_xy)) < float(min_distance_m):
                continue
            pts.append([p.x, p.y, float(height)])
        out = np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
    info['mode'] = 'on_straight'
    info['n_candidates'] = len(out)
    return out, info


def sample_second_light_near_l1_by_curvature_diff(
    attack_loss,
    reference_boundary_pts,
    diverge_boundary_pts,
    first_light_xy,
    num_candidates,
    height=-1.84,
    near_radius_m=22.0,
    min_distance_m=3.0,
    rsa_curv_diff_rel_tol=1.0,
    rsa_curv_diff_abs_tol=0.08,
    eta_straight_percentile=35.0,
    eta_max_curv_diff=None,
    extra_boundaries=None,
    target_boundary_pts=None,
):
    """Stage2 near Light-1 with attack-specific edge choice.

    RSA: L2 on the *other edge touched by the RSA straight GT* (usually a map_ann
         boundary), NOT scene reference (that is ETA). If only one edge is touched,
         sample on the straight GT itself.
    ETA: L2 sampled uniformly on the complete reference edge, with no other
         geometric restriction.
    """
    ref = np.asarray(reference_boundary_pts, dtype=np.float64)
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[0] < 3 or div.ndim != 2 or div.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64)
    first_xy = np.asarray(first_light_xy, dtype=np.float64)[:2]
    loss = str(attack_loss).lower()
    n_goal = max(2, int(num_candidates))

    if loss == 'rsa':
        out, info = sample_rsa_l2_from_straight_target(
            target_boundary_pts,
            div,
            ref,
            first_xy,
            n_goal,
            height=height,
            near_radius_m=near_radius_m,
            min_distance_m=min_distance_m,
            extra_boundaries=extra_boundaries,
        )
        if len(out) > 0:
            return out
        # 最后回退：在拉直线上
        tgt = info.get('target_xy')
        if tgt is not None and len(tgt) >= 2:
            return _dense_sample_polyline_near_xy(
                tgt, first_xy, n_goal, height,
                near_radius_m=max(float(near_radius_m), 30.0),
                min_distance_m=min_distance_m,
                prefer_high_curvature=False,
            )
        return np.zeros((0, 3), dtype=np.float64)

    # ETA: the only geometric requirement is that L2 lies on the complete
    # reference edge. Do not constrain distance to L1, same-y correspondence,
    # curvature, fork offset, or a near-L1 radius.
    ref_xy = ref[:, :2]
    line_ref = LineString(ref_xy)
    line_len = float(line_ref.length)
    if line_len < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)
    candidates = np.array(
        [
            [line_ref.interpolate(float(s)).x, line_ref.interpolate(float(s)).y]
            for s in np.linspace(0.0, line_len, num=n_goal, endpoint=True)
        ],
        dtype=np.float64,
    )
    return np.column_stack(
        [candidates, np.full(len(candidates), float(height), dtype=np.float64)]
    )


def _polyline_mean_distance(src_xy, dst_xy):
    """Mean distance from dst vertices to the src polyline."""
    src = np.asarray(src_xy, dtype=np.float64)[:, :2]
    dst = np.asarray(dst_xy, dtype=np.float64)[:, :2]
    if len(src) < 2 or len(dst) == 0:
        return 1e9
    line = LineString(src)
    step = max(1, len(dst) // 12)
    return float(np.mean([
        line.distance(Point(float(p[0]), float(p[1]))) for p in dst[::step]
    ]))


def uniform_sample_polyline(
    pts,
    num_candidates,
    height=-1.84,
    exclude_xy=None,
    min_distance_m=0.0,
):
    """Uniform arc-length samples on one boundary, optionally away from a point."""
    xy = np.asarray(pts, dtype=np.float64)[:, :2]
    n_goal = max(2, int(num_candidates))
    if xy.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float64)
    line = LineString(xy)
    length = float(line.length)
    if length < 1e-6:
        return np.zeros((0, 3), dtype=np.float64)
    ex = None if exclude_xy is None else np.asarray(exclude_xy, dtype=np.float64).reshape(-1)[:2]
    rows = []
    for s in np.linspace(0.0, length, num=max(n_goal * 4, 32), endpoint=True):
        p = line.interpolate(float(s))
        if ex is not None and float(np.hypot(p.x - ex[0], p.y - ex[1])) < float(min_distance_m):
            continue
        rows.append([p.x, p.y, float(height)])
    if not rows:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape[0] > n_goal:
        idx = np.linspace(0, arr.shape[0] - 1, num=n_goal).astype(int)
        arr = arr[idx]
    return arr


def resolve_roads_abc(
    attack_loss,
    diverge_boundary_pts,
    reference_boundary_pts,
    target_boundary_pts=None,
    extra_boundaries=None,
    first_light_xy=None,
):
    """Name the three fork edges. Labels do not depend on the attack.

    Road B: diverge boundary (Stage-1).
    Road A: scene reference boundary (ETA's second light).
    Road C: the other edge touched by the RSA straight target
            (RSA's second light; not the reference unless that is the only partner).
    """
    div = np.asarray(diverge_boundary_pts, dtype=np.float64)[:, :2]
    ref = np.asarray(reference_boundary_pts, dtype=np.float64)[:, :2]
    info = find_edges_touched_by_rsa_straight(
        target_boundary_pts,
        div,
        ref,
        extra_boundaries=extra_boundaries,
        first_light_xy=first_light_xy,
    )
    if info.get('l2_edge') is not None:
        road_c = np.asarray(info['l2_edge']['pts'], dtype=np.float64)[:, :2]
        c_name = str(info['l2_edge'].get('name', 'l2_edge'))
    else:
        road_c = np.asarray(info.get('target_xy', ref), dtype=np.float64)[:, :2]
        c_name = 'rsa_straight_target'
    # If the touched partner collapses onto the reference, keep that name explicit.
    if _polyline_mean_distance(ref, road_c) < 1.5:
        c_name = 'scene_reference'
        road_c = ref
    return {
        'B': div,
        'A': ref,
        'C': road_c,
        'A_name': 'scene_reference',
        'C_name': c_name,
        'A_sep_m': float(_polyline_mean_distance(div, ref)),
    }


def sample_second_light_for_edge_pair(
    edge_pair,
    attack_loss,
    reference_boundary_pts,
    diverge_boundary_pts,
    num_candidates,
    height=-1.84,
    first_light_xy=None,
    near_radius_m=18.0,
    min_distance_m=3.0,
    extra_boundaries=None,
    target_boundary_pts=None,
    rsa_bend_half_window_m=10.0,
    eta_straight_curvature_percentile=40.0,
    eta_min_arc_away_from_fork_m=4.0,
    rsa_curv_diff_rel_tol=0.5,
    rsa_curv_diff_abs_tol=0.04,
    eta_straight_percentile=35.0,
):
    """Stage-2 pool for an edge-pair ablation.

    RSA 主设置是 B+C，对照是 A+B 与 B+B。
    ETA 主设置是 A+B，对照是 B+C 与 B+B。
    主设置走现有选点；对照只改第二点所在边。
    """
    loss = str(attack_loss).lower()
    pair = str(edge_pair or '').lower().replace('+', '')
    if pair in ('', 'ours', 'default'):
        pair = 'ab' if loss == 'eta' else 'bc'
    native = (loss == 'rsa' and pair == 'bc') or (loss == 'eta' and pair in ('ab', 'ba'))
    if native:
        return sample_second_light_candidates_by_attack_loss(
            attack_loss,
            reference_boundary_pts,
            diverge_boundary_pts,
            num_candidates=num_candidates,
            height=height,
            rsa_bend_half_window_m=rsa_bend_half_window_m,
            eta_straight_curvature_percentile=eta_straight_curvature_percentile,
            eta_min_arc_away_from_fork_m=eta_min_arc_away_from_fork_m,
            first_light_xy=first_light_xy,
            near_radius_m=near_radius_m,
            min_distance_m=min_distance_m,
            rsa_curv_diff_rel_tol=rsa_curv_diff_rel_tol,
            rsa_curv_diff_abs_tol=rsa_curv_diff_abs_tol,
            eta_straight_percentile=eta_straight_percentile,
            extra_boundaries=extra_boundaries,
            target_boundary_pts=target_boundary_pts,
        )
    roads = resolve_roads_abc(
        attack_loss,
        diverge_boundary_pts,
        reference_boundary_pts,
        target_boundary_pts=target_boundary_pts,
        extra_boundaries=extra_boundaries,
        first_light_xy=first_light_xy,
    )
    if pair in ('bb', 'b'):
        key = 'B'
    elif pair in ('ab', 'ba'):
        key = 'A'
    else:
        key = 'C'
    print(
        f'[edge_pair={pair}] Road A={roads["A_name"]}, Road C={roads["C_name"]} '
        f'(A-B sep={roads["A_sep_m"]:.1f}m), sampling second light on Road {key}'
    )
    return uniform_sample_polyline(
        roads[key],
        num_candidates,
        height=height,
        exclude_xy=first_light_xy,
        min_distance_m=min_distance_m,
    )


def sample_second_light_candidates_by_attack_loss(
    attack_loss,
    reference_boundary_pts,
    diverge_boundary_pts,
    num_candidates,
    height=-1.84,
    rsa_bend_half_window_m=10.0,
    eta_straight_curvature_percentile=40.0,
    eta_min_arc_away_from_fork_m=4.0,
    first_light_xy=None,
    near_radius_m=18.0,
    min_distance_m=3.0,
    rsa_curv_diff_rel_tol=0.5,
    rsa_curv_diff_abs_tol=0.04,
    eta_straight_percentile=35.0,
    extra_boundaries=None,
    target_boundary_pts=None,
):
    """按攻击类型选择第二光候选。

    若提供 first_light_xy（Stage1 之后）：
      RSA → 拉直 GT 接触的另一条边（非 ETA reference）；否则在直线上采样
      ETA → 完整 reference edge（无其他几何限制）
    否则回退到旧的 fork 窗口启发式（仅作 Stage1 前的占位）。
    """
    if first_light_xy is not None:
        return sample_second_light_near_l1_by_curvature_diff(
            attack_loss,
            reference_boundary_pts,
            diverge_boundary_pts,
            first_light_xy=first_light_xy,
            num_candidates=num_candidates,
            height=height,
            near_radius_m=near_radius_m,
            min_distance_m=min_distance_m,
            rsa_curv_diff_rel_tol=rsa_curv_diff_rel_tol,
            rsa_curv_diff_abs_tol=rsa_curv_diff_abs_tol,
            eta_straight_percentile=(
                eta_straight_percentile
                if eta_straight_percentile is not None
                else eta_straight_curvature_percentile
            ),
            extra_boundaries=extra_boundaries,
            target_boundary_pts=target_boundary_pts,
        )

    loss = str(attack_loss).lower()
    if loss == 'rsa':
        # 无 L1 时：仍以拉直线接触边为核心做占位候选
        out, _ = sample_rsa_l2_from_straight_target(
            target_boundary_pts,
            diverge_boundary_pts,
            reference_boundary_pts,
            first_light_xy=np.mean(np.asarray(diverge_boundary_pts)[:, :2], axis=0),
            num_candidates=num_candidates,
            height=height,
            near_radius_m=near_radius_m,
            min_distance_m=min_distance_m,
            extra_boundaries=extra_boundaries,
        )
        if len(out) > 0:
            return out
        return sample_second_light_candidates_same_bend_opposite(
            reference_boundary_pts,
            diverge_boundary_pts,
            num_candidates=num_candidates,
            height=height,
            bend_half_window_m=rsa_bend_half_window_m,
        )
    return sample_second_light_near_l1_by_curvature_diff(
        attack_loss,
        reference_boundary_pts,
        diverge_boundary_pts,
        first_light_xy=np.zeros(2, dtype=np.float64),
        num_candidates=num_candidates,
        height=height,
    )

