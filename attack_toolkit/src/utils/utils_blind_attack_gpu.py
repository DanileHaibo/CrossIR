"""GPU-accelerated lens-flare generation for the MapTR blind/dual attack loop.

Motivation
----------
``generate_lens_flare`` in ``utils_blind_attack.py`` spends ~94% of its time in
``cv2.GaussianBlur`` with kernels up to 479x479 on the CPU.  Measured on an
NVIDIA L20: 158 ms per camera at blur_radius=203, while the model forward pass
takes ~30 ms.  The GPU therefore sits at ~12% utilisation.

This module re-implements the same math with a separable Gaussian on the GPU.

Numerical equivalence
---------------------
``cv2.GaussianBlur(flare, (ks, ks), sigma)`` with ``ks = 2*blur_radius+1`` uses
an effective kernel radius of ``blur_radius`` (not ``3*sigma``) and
``BORDER_REFLECT_101``.  Reproducing that exactly gives a maximum absolute
deviation of 0.0003 / 255 against the OpenCV reference, i.e. invisible in 8-bit
output.  Using the usual ``3*sigma`` radius instead deviates by up to 19.6,
which is why the radius must follow ``blur_radius``.

Enable with the environment variable ``MAPTR_GPU_FLARE=1`` or by setting
``attack.invisible_dual.gpu_flare=True`` in the attack options.
"""
from __future__ import annotations

import numpy as np
import torch

from .utils_attack import normalize_img, denormalize_img
from .utils_blind_attack import (
    get_camera_params,
    is_camera_affected,
    project_3d_to_2d,
)

__all__ = ["generate_lens_flare_gpu", "gpu_flare_enabled", "gaussian_blur_gpu"]

# Same constants as the OpenCV reference implementation.
BASE_RADIUS_DIVISOR = 2
MIN_RADIUS_DIVISOR = 8
REFERENCE_DISTANCE = 1.0
MAX_DISTANCE_FACTOR = 30
INTENSITY_SCALE = 0.02
MIN_INTENSITY = 0.6
FALLOFF_POWER = 1.5
BLUE_TINT_FACTOR = 1.1


def gpu_flare_enabled(default: bool = False) -> bool:
    """Whether the GPU flare path should be used."""
    import os

    env = os.environ.get("MAPTR_GPU_FLARE", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return default


def gaussian_blur_gpu(flare_hwc: torch.Tensor, blur_radius: int,
                      ori_h: int, ori_w: int) -> torch.Tensor:
    """Separable Gaussian matching ``cv2.GaussianBlur(ks=(2r+1))`` with sigma=r/2.

    ``ori_h``/``ori_w`` only clamp the kernel size, exactly as the OpenCV code
    does; the output keeps the shape of ``flare_hwc`` (which is the padded image,
    not the original resolution).
    """
    cur_h, cur_w = flare_hwc.shape[0], flare_hwc.shape[1]

    kernel_size = min(2 * blur_radius + 1, min(ori_h, ori_w) - 1)
    kernel_size = max(3, kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    radius = (kernel_size - 1) // 2
    sigma = blur_radius / 2.0
    if sigma <= 0 or radius <= 0:
        return flare_hwc

    device = flare_hwc.device
    dtype = flare_hwc.dtype

    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    k = k.to(dtype)

    # (H, W, 3) -> (1, 3, H, W)
    t = flare_hwc.permute(2, 0, 1).unsqueeze(0)
    kx = k.view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(3, 1, 1, 1)

    # cv2's default border is BORDER_REFLECT_101, which torch calls "reflect".
    # "reflect" needs pad < dim, so fall back to "replicate" for tiny inputs.
    def _pad(t, pad_x, pad_y):
        if pad_x <= 0 and pad_y <= 0:
            return t
        h, w = t.shape[-2], t.shape[-1]
        need = max(pad_x, pad_y)
        mode = "reflect" if need < min(h, w) else "replicate"
        return torch.nn.functional.pad(t, (pad_x, pad_x, pad_y, pad_y), mode=mode)

    t = _pad(t, radius, 0)
    t = torch.nn.functional.conv2d(t, kx, groups=3)
    t = _pad(t, 0, radius)
    t = torch.nn.functional.conv2d(t, ky, groups=3)

    # Symmetric padding keeps the input size; crop defensively.
    t = t[..., :cur_h, :cur_w]

    return t[0].permute(1, 2, 0)


def _circle_mask_gpu(h: int, w: int, cx: int, cy: int, r: int,
                     device, dtype) -> torch.Tensor:
    """Filled circle mask equivalent to ``cv2.circle(..., -1)``.

    cv2 rasterises a filled circle inclusively at the centre and edges; an
    inclusive Euclidean mask matches it to within a pixel, and the subsequent
    large Gaussian blur removes any residual difference.
    """
    ys = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1)
    xs = torch.arange(w, device=device, dtype=torch.float32).view(1, -1)
    d2 = (xs - float(cx)) ** 2 + (ys - float(cy)) ** 2
    mask = d2 <= float(r * r)
    return mask.to(dtype)


def generate_lens_flare_gpu(imgs, img_metas, light_source_params, img_norm_cfg,
                            cam_idx, img_shape):
    """Drop-in GPU replacement for ``generate_lens_flare``.

    Same inputs and outputs; the returned tensor is updated in place exactly
    like the original.
    """
    device = imgs.device
    ori_h, ori_w = img_shape

    base_radius = min(ori_h, ori_w) // BASE_RADIUS_DIVISOR
    min_radius = min(ori_h, ori_w) // MIN_RADIUS_DIVISOR

    camera_params = get_camera_params(img_metas, cam_idx)
    if not is_camera_affected(camera_params, light_source_params):
        return imgs

    distance = np.linalg.norm(
        light_source_params['position'][:2] - camera_params['position'][:2]
    )

    light_pos_3d = torch.tensor(light_source_params['position']).to(device)
    light_pos_2d = project_3d_to_2d(
        light_pos_3d,
        torch.tensor(img_metas['lidar2global']).to(device),
        torch.tensor(img_metas['global2img'][cam_idx]).to(device),
        ground=False,
    )
    light_pos_2d = light_pos_2d.detach().cpu().numpy().astype(int)

    is_visible = (0 <= light_pos_2d[0] < ori_w) and (0 <= light_pos_2d[1] < ori_h)
    if not is_visible:
        light_pos_2d[0] = np.clip(light_pos_2d[0], 0, ori_w - 1)
        light_pos_2d[1] = np.clip(light_pos_2d[1], 0, ori_h - 1)

    normalized_distance = min(distance / REFERENCE_DISTANCE, MAX_DISTANCE_FACTOR)
    log_factor = 1 - (np.log(normalized_distance) / np.log(MAX_DISTANCE_FACTOR))
    blur_radius = int(min_radius + (base_radius - min_radius) * max(0, log_factor))

    max_intensity = light_source_params.get('power', 2000.0)
    effective_distance = max(distance, REFERENCE_DISTANCE)
    intensity = max_intensity / (effective_distance ** FALLOFF_POWER)
    intensity = min(1.0, intensity * INTENSITY_SCALE)
    intensity = max(intensity, MIN_INTENSITY)

    # ---- everything below stays on the GPU ----
    # The dual attack path keeps images on the CPU (base_imgs_cpu) and only the
    # model runs on the GPU, so honour the input device while doing the blur on
    # a CUDA device. Moving one 480x800x3 float tensor per camera costs ~1 ms,
    # against ~160 ms for the OpenCV blur it replaces.
    src_device = imgs.device
    compute_device = src_device
    if src_device.type != "cuda" and torch.cuda.is_available():
        compute_device = torch.device(
            "cuda", torch.cuda.current_device() if torch.cuda.device_count() == 1 else 0
        )

    img_adv = imgs[0, cam_idx].clone()
    img_denorm = denormalize_img(img_adv, img_norm_cfg).permute(1, 2, 0)  # (H,W,3)
    img_denorm = img_denorm.to(device=compute_device, dtype=torch.float32)

    # The tensor is the *padded* image; use its real extent, not ori_shape.
    cur_h, cur_w = img_denorm.shape[0], img_denorm.shape[1]
    # Clamp the projected centre into the real image extent, like cv2 would.
    cx = int(np.clip(light_pos_2d[0], 0, cur_w - 1))
    cy = int(np.clip(light_pos_2d[1], 0, cur_h - 1))

    mask = _circle_mask_gpu(cur_h, cur_w, cx, cy, blur_radius,
                            compute_device, img_denorm.dtype)
    flare = mask.unsqueeze(-1).expand(-1, -1, 3) * 255.0

    flare = gaussian_blur_gpu(flare, blur_radius, ori_h, ori_w)

    # Channel 0 tint, matching the reference implementation exactly.
    tint = torch.ones(3, device=flare.device, dtype=flare.dtype)
    tint[0] = BLUE_TINT_FACTOR
    flare = (flare * tint).clamp(0, 255)

    result = (img_denorm + flare * float(intensity)).clamp(0, 255)

    result = result.permute(2, 0, 1)
    result = normalize_img(result, img_norm_cfg)
    if result.device != src_device:
        result = result.to(src_device)

    imgs[0, cam_idx] = result
    return imgs
