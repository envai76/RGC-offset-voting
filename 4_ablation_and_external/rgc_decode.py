"""Full-image prediction (tiles + flip test-time averaging) and the vote decoder.

Ported from 2_decoder/10_tier1_refined_calibration_evaluation.ipynb (cell 7). One function, `decode`, covers the OLD and the
TIER1 decoder and every step between them, switched by the flags of `DecoderConfig`:

    OLD   : tta=False, local_threshold=False, per_peak_radius=False   (global threshold, one radius from the median spacing)
    TIER1 : tta=True,  local_threshold=True,  per_peak_radius=True    (local threshold, radius from the predicted spacing at each peak)

`use_mask=False` and `constant_spacing=...` exist for the head-ablation variants (a network trained without the mask head or without
the scale head cannot supply those maps to the decoder).
"""
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter
from skimage.feature import peak_local_max

from rgc_data import HALO, INPUT_SIZE, MAX_SCALE_PX, MIN_SCALE_PX, VALID_SIZE, robust_normalize

VOTE_SIGMA = 3.0
MIN_OFFSET_MAGNITUDE = 0.5
MAX_RAW_PEAKS = 2000
TTA_MODES = ('none', 'h', 'v', 'hv')


@dataclass(frozen=True)
class DecoderConfig:
    mask_threshold: float = 0.35
    std_factor: float = 2.0
    peak_distance: int = 5
    merge_factor: float = 0.3
    threshold_window: int = 64
    local_threshold: bool = True
    per_peak_radius: bool = True
    tta: bool = True
    use_mask: bool = True
    constant_spacing: Optional[float] = None     # not None: the scale head is ignored and this spacing (pixels) is used everywhere

    def but(self, **changes):
        return replace(self, **changes)


def config_from_record(record, **flags):
    """DecoderConfig from a frozen_decoder.json record of the original notebooks."""
    return DecoderConfig(mask_threshold=float(record['mask_threshold']), std_factor=float(record['std_factor']),
                         peak_distance=int(record['peak_distance']), merge_factor=float(record['merge_factor']),
                         threshold_window=int(record.get('threshold_window', 64)), **flags)


# ------------------------------------------------------------------ prediction
def positions(length, step):
    if length <= step:
        return [0]
    values = list(range(0, length - step + 1, step))
    if values[-1] != length - step:
        values.append(length - step)
    return values


@torch.inference_mode()
def predict_full_image(image_u8, net, device, batch_size=2):
    h, w = image_u8.shape
    core_h = max(VALID_SIZE, int(np.ceil(h / VALID_SIZE)) * VALID_SIZE)
    core_w = max(VALID_SIZE, int(np.ceil(w / VALID_SIZE)) * VALID_SIZE)
    pad_bottom, pad_right = core_h - h + HALO, core_w - w + HALO
    normalized = robust_normalize(image_u8)
    padded = cv2.copyMakeBorder(normalized, HALO, pad_bottom, HALO, pad_right, cv2.BORDER_REFLECT_101)
    accum = {'mask': np.zeros((core_h, core_w), np.float32), 'offset': np.zeros((2, core_h, core_w), np.float32),
             'scale': np.zeros((core_h, core_w), np.float32)}
    weight = np.zeros((core_h, core_w), np.float32)
    jobs = [(y, x) for y in positions(core_h, VALID_SIZE) for x in positions(core_w, VALID_SIZE)]
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        crops = [padded[y:y + INPUT_SIZE, x:x + INPUT_SIZE][None] for y, x in chunk]
        tensor = torch.from_numpy(np.stack(crops).astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            pred = net(tensor)
        pred = {k: v.float().cpu().numpy() for k, v in pred.items()}
        for b, (y, x) in enumerate(chunk):
            sy = sx = slice(HALO, HALO + VALID_SIZE)
            oy, ox = slice(y, y + VALID_SIZE), slice(x, x + VALID_SIZE)
            accum['mask'][oy, ox] += pred['mask'][b, 0, sy, sx]
            accum['offset'][:, oy, ox] += pred['offset'][b, :, sy, sx]
            accum['scale'][oy, ox] += pred['scale'][b, 0, sy, sx]
            weight[oy, ox] += 1
    for key in ('mask', 'scale'):
        accum[key] /= weight
    accum['offset'] /= weight[None]
    accum['mask_prob'] = 1 / (1 + np.exp(-np.clip(accum.pop('mask'), -30, 30)))
    return {k: (v[:, :h, :w] if v.ndim == 3 else v[:h, :w]) for k, v in accum.items()}


def flip_image(image, mode):
    if mode == 'none':
        return image
    if mode == 'h':
        return np.ascontiguousarray(image[:, ::-1])
    if mode == 'v':
        return np.ascontiguousarray(image[::-1, :])
    if mode == 'hv':
        return np.ascontiguousarray(image[::-1, ::-1])
    raise ValueError(mode)


def unflip_maps(mask_prob, offset, scale, mode):
    dx, dy = offset
    if mode == 'none':
        pass
    elif mode == 'h':
        mask_prob, scale = mask_prob[:, ::-1], scale[:, ::-1]
        dx, dy = -dx[:, ::-1], dy[:, ::-1]
    elif mode == 'v':
        mask_prob, scale = mask_prob[::-1, :], scale[::-1, :]
        dx, dy = dx[::-1, :], -dy[::-1, :]
    elif mode == 'hv':
        mask_prob, scale = mask_prob[::-1, ::-1], scale[::-1, ::-1]
        dx, dy = -dx[::-1, ::-1], -dy[::-1, ::-1]
    else:
        raise ValueError(mode)
    return np.ascontiguousarray(mask_prob), np.ascontiguousarray(np.stack([dx, dy])), np.ascontiguousarray(scale)


def predict_maps(image_u8, net, device, tta=True, modes=TTA_MODES, batch_size=2):
    """Returns (single_pass_maps, tta_maps). With tta=False only the unflipped pass is computed and tta_maps is None."""
    if not tta:
        return predict_full_image(image_u8, net, device, batch_size), None
    masks, offsets, scales, single = [], [], [], None
    for mode in modes:
        raw = predict_full_image(flip_image(image_u8, mode), net, device, batch_size)
        mask_prob, offset, scale = unflip_maps(raw['mask_prob'], raw['offset'], raw['scale'], mode)
        if mode == 'none':
            single = {'mask_prob': mask_prob, 'offset': offset, 'scale': scale}
        masks.append(mask_prob); offsets.append(offset); scales.append(scale)
    averaged = {'mask_prob': np.mean(masks, axis=0).astype(np.float32), 'offset': np.mean(offsets, axis=0).astype(np.float32),
                'scale': np.mean(scales, axis=0).astype(np.float32)}
    if single is None:
        single = predict_full_image(image_u8, net, device, batch_size)
    return single, averaged


# ------------------------------------------------------------------ decoder
def build_votes(pred, mask_threshold, use_mask=True):
    """Smoothed vote map and the boolean map of pixels that vote. Depends on the mask threshold only (not on the peak settings)."""
    dx, dy = pred['offset']
    h, w = dx.shape
    magnitude = np.hypot(dx, dy)
    safe = np.maximum(magnitude, 1e-6)
    coherence = np.hypot(uniform_filter(dx / safe, size=7), uniform_filter(dy / safe, size=7))
    valid = (np.isfinite(dx) & np.isfinite(dy) & (magnitude > MIN_OFFSET_MAGNITUDE)
             & (magnitude < 0.95 * float(magnitude.max() + 1e-6)) & (coherence > 0.05))
    if use_mask:
        valid &= pred['mask_prob'] >= mask_threshold
        weight = pred['mask_prob']
    else:
        weight = np.ones_like(dx)
    yy, xx = np.mgrid[:h, :w]
    tx = np.rint(xx[valid] + dx[valid]).astype(int)
    ty = np.rint(yy[valid] + dy[valid]).astype(int)
    inside = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
    vote = np.zeros((h, w), np.float32)
    np.add.at(vote, (ty[inside], tx[inside]), weight[valid][inside])
    return gaussian_filter(vote, VOTE_SIGMA), valid


def local_adaptive_threshold(smooth, std_factor, window):
    local_mean = uniform_filter(smooth, size=window)
    local_sq_mean = uniform_filter(smooth ** 2, size=window)
    local_std = np.sqrt(np.clip(local_sq_mean - local_mean ** 2, 0, None))
    return local_mean + std_factor * local_std


def find_peaks(smooth, std_factor, peak_distance, local_threshold, threshold_window=64):
    if local_threshold:
        threshold_map = local_adaptive_threshold(smooth, std_factor, threshold_window)
        candidates = peak_local_max(smooth, min_distance=int(peak_distance), threshold_abs=0.0, exclude_border=False, num_peaks=MAX_RAW_PEAKS)
        kept = [(r, c) for r, c in candidates if smooth[r, c] > threshold_map[r, c]]
    else:
        threshold = float(smooth.mean() + std_factor * smooth.std())
        found = peak_local_max(smooth, min_distance=int(peak_distance), threshold_abs=threshold, exclude_border=False, num_peaks=MAX_RAW_PEAKS)
        kept = [(r, c) for r, c in found]
    return np.asarray([(float(c), float(r)) for r, c in kept], np.float32).reshape(-1, 2)


def per_peak_radius(peak_xy, scale_map, merge_factor):
    x, y = int(round(peak_xy[0])), int(round(peak_xy[1]))
    h, w = scale_map.shape
    x, y = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
    spacing = MIN_SCALE_PX + float(scale_map[y, x]) * (MAX_SCALE_PX - MIN_SCALE_PX)
    return float(np.clip(merge_factor * spacing, 6, 18))


def peak_radii(peaks, pred, valid, cfg):
    if cfg.constant_spacing is None and cfg.per_peak_radius:
        return np.array([per_peak_radius(p, pred['scale'], cfg.merge_factor) for p in peaks], np.float32)
    if cfg.constant_spacing is not None:
        spacing = float(cfg.constant_spacing)
    else:
        scale_values = pred['scale'][valid]
        spacing = MIN_SCALE_PX + (float(np.median(scale_values)) if len(scale_values) else 0.5) * (MAX_SCALE_PX - MIN_SCALE_PX)
    return np.full(len(peaks), float(np.clip(cfg.merge_factor * spacing, 6, 18)), np.float32)


def merge_centers_local_radius(points, radii):
    points = np.asarray(points, np.float32).reshape(-1, 2)
    radii = np.asarray(radii, np.float32).reshape(-1)
    remaining = np.ones(len(points), bool)
    merged = []
    for i in range(len(points)):
        if not remaining[i]:
            continue
        members = remaining & (np.linalg.norm(points - points[i], axis=1) < radii[i] + radii)
        merged.append(points[members].mean(axis=0))
        remaining[members] = False
    return np.asarray(merged, np.float32).reshape(-1, 2)


def decode_from_votes(smooth, valid, pred, cfg):
    peaks = find_peaks(smooth, cfg.std_factor, cfg.peak_distance, cfg.local_threshold, cfg.threshold_window)
    if len(peaks) == 0:
        return peaks
    return merge_centers_local_radius(peaks, peak_radii(peaks, pred, valid, cfg))


def decode(pred, cfg):
    smooth, valid = build_votes(pred, cfg.mask_threshold, cfg.use_mask)
    return decode_from_votes(smooth, valid, pred, cfg)
