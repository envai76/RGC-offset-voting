"""Losses for 4_ablation_and_external.

`compute_loss` with default weights is the loss of method 08 (1_training/08_geometry_consistent_finetune.ipynb, cell 8).

Two things are added on top, both switched off by default:

1. Head ablation: a weight of 0 removes the term of that head from the loss (the head then receives no gradient).
2. Coupling (the new part): a differentiable *vote map*.  Every pixel casts a vote at (its position + its predicted offset).
   The vote is weighted by the predicted foreground probability of that pixel (mask head), lands where the offset head says
   (offset head), and - in the adaptive variant - is spread with a width that comes from the predicted local spacing
   (scale head).  The vote map is compared with the target centre map built from the dots.
   In the original loss every term compares ONE head with its own target; here three heads meet inside ONE differentiable term.
"""
import math

import torch
import torch.nn.functional as F

from rgc_data import HALO, MAX_SCALE_PX, MIN_SCALE_PX

LOSS_DEFAULTS = dict(
    fg=1.0, offset=4.0, direction=0.5, background=0.2, centroid=0.5, scale=0.5,     # weights of method 08
    density=0.0,                        # weight of the density-regression loss (0 = off): baseline only, uses the centroid head's output as the density map
    density_sigma=3.0, density_scale=100.0,   # each dot becomes a Gaussian that sums to 1; the target is multiplied by density_scale (count = sum / scale)
    vote=0.0,                           # weight of the vote-map loss (0 = off)
    vote_centroid_consistency=0.0,      # weight of: vote map must agree with the centroid-head prediction
    vote_adaptive_sigma=False,          # spread of every vote comes from the predicted spacing (scale head)
    vote_detach_mask=False,             # True: the vote weight is not trained through the vote loss
    vote_sigma=3.0,                     # fixed spread (pixels) when vote_adaptive_sigma is False
    vote_sigma_per_spacing=1.0 / 16.0,  # sigma = spacing / 16 (a spacing of 48 px gives sigma = 3 px)
    vote_sigma_min=1.5, vote_sigma_max=5.0, vote_levels=5,
)


# ------------------------------------------------------------------ terms of method 08 (copied)
def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    return (1 - (2 * (p * target).sum(dims) + eps) / (p.sum(dims) + target.sum(dims) + eps)).mean()


def gaussian_centroids(points, sigma=3., kernel_size=19):
    radius = kernel_size // 2
    x = torch.arange(-radius, radius + 1, device=points.device, dtype=points.dtype)
    k = torch.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * sigma ** 2))
    k = k / k.max()
    return F.conv2d(points, k[None, None], padding=radius).clamp(0, 1)


def cell_balanced_weights(target_offset, valid):
    b, _, h, w = target_offset.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=target_offset.device), torch.arange(w, device=target_offset.device), indexing='ij')
    result = torch.zeros_like(valid)
    for i in range(b):
        use = valid[i, 0] > 0
        endpoints = torch.stack([torch.round(xx[use] + target_offset[i, 0][use]), torch.round(yy[use] + target_offset[i, 1][use])], 1).long()
        _, inv, count = torch.unique(endpoints, dim=0, return_inverse=True, return_counts=True)
        weight = 1. / count[inv].float()
        weight = weight / (weight.mean() + 1e-6)
        result[i, 0][use] = weight
    return result


def weighted_valid_mean(values, valid, weights=None):
    mask = valid if weights is None else valid * weights
    if values.shape[1] != mask.shape[1]:
        mask = mask.expand(-1, values.shape[1], -1, -1)
    return (values * mask).sum() / (mask.sum() + 1e-6)


# ------------------------------------------------------------------ vote map (new)
def inverse_cell_area(target_offset, valid):
    """1 / (number of valid pixels of the same cell) at every valid pixel, 0 elsewhere. The cell is identified by its target centre."""
    b, _, h, w = target_offset.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=target_offset.device), torch.arange(w, device=target_offset.device), indexing='ij')
    result = torch.zeros_like(valid)
    for i in range(b):
        use = valid[i, 0] > 0
        if not bool(use.any()):
            continue
        endpoints = torch.stack([torch.round(xx[use] + target_offset[i, 0][use]), torch.round(yy[use] + target_offset[i, 1][use])], 1).long()
        _, inv, count = torch.unique(endpoints, dim=0, return_inverse=True, return_counts=True)
        result[i, 0][use] = 1. / count[inv].float()
    return result


def _gauss_kernel(sigma, device):
    radius = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum(), radius


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of a (B, C, H, W) tensor; every channel is blurred with the same sigma."""
    k, r = _gauss_kernel(float(sigma), x.device)
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='constant'), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='constant'), ky, groups=c)


def splat_bilinear(weights, qx, qy, height, width):
    """Differentiable bilinear splatting. weights: (B, K, N); qx, qy: (B, N) float positions. Returns (B, K, H, W)."""
    b, k, n = weights.shape
    x0, y0 = torch.floor(qx), torch.floor(qy)
    fx, fy = qx - x0, qy - y0
    out = torch.zeros(b, k, height * width, device=weights.device, dtype=weights.dtype)
    for dx, dy, share in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = (x0 + dx).long(), (y0 + dy).long()
        inside = ((xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)).to(weights.dtype)
        index = (yi.clamp(0, height - 1) * width + xi.clamp(0, width - 1))[:, None, :].expand(-1, k, -1)
        out.scatter_add_(2, index, weights * (share * inside)[:, None, :])
    return out.view(b, k, height, width)


def sigma_levels(cfg):
    return torch.linspace(cfg['vote_sigma_min'], cfg['vote_sigma_max'], int(cfg['vote_levels']))


def level_weights(sigma, levels):
    """Piecewise-linear assignment of every sigma to the two neighbouring levels. sigma: (B, N) -> (B, K, N); differentiable in sigma."""
    step = float(levels[1] - levels[0])
    return torch.clamp(1 - (sigma[:, None, :] - levels.to(sigma.device)[None, :, None]).abs() / step, min=0)


def spread_and_blur(splat, levels):
    """Blur channel k with levels[k] and rescale so that a unit vote gives a peak of 1 (same height as the target heat map)."""
    total = 0
    for k, sigma in enumerate(levels.tolist()):
        total = total + (2 * math.pi * sigma ** 2) * gaussian_blur(splat[:, k:k + 1], sigma)
    return total


def vote_map(pred, batch, cfg):
    """Differentiable vote map V (B, 1, H, W) with peak height ~1 per cell. Gradients reach the mask, offset and (adaptive) scale heads."""
    offset = pred['offset'].float()
    b, _, h, w = offset.shape
    mask_prob = torch.sigmoid(pred['mask'].float())
    if cfg['vote_detach_mask']:
        mask_prob = mask_prob.detach()
    max_offset = float(cfg.get('max_offset', 64.0))
    target_offset = batch['offset'].float().clamp(-max_offset, max_offset)
    inv_area = inverse_cell_area(target_offset, batch['offset_valid'].float())
    central = torch.zeros_like(inv_area)
    central[:, :, HALO:-HALO, HALO:-HALO] = 1
    background = central * (batch['foreground'].float() < .5).float()
    # Cell pixels vote with weight p / area (every cell sums to ~1). Central background pixels should not vote; if the mask head
    # wrongly lets them vote, each of them carries the weight of an average cell pixel (1 / mean cell area), so that a background
    # pixel is as loud as a cell pixel and not as loud as a whole cell.
    mean_area = (batch['offset_valid'].float().sum() / (inv_area.sum() + 1e-6)).detach().clamp(min=50.0)
    source = (mask_prob * (inv_area + background / mean_area)).reshape(b, 1, -1)
    yy, xx = torch.meshgrid(torch.arange(h, device=offset.device, dtype=torch.float32), torch.arange(w, device=offset.device, dtype=torch.float32), indexing='ij')
    qx = (xx[None] + offset[:, 0]).reshape(b, -1)
    qy = (yy[None] + offset[:, 1]).reshape(b, -1)
    if cfg['vote_adaptive_sigma']:
        spacing = MIN_SCALE_PX + pred['scale'].float().reshape(b, -1) * (MAX_SCALE_PX - MIN_SCALE_PX)
        sigma = torch.clamp(spacing * cfg['vote_sigma_per_spacing'], cfg['vote_sigma_min'], cfg['vote_sigma_max'])
        levels = sigma_levels(cfg)
        weights = source * level_weights(sigma, levels)
    else:
        levels = torch.tensor([float(cfg['vote_sigma'])])
        weights = source
    return spread_and_blur(splat_bilinear(weights, qx, qy, h, w), levels)


def target_heat(batch, cfg):
    """Target centre map for the vote loss: the fixed-sigma heat map of method 08, or (adaptive) Gaussians whose width follows the true spacing."""
    centroids = batch['centroid'].float()
    if not cfg['vote_adaptive_sigma']:
        return gaussian_centroids(centroids)
    b, _, h, w = centroids.shape
    scale = batch['scale'].float()
    levels = sigma_levels(cfg)
    k = len(levels)
    out = 0
    splat = torch.zeros(b, k, h, w, device=centroids.device)
    bi, _, yi, xi = torch.nonzero(centroids > .5, as_tuple=True)
    if len(bi) == 0:
        return torch.zeros_like(centroids)
    value = scale[bi, 0, yi, xi]
    spacing = torch.where(value > 0, MIN_SCALE_PX + value * (MAX_SCALE_PX - MIN_SCALE_PX), torch.full_like(value, 48.0))
    sigma = torch.clamp(spacing * cfg['vote_sigma_per_spacing'], cfg['vote_sigma_min'], cfg['vote_sigma_max'])
    share = level_weights(sigma[None], levels)[0]                     # (K, M)
    for j in range(k):
        splat[bi, j, yi, xi] = share[j]
    return spread_and_blur(splat, levels).clamp(max=1.0)


def soft_match(a, b, eps=1e-6):
    """Soft dice + normalised absolute error between two non-negative maps (peak ~1). 0 means identical."""
    dims = (1, 2, 3)
    # squared denominators: identical soft maps give exactly 0 (with plain sums a Gaussian map would never get below 0.5)
    dice = 1 - (2 * (a * b).sum(dims) + eps) / ((a * a).sum(dims) + (b * b).sum(dims) + eps)
    l1 = (a - b).abs().sum(dims) / (b.detach().sum(dims) + 1.0)
    return (0.5 * dice + 0.5 * l1).mean()


# ------------------------------------------------------------------ total loss
def compute_loss(pred, batch, cfg=None, max_offset=64.0):
    w = {**LOSS_DEFAULTS, **(cfg or {}), 'max_offset': max_offset}
    fg = batch['foreground'].float()
    valid = batch['target_valid'].float()
    target = batch['offset'].float().clamp(-max_offset, max_offset)
    centroids = batch['centroid'].float()
    scale = batch['scale'].float()
    central = torch.zeros_like(valid)
    central[:, :, HALO:-HALO, HALO:-HALO] = 1
    zero = torch.zeros((), device=valid.device)
    stats = {k: zero for k in ('fg', 'offset_norm', 'direction', 'background_offset', 'centroid_gaussian', 'scale_centroid', 'vote', 'vote_centroid', 'density')}
    total = zero

    if w['fg'] > 0:
        stats['fg'] = .5 * F.binary_cross_entropy_with_logits(pred['mask'], fg) + .5 * dice_loss(pred['mask'], fg)
        total = total + w['fg'] * stats['fg']

    balance = cell_balanced_weights(target, valid)
    pred_n = pred['offset'] / max_offset
    target_n = target / max_offset
    stats['offset_norm'] = weighted_valid_mean(F.smooth_l1_loss(pred_n, target_n, reduction='none', beta=.03), valid, balance)
    direction = 1 - (F.normalize(pred['offset'], dim=1, eps=1e-6) * F.normalize(target, dim=1, eps=1e-6)).sum(1, keepdim=True)
    stats['direction'] = weighted_valid_mean(direction, valid, balance)
    background = central * (fg < .5).float()
    stats['background_offset'] = weighted_valid_mean(pred_n.abs(), background)
    total = total + w['offset'] * stats['offset_norm'] + w['direction'] * stats['direction'] + w['background'] * stats['background_offset']

    heat = gaussian_centroids(centroids)
    if w['centroid'] > 0:
        stats['centroid_gaussian'] = .5 * F.binary_cross_entropy_with_logits(pred['centroid'], heat) + .5 * dice_loss(pred['centroid'], heat)
        total = total + w['centroid'] * stats['centroid_gaussian']

    if w['density'] > 0:
        target_density = gaussian_blur(centroids, w['density_sigma']) * w['density_scale']
        stats['density'] = F.mse_loss(pred['centroid'].float(), target_density)
        total = total + w['density'] * stats['density']

    if w['scale'] > 0:
        stats['scale_centroid'] = weighted_valid_mean(F.smooth_l1_loss(pred['scale'], scale, reduction='none'), centroids * central)
        total = total + w['scale'] * stats['scale_centroid']

    if w['vote'] > 0 or w['vote_centroid_consistency'] > 0:
        with torch.autocast(device_type=valid.device.type, enabled=False):
            votes = vote_map(pred, batch, w)[:, :, HALO:-HALO, HALO:-HALO]
            if w['vote'] > 0:
                target_votes = target_heat(batch, w)[:, :, HALO:-HALO, HALO:-HALO]
                stats['vote'] = soft_match(votes, target_votes)
                total = total + w['vote'] * stats['vote']
            if w['vote_centroid_consistency'] > 0:
                centre_pred = torch.sigmoid(pred['centroid'].float())[:, :, HALO:-HALO, HALO:-HALO]
                stats['vote_centroid'] = soft_match(votes, centre_pred)
                total = total + w['vote_centroid_consistency'] * stats['vote_centroid']

    stats['total'] = total
    return total, stats
