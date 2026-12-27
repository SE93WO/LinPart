"""Warp consistency (Eq. 8): the parts of affinely resampled tokens match those of the original tokens."""
import math

import torch
import torch.nn.functional as F


def random_affine(batch, config, device):
    """Rotation angle, translation and scale for each image."""
    angle = (torch.rand(batch, device=device) * 2 - 1) * math.radians(config.warp_degrees)
    shift = (torch.rand(batch, 2, device=device) * 2 - 1) * config.warp_translation
    low, high = config.warp_scale
    scale = torch.rand(batch, device=device) * (high - low) + low
    return angle, shift, scale


def sampling_grid(affine, side, inverse=False):
    """Positions [B, side, side, 2] at which F.grid_sample reads for an affine map or its inverse."""
    angle, shift, scale = affine
    cos, sin = torch.cos(angle), torch.sin(angle)
    x, y = shift.unbind(1)
    if inverse:
        scale = 1 / scale
        x, y = -scale * (cos * x + sin * y), scale * (sin * x - cos * y)
        sin = -sin
    rows = [[scale * cos, -scale * sin, x], [scale * sin, scale * cos, y]]
    theta = torch.stack([torch.stack(row, -1) for row in rows], 1)
    return F.affine_grid(theta, (len(angle), 1, side, side), align_corners=False)


def warp_tokens(tokens, affine):
    """Tokens [B, N, D] resampled with the affine maps. Positions outside the grid are zero."""
    side = int(tokens.shape[1] ** 0.5)
    maps = tokens.transpose(1, 2).unflatten(2, (side, side))
    warped = F.grid_sample(maps, sampling_grid(affine, side), align_corners=False)
    return warped.flatten(2).transpose(1, 2).contiguous()  # the memory layout affects how the head rounds in bfloat16


def warp_back(parts, affine):
    """Part maps [B, K, N] of the warped tokens, resampled to the original grid."""
    side = int(parts.shape[2] ** 0.5)
    maps = parts.unflatten(2, (side, side))
    return F.grid_sample(maps, sampling_grid(affine, side, inverse=True), align_corners=False).flatten(2)


def consistency_loss(parts, aligned, foreground):
    """1 - cosine similarity of the original and the realigned part maps, weighted by the original foreground."""
    weight = foreground.unsqueeze(1)
    return 1 - F.cosine_similarity(parts * weight, aligned * weight, dim=-1).mean()
