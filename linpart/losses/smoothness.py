"""Spatial smoothness (Eq. 6): total variation of the part maps, reduced across image edges."""
import torch
import torch.nn.functional as F

from linpart.losses.foreground import mix_with_neighbours


def colour_weights(images, side):
    """Weights of the horizontally and the vertically adjacent tokens of a grid with this side.

    They decrease with the distance between the mean colours of the two patches, in the normalized colours that the
    backbone receives, and have mean 1 in each image.
    """
    colours = F.adaptive_avg_pool2d(images.float(), side)
    across = (colours[..., 1:] - colours[..., :-1]).pow(2).sum(1)
    down = (colours[..., 1:, :] - colours[..., :-1, :]).pow(2).sum(1)
    median = torch.cat([across.flatten(1), down.flatten(1)], 1).median(1).values[:, None, None].clamp(min=1e-6)
    across, down = torch.exp(-across / (2 * median)), torch.exp(-down / (2 * median))
    mean = (across.sum((1, 2)) + down.sum((1, 2))) / (across[0].numel() + down[0].numel())
    mean = mean[:, None, None].clamp(min=1e-6)
    return across / mean, down / mean


def attended_tokens(attention, neighbours, mix):
    """Tokens [B, N] of the object that the class token sees: those with more than the mean attention.

    attention is relative to its mean over the image and is mixed with that of the neighbours, as the target of
    the foreground anchor is.
    """
    return mix_with_neighbours(attention / (1 + attention), neighbours, mix) > 0.5


def smoothness_loss(parts, images, inside):
    """Weighted differences of the part probabilities of adjacent tokens.

    inside [B, N] marks the tokens of the object. Two tokens on different sides of its outline are smoothed only as
    far as both are assigned to parts.
    """
    side = int(parts.shape[2] ** 0.5)
    maps, inside = parts.unflatten(2, (side, side)), inside.unflatten(1, (side, side))
    foreground = maps.detach().sum(1)
    across, down = colour_weights(images, side)
    across = torch.where(inside[..., 1:] != inside[..., :-1],
                         across * torch.minimum(foreground[..., 1:], foreground[..., :-1]), across)
    down = torch.where(inside[:, 1:] != inside[:, :-1],
                       down * torch.minimum(foreground[:, 1:], foreground[:, :-1]), down)
    horizontal = ((maps[..., 1:] - maps[..., :-1]).abs().sum(1) * across).mean()
    vertical = ((maps[..., 1:, :] - maps[..., :-1, :]).abs().sum(1) * down).mean()
    return horizontal + vertical
