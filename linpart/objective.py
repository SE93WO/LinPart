"""The training objective: a weighted sum of six losses (Eq. 1)."""
import torch

from linpart.losses.consistency import consistency_loss, random_affine, warp_back, warp_tokens
from linpart.losses.correspondence import correspondence_loss
from linpart.losses.foreground import anchor_loss, foreground_target, nearest_in_other_images
from linpart.losses.reconstruction import reconstruction_loss
from linpart.losses.smoothness import attended_tokens, smoothness_loss
from linpart.losses.usage import usage_loss


def objective(head, tokens, attention, images, valid, config):
    """Loss of a batch and its terms before weighting. Losses with coefficient 0 are left out.

    tokens [B, N, D] and attention [B, N] come from the backbone, images are the augmented images, and valid
    [B, H, W] marks their pixels that were not filled by reflection. Under autocast, the head runs in lower precision
    and the losses in full precision.
    """
    parts, background = head.assign(tokens)
    foreground = 1 - background
    if config.l_cons:
        with torch.autocast("cuda", enabled=False):
            affine = random_affine(len(tokens), config, tokens.device)
            warped = warp_tokens(tokens, affine)
        warped_parts, _ = head.assign(warped)

    terms = {}
    with torch.autocast("cuda", enabled=False):
        with torch.no_grad():
            neighbours = nearest_in_other_images(tokens, config.fg_neighbours)
            target = foreground_target(tokens, neighbours, valid, config)
            inside = attended_tokens(attention, neighbours, config.fg_mix)
        if config.l_cons:
            terms["cons"] = consistency_loss(parts, warp_back(warped_parts, affine), foreground)
        if config.l_tv:
            terms["tv"] = smoothness_loss(parts, images, inside)
        if config.l_fg:
            terms["fg"] = anchor_loss(foreground, target, config.fg_margin)
        if config.l_corr:
            terms["corr"] = correspondence_loss(tokens, parts, foreground, config)
        if config.l_rec:
            terms["rec"] = reconstruction_loss(tokens, parts, background)
        if config.l_use:
            terms["use"] = usage_loss(parts, foreground, config)
        loss = sum(getattr(config, f"l_{name}") * term for name, term in terms.items())
    return loss, terms
