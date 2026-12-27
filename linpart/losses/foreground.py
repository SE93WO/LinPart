"""Foreground anchor: an objectness target from the frozen features (Eq. 3) and the loss (Eq. 4)."""
import torch
import torch.nn.functional as F


def split_border(valid):
    """Splits the valid tokens [B, N] into those at the border of the valid region and those inside it."""
    B, N = valid.shape
    side = int(N ** 0.5)
    invalid = F.pad((~valid).float().reshape(B, 1, side, side), (1, 1, 1, 1), value=1.0)
    near_invalid = F.max_pool2d(invalid, 3, stride=1).flatten(1) > 0
    return valid & near_invalid, valid & ~near_invalid


def objectness(tokens, valid):
    """Projection of each token on the first principal component of its image, scaled to [0, 1].

    The sign makes the mean lower at the border than inside of the region of valid [B, N], which the augmentation did
    not fill by reflection. If that region has no border or no inside, the border of the image is used.
    """
    B = len(tokens)
    centred = tokens - tokens.mean(dim=1, keepdim=True)
    longest = centred.norm(dim=-1).argmax(dim=1)
    direction = F.normalize(centred[torch.arange(B, device=tokens.device), longest], dim=-1)
    for _ in range(15):  # power iteration
        projection = torch.einsum("bnd,bd->bn", centred, direction)
        direction = F.normalize(torch.einsum("bnd,bn->bd", centred, projection), dim=-1)
    score = torch.einsum("bnd,bd->bn", centred, direction)

    border, inside = split_border(valid)
    image_border, image_inside = split_border(torch.ones_like(valid))
    usable = (border.any(1) & inside.any(1)).unsqueeze(1)
    border, inside = torch.where(usable, border, image_border), torch.where(usable, inside, image_inside)
    difference = (score * inside).sum(1) / inside.sum(1) - (score * border).sum(1) / border.sum(1)
    score = score * torch.sign(difference).unsqueeze(1)
    low, high = score.amin(1, keepdim=True), score.amax(1, keepdim=True)
    return ((score - low) / (high - low).clamp(min=1e-6)).clamp(0, 1)


def nearest_in_other_images(tokens, k):
    """For each of the B*N tokens, the indices of its k most similar tokens in the other images."""
    B, N, _ = tokens.shape
    features = F.normalize(tokens, dim=-1).flatten(0, 1).half()
    image = torch.arange(B * N, device=tokens.device) // N
    nearest = []
    for block, own in zip(features.split(8192), image.split(8192)):  # in blocks, to save memory
        similarity = (block @ features.T).masked_fill_(own[:, None] == image, -2.0)
        nearest.append(similarity.topk(k, dim=1).indices)
    return torch.cat(nearest)


def mix_with_neighbours(scores, neighbours, mix):
    """Mixes the score of each token with the mean score of its neighbours."""
    return (1 - mix) * scores + mix * scores.flatten()[neighbours].mean(1).reshape(scores.shape)


def foreground_target(tokens, neighbours, valid, config):
    """Target of the anchor in [0, 1], mapped piecewise linearly so that the split value becomes 0.5.

    valid [B, H, W] marks the pixels that were not filled by reflection. A token is valid if half of its pixels are.
    """
    side = int(tokens.shape[1] ** 0.5)
    valid = F.adaptive_avg_pool2d(valid.float().unsqueeze(1), side).flatten(1) >= 0.5
    score = mix_with_neighbours(objectness(tokens, valid), neighbours, config.fg_mix)
    split = config.fg_split
    return torch.where(score < split, 0.5 * score / split, 0.5 + 0.5 * (score - split) / (1 - split))


def anchor_loss(foreground, target, margin):
    """Hinge loss on the foreground probability, averaged over the batch with the distance of the target from 0.5
    as weight."""
    sign, confidence = torch.sign(2 * target - 1), (2 * target - 1).abs()
    hinge = F.relu(margin - sign * (2 * foreground - 1))
    return (confidence * hinge).sum() / confidence.sum().clamp(min=1e-6)
