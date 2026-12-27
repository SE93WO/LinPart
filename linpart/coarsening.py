"""Coarser partitions from a trained head: greedy merging of parts with the training objective."""
import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from linpart.backbone import patch_tokens
from linpart.config import BIRDS
from linpart.data import Images, make_loader, training_transform
from linpart.losses.consistency import random_affine, warp_back, warp_tokens
from linpart.losses.correspondence import matched_tokens
from linpart.losses.smoothness import colour_weights

# Merge criteria compared in the paper. "final" is the merge score of Eq. 10. "submitted" is the score of the
# submitted version, "corr_rec" that score without warp consistency, "rec" uses the reconstruction cost alone and
# "cosine" the similarity of the mean features.
CRITERIA = ("final", "submitted", "corr_rec", "rec", "cosine")


@dataclass
class Statistics:
    """What merging needs to know about the hard labels of a sample of training images."""
    edges: np.ndarray      # [K, K] share of the correspondence edges from a token of part r to a token of part s
    chance: np.ndarray     # [K, K] the same for random pairs of tokens
    counts: np.ndarray     # [images, K] tokens of each part
    products: np.ndarray   # [images, K, K] inner products of the feature sums, relative to the feature variance
    overlaps: np.ndarray   # [3, images, K, K] inner products of the part maps, of the realigned maps, and of both
    features: np.ndarray   # [K, D] sum of the features
    borders: np.ndarray    # [K, K] weighted share of the adjacent tokens with labels r and s
    batches: int


@torch.inference_mode()
def collect(backbone, head, config, metadata, batches, batch_size, workers):
    """Statistics of a fixed random sample of training images."""
    device, K = next(head.parameters()).device, config.parts
    batch_size = batch_size or (32 if config.dataset in BIRDS else 64)
    images = Images(metadata, "train", training_transform(config.image_size))
    if batches * batch_size > len(images):
        raise SystemExit(f"{batches} batches of {batch_size} images are needed, but there are only {len(images)} "
                         "training images. Lower --batches or --batch-size.")
    sample = np.random.default_rng(0).permutation(len(images))[:batches * batch_size]
    torch.manual_seed(0)
    edges, shares, counts, products, overlaps, features, borders = [], [], [], [], [], 0, 0
    for index, batch in enumerate(make_loader(Subset(images, sample), batch_size, workers)):
        batch = batch.to(device)
        tokens = patch_tokens(backbone, batch)
        logits = head(tokens)
        labels = logits.argmax(-1)
        is_part = labels < K
        masks = F.one_hot(labels, K + 1)[..., :K].transpose(1, 2).float()

        # Correspondence: the positive pairs of the training loss, for tokens sampled in the same way.
        candidates = (is_part & (1 - logits.softmax(-1)[..., K] > config.corr_foreground)).flatten().nonzero()[:, 0]
        order = np.random.default_rng(1000 + index).permutation(len(candidates))
        chosen = candidates[order[:config.corr_samples * batch_size]]
        if len(torch.unique(chosen // tokens.shape[1])) < 2:
            raise SystemExit("A batch needs at least two images with parts. Use a larger --batch-size.")
        partners, weight = matched_tokens(tokens, chosen, config)
        part = labels.flatten()[chosen]
        pairs = (part[:, None] * K + part[partners]).flatten()
        edges.append(torch.bincount(pairs, weight.double().flatten(), K * K).view(K, K) / len(part))
        shares.append(torch.bincount(part, minlength=K).double() / len(part))

        # Reconstruction: with hard labels, the loss depends on the token counts and feature sums of the parts.
        sums = (masks @ tokens).double()
        variance = tokens.flatten(0, 1).var(0, unbiased=False).mean().clamp(min=1e-8)
        counts.append(masks.sum(-1))
        products.append(sums @ sums.transpose(1, 2) / (tokens.numel() * variance))
        features = features + sums.sum(0)

        # Warp consistency: one affine map per image.
        affine = random_affine(batch_size, config, device)
        warped = F.one_hot(head(warp_tokens(tokens, affine)).argmax(-1), K + 1)[..., :K].transpose(1, 2).float()
        original, aligned = ((maps * is_part.unsqueeze(1)).double() for maps in (masks, warp_back(warped, affine)))
        overlaps.append(torch.stack([a @ b.transpose(1, 2) for a, b in (
            (original, original), (aligned, aligned), (original, aligned))]))

        # Smoothness: adjacent tokens with different parts, weighted as in the loss.
        side = int(tokens.shape[1] ** 0.5)
        grid, (across, down) = labels.view(-1, side, side), colour_weights(batch, side)
        for first, second, weight in ((grid[..., :-1], grid[..., 1:], across), (grid[:, :-1], grid[:, 1:], down)):
            both = (first < K) & (second < K)
            pairs = first[both] * K + second[both]
            borders = borders + torch.bincount(pairs, weight.double()[both], K * K).view(K, K) / first.numel()

    shares = torch.stack(shares)
    return Statistics(edges=torch.stack(edges).mean(0).cpu().numpy(),
                      chance=(shares.T @ shares / batches).cpu().numpy(),
                      counts=torch.cat(counts).cpu().numpy(), products=torch.cat(products).cpu().numpy(),
                      overlaps=torch.cat(overlaps, 1).cpu().numpy(), features=features.cpu().numpy(),
                      borders=(borders / batches).cpu().numpy(), batches=batches)


def merge(statistics, config, target, criterion):
    """Merges parts greedily until target parts are left. Returns the new label of each slot, background last."""
    s = statistics
    correspondence = s.edges - s.chance
    if criterion == "final":  # Eq. 9: each part is weighted by the share of images in which it appears
        weight = (s.counts > 0).mean(0)
        weight = weight / weight.sum()
        leaving = s.edges.sum(1, keepdims=True)
        flow = weight[:, None] * s.edges / np.where(leaving > 0, leaving, 1)
        correspondence = flow - np.outer(weight, flow.sum(0))
    borders = s.borders + s.borders.T
    np.fill_diagonal(borders, 0)

    @lru_cache(None)
    def terms(group):
        """Correspondence, explained variance, warp consistency and removed borders of a group of merged parts."""
        inside = np.ix_(group, group)
        explained = s.products[:, group][:, :, group].sum((1, 2)) / s.counts[:, group].sum(1).clip(1)
        original, aligned, both = s.overlaps[:, :, group][:, :, :, group].sum((2, 3)).clip(0)
        cosine = both / (np.sqrt(original).clip(1e-8) * np.sqrt(aligned).clip(1e-8))
        return np.array([correspondence[inside].sum(), explained.sum() / s.batches, cosine.mean(),
                         borders[inside].sum()])

    def score(a, b, groups):
        """Merge score of two groups, up to a constant and a positive factor that are the same for all pairs."""
        if criterion == "cosine":
            u, v = s.features[list(a)].sum(0), s.features[list(b)].sum(0)
            return u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
        corr, rec, cons, tv = terms(tuple(sorted(a + b))) - terms(a) - terms(b)
        if criterion == "rec":
            return rec
        total = config.l_corr * corr + config.l_rec * rec
        if criterion in ("final", "submitted"):
            total += config.l_cons * cons / (groups - 1)
        if criterion == "final":
            total += config.l_tv * tv
        return total

    groups = {slot: (slot,) for slot in range(config.parts)}
    while len(groups) > target:
        # Scores are rounded so that the order of the slots decides between equal ones.
        _, a, b = min((-round(score(groups[a], groups[b], len(groups)), 12), a, b)
                      for a, b in combinations(groups, 2))
        groups[a] = tuple(sorted(groups[a] + groups.pop(b)))
    label = {slot: new for new, group in enumerate(groups.values()) for slot in group}
    return [label[slot] for slot in range(config.parts)] + [target]


def load_mapping(path, parts):
    """Mapping printed by coarsen.py, for a head with this number of parts."""
    mapping = json.loads(Path(path).read_text())
    if len(mapping) != parts + 1:
        raise SystemExit(f"{path} has {len(mapping)} labels, but the head has {parts} parts and a background.")
    return mapping
