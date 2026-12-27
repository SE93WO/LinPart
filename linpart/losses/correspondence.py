"""Correspondence between images (Eq. 5)."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def matched_tokens(tokens, sample, config):
    """For each sampled token, its nearest token in each of the k best-matching images with the same kind of object.

    sample [S] indexes the tokens of the batch. Two images show the same kind of object if the means of their sampled
    features have a cosine similarity above config.corr_kind. Returns positions in the sample and averaging weights,
    both [S, k]. A token with fewer than k such images averages over those it has, and a token without any keeps its
    nearest token of the other images.
    """
    image = sample // tokens.shape[1]
    features = F.normalize(tokens.flatten(0, 1)[sample], dim=-1)
    similarity = (features @ features.T).masked_fill(image[:, None] == image, -2.0)
    S, B = len(sample), int(image.max()) + 1
    mean = F.normalize(features.new_zeros(B, features.shape[1]).index_add_(0, image, features), dim=-1)
    same_kind = (mean @ mean.T > config.corr_kind)[image][:, image]
    allowed = similarity.masked_fill(~same_kind, -2.0)
    # Highest similarity of each token to each image [S, B], and the token that reaches it.
    column = image.expand(S, S)
    best = similarity.new_full((S, B), -2.0).scatter_reduce_(1, column, allowed, "amax")
    index = torch.arange(S, device=image.device).expand(S, S)
    index = torch.where(allowed == best.gather(1, column), index, -1)
    nearest = torch.full((S, B), -1, device=image.device).scatter_reduce_(1, column, index, "amax")

    score, chosen = best.topk(min(config.corr_neighbours, B), dim=1)
    partners = nearest.gather(1, chosen).clamp(min=0)
    weight = (score > -2.0).to(similarity.dtype)
    alone = weight.sum(1) == 0
    partners[alone, 0] = similarity[alone].argmax(1)
    weight[alone, 0] = 1.0
    return partners, weight / weight.sum(1, keepdim=True)


def correspondence_loss(tokens, parts, foreground, config):
    """1 - agreement of matched tokens + agreement of random pairs, for tokens sampled from the foreground."""
    B, N, _ = tokens.shape
    candidates = (foreground.flatten() > config.corr_foreground).nonzero()[:, 0]
    sample = candidates[torch.randperm(len(candidates), device=tokens.device)[:config.corr_samples * B]]
    S = len(sample)
    if S < config.corr_neighbours + 2 or (sample // N == sample[0] // N).all():  # nothing to match
        return tokens.new_zeros(())
    q = parts.transpose(1, 2).flatten(0, 1)[sample]
    q = q / q.sum(-1, keepdim=True).clamp(min=1e-6)
    agreement = q @ q.T  # probability that two tokens are assigned to the same part
    partners, weight = matched_tokens(tokens, sample, config)
    others = torch.randint(S, (S, config.corr_negatives), device=tokens.device)
    return 1 - (agreement.gather(1, partners) * weight).sum(1).mean() + agreement.gather(1, others).mean()
