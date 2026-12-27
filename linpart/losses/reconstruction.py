"""Feature reconstruction (Eq. 2)."""
import torch


def reconstruction_loss(tokens, parts, background):
    """Error of rebuilding the tokens from the mean token of each slot, relative to the variance of the batch."""
    q = torch.cat([parts, background.unsqueeze(1)], dim=1)
    weights = q / (q.sum(dim=-1, keepdim=True) + 1e-8)
    prototypes = torch.einsum("bsn,bnd->bsd", weights, tokens)
    rebuilt = torch.einsum("bsn,bsd->bnd", q, prototypes)
    variance = tokens.var(dim=(0, 1), unbiased=False).mean().clamp(min=1e-8)
    return ((tokens - rebuilt) ** 2).mean() / variance
