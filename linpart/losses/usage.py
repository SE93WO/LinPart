"""Slot usage (Eq. 7)."""


def sinkhorn_target(q, temperature, iterations):
    """Sharpened part probabilities [M, K] after a few normalization steps towards equal use of the slots."""
    M, K = q.shape
    q = q.clamp(min=1e-9).pow(1 / temperature)
    q = (q / q.sum(1, keepdim=True).clamp(min=1e-9)).T
    q = q / q.sum().clamp(min=1e-9)
    for _ in range(iterations):
        q = q / q.sum(1, keepdim=True).clamp(min=1e-9) / K
        q = q / q.sum(0, keepdim=True).clamp(min=1e-9) / M
    return (q * M).T


def usage_loss(parts, foreground, config):
    """Cross-entropy between the part probabilities of the foreground tokens and their sharpened target."""
    K = parts.shape[1]
    q = (parts / foreground.unsqueeze(1).clamp(min=1e-6)).transpose(1, 2).flatten(0, 1)
    q = q[foreground.flatten() > config.use_foreground]
    if len(q) < 2 * K:  # too few tokens to balance the slots
        return parts.new_zeros(())
    q = q / q.sum(1, keepdim=True).clamp(min=1e-6)
    target = sinkhorn_target(q.detach(), config.use_temperature, config.use_iterations)
    return -(target * q.clamp(min=1e-6).log()).sum(1).mean()
