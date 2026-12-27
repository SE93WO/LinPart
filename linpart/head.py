"""Head that assigns tokens to K part slots or to the background."""
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from linpart.config import Config

TOKEN_SIZE = 768  # features per token of DINOv2-B/14


class LinPartHead(nn.Module):
    """Linear map from a token to K part logits and, in the last channel, the background logit."""

    def __init__(self, parts, hidden):
        super().__init__()
        if hidden:
            self.readout = nn.Sequential(nn.Linear(TOKEN_SIZE, hidden), nn.GELU(), nn.Linear(hidden, parts + 1))
        else:
            self.readout = nn.Linear(TOKEN_SIZE, parts + 1)
        # A second bias next to that of the linear layer. AdamW moves their sum twice as fast as a single one.
        self.slot_bias = nn.Parameter(torch.zeros(parts + 1))

    def forward(self, tokens):
        """Logits [B, N, K+1] of the tokens [B, N, D]."""
        return self.readout(tokens) + self.slot_bias

    def assign(self, tokens):
        """Probabilities of the parts [B, K, N] and of the background [B, N], with Gumbel noise in training mode."""
        logits = self(tokens)
        q = F.gumbel_softmax(logits, dim=-1) if self.training else logits.softmax(-1)
        return q[..., :-1].transpose(1, 2), q[..., -1]


def upsample(logits, size):
    """Logit maps [B, K+1, size, size] from the logits [B, N, K+1] of a square token grid."""
    side = int(logits.shape[1] ** 0.5)
    maps = logits.transpose(1, 2).unflatten(2, (side, side))
    return F.interpolate(maps.float(), size=(size, size), mode="bilinear", align_corners=False)


def save_head(head, config, path):
    torch.save({"config": asdict(config), "state_dict": head.state_dict()}, path)


def load_head(path, device):
    """Head and settings saved by train.py."""
    saved = torch.load(path, map_location=device, weights_only=True)
    config = Config(**saved["config"])
    head = LinPartHead(config.parts, config.hidden).to(device)
    head.load_state_dict(saved["state_dict"])
    return head.eval(), config
