"""Shared per-entity evidence, combined only at decision time."""

import torch
from torch import nn

from ..models.node import NODEUpdate


class Grouped(nn.Module):
    def __init__(self, adaptive):
        super().__init__()
        self.adaptive = adaptive
        self.encoder = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 24), nn.Tanh()
        )
        self.score = nn.Sequential(nn.Linear(25, 32), nn.SiLU(), nn.Linear(32, 1))
        self.bias = nn.Parameter(torch.zeros(()))
        self.head = nn.Sequential(
            nn.Linear(28, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def encode(self, x):
        # Shared features for every event. Sum features and counts by identity.
        # No correspondence between the two sets of identity labels is assumed.
        keys = x[..., :-3]
        v = torch.cat([self.encoder(x[..., -3:]), torch.ones_like(x[..., :1])], -1)
        summaries = (keys.transpose(1, 2) @ v).reshape(len(x), 2, -1, 25)
        gap = self.score(summaries).sum(2).squeeze(-1)
        log_odds = self.bias + (gap[:, 0] - gap[:, 1]) * float(self.adaptive)
        return summaries, log_odds

    def predict(self, h, q):
        summaries, odds = h
        ids = q[..., :-3].reshape(len(q), q.shape[1], 2, -1).transpose(1, 2)
        relevant = ids @ summaries
        kinematics = q[:, None, :, -3:].expand(-1, 2, -1, -1)
        logits = self.head(torch.cat([relevant, kinematics], -1)).squeeze(-1)
        # Logit of the probability mixture, with stable log-sigmoids.
        logw = torch.stack([odds, torch.zeros_like(odds)], 1)[:, :, None]
        return torch.logsumexp(
            logw + nn.functional.logsigmoid(logits), 1
        ) - torch.logsumexp(logw + nn.functional.logsigmoid(-logits), 1)


class EntityNODE(Grouped):
    """Six four-dimensional states. Each observation updates two of them."""

    def __init__(self):
        nn.Module.__init__(self)
        self.encoder = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 4))
        self.cell = NODEUpdate(4, 1, gated=True)
        self.score = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))
        self.bias = nn.Parameter(torch.zeros(()))
        self.head = nn.Sequential(
            nn.Linear(7, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def encode(self, x):
        b = len(x)
        keys = x[..., :-3].reshape(b, x.shape[1], 2, -1)
        h = x.new_zeros(b, 2, keys.shape[-1], 4)
        for mask, v in zip(
            keys.unbind(1), self.encoder(x[..., -3:]).unbind(1), strict=True
        ):
            prev = (h * mask[..., None]).sum(2)
            new = self.cell(prev, v[:, None].expand_as(prev))
            h = h + mask[..., None] * (new - prev)[:, :, None]
        score = self.score(h).sum(2).squeeze(-1)
        return h, self.bias + score[:, 0] - score[:, 1]
