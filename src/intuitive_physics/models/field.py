"""Shared vector-field architecture for the matched RK4/Euler comparison."""

import torch
from torch import nn


def zero_projection(state_dim):
    """Create the matched branch after initializing the common field."""
    layer = nn.Linear(2 * state_dim, state_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class VectorField(nn.Sequential):
    def __init__(
        self, state_dim, substeps, *, gated=False, fixed_scale=1.0, constant_gate=False
    ):
        super().__init__(
            nn.Linear(2 * state_dim, 64), nn.Tanh(), nn.Linear(64, state_dim), nn.Tanh()
        )
        self.substeps = substeps
        self.fixed_scale = fixed_scale
        self.constant_gate_logits = (
            nn.Parameter(torch.zeros(state_dim)) if constant_gate else None
        )
        self.gate = zero_projection(state_dim) if gated else None

    @property
    def has_modulation(self):
        return (
            self.gate is not None
            or self.constant_gate_logits is not None
            or self.fixed_scale != 1.0
        )

    @property
    def gate_evaluations_per_event(self):
        learned = self.gate is not None or self.constant_gate_logits is not None
        return self.evaluations_per_event if learned else 0

    def gate_values(self, features):
        """Effective coordinatewise rate; constant gates do not inspect features."""
        if self.gate is not None:
            return self.gate(features).sigmoid()
        if self.constant_gate_logits is not None:
            return self.constant_gate_logits.sigmoid().expand(
                *features.shape[:-1], self.constant_gate_logits.numel()
            )
        return features.new_full(
            (*features.shape[:-1], features.shape[-1] // 2), self.fixed_scale
        )

    def base_field(self, features):
        value = features
        # Keep original numeric layer names for existing checkpoint compatibility.
        for index in range(4):
            value = self[index](value)
        return value

    def field(self, state, evidence):
        features = torch.cat((state, evidence), -1)
        value = self.base_field(features)
        if self.has_modulation:
            value = value * self.gate_values(features)
        return value
