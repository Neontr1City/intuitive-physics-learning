"""Integrate the evidence-conditioned vector field over s in [0, 1] using RK4."""

import torch

from .field import VectorField, zero_projection


class NODEUpdate(VectorField):
    def __init__(
        self,
        state_dim,
        substeps=1,
        *,
        gated=False,
        fixed_scale=1.0,
        constant_gate=False,
    ):
        super().__init__(
            state_dim,
            substeps,
            gated=gated,
            fixed_scale=fixed_scale,
            constant_gate=constant_gate,
        )

    def forward(self, state, evidence):
        h = 1 / self.substeps
        for _ in range(self.substeps):
            a = self.field(state, evidence)
            b = self.field(state + h * a / 2, evidence)
            c = self.field(state + h * b / 2, evidence)
            d = self.field(state + h * c, evidence)
            state = state + h * (a + 2 * b + 2 * c + d) / 6
        return state

    @property
    def evaluations_per_event(self):
        return 4 * self.substeps


class AdditiveNODEUpdate(NODEUpdate):
    """Match the gated NODE projection and initial flow with an additive branch."""

    def __init__(self, state_dim, substeps=1):
        super().__init__(state_dim, substeps)
        self.additive = zero_projection(state_dim)

    def field(self, state, evidence):
        features = torch.cat((state, evidence), -1)
        return 0.5 * (self.base_field(features) + self.additive(features).tanh())

    @property
    def additive_evaluations_per_event(self):
        return self.evaluations_per_event
