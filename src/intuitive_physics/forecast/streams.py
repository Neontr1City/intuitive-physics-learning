from dataclasses import dataclass

import numpy as np

from ..volatile.world import slides


@dataclass
class Stream:
    x: np.ndarray
    z: np.ndarray
    cp: np.ndarray
    rare: np.ndarray
    shown: np.ndarray


def stream(rng, n, steps, cfg, *, sigma=1.0, fast=False, video=False):
    # Two independent paths per template start with opposite dynamics. At a turn,
    # only the law changes. No forced change in position or latent deceleration.
    shape = (2 * n, steps)
    flip = rng.random(shape) < cfg["turn"]
    flip[:, 0] = np.repeat([False, True], n)
    cp = flip.cumsum(1) % 2 == 0
    rare = rng.random(shape) < cfg["hazard"]
    rare[:, 0] = False
    draw = rng.integers(-6, 7, shape)
    step = (rng.random(shape) < cfg["drift"]) * rng.choice([-1, 1], shape)
    z = draw.copy()
    for t in range(1, steps):
        old = z[:, t - 1]
        z[:, t] = np.where(
            cp[:, t],
            np.where(rare[:, t], draw[:, t], old),
            np.clip(old + step[:, t], -6, 6),
        )
    shown = np.where(rare, draw, z)
    x = (
        shown + sigma * rng.normal(size=shape)
        if fast
        else slides(rng, shown, sigma, video)
    )
    return Stream(x, z, cp, rare, shown)
