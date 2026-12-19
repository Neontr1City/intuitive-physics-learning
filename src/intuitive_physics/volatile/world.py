"""Surface inference from noisy 1-second slides and transfer to collision thresholds."""

from dataclasses import dataclass

import numpy as np

from ..video.scenes import WIDTH, render

# a = 18 + 2*z in px/s^2. Each unit of z is one sensory standard deviation.
GRID = np.arange(-6, 7, dtype=float)
TIMES = np.linspace(0, 1, 5)
# Eliminate starting position and linear velocity, then estimate a/2.
WEIGHTS = np.array([-2, 1, 2, 1, -2]) * 8 / 7


@dataclass
class Batch:
    x: np.ndarray
    z: np.ndarray
    context: np.ndarray
    rare: np.ndarray


def slides(rng, shown, sigma=1.0, video=False):
    # Uniformly spaced samples. All surfaces share the same noiseless endpoints.
    t = TIMES
    a = 18 + 2 * shown[..., None]
    path = 10 + 36 * t + a * t * (1 - t) / 2
    path += rng.normal(size=path.shape) * (sigma / np.linalg.norm(WEIGHTS))
    if video:
        parts = []
        for block in np.array_split(
            path.reshape(-1, 5), int(np.ceil(shown.size / 768))
        ):
            xb = render(block, np.full(len(block), 5)).sum(axis=2, dtype=float)
            parts.append((xb @ np.arange(WIDTH)) / xb.sum(-1))
        path = np.concatenate(parts).reshape(path.shape)
    return path @ WEIGHTS - 9


def sample(rng, pairs, length, hazard, drift, *, sigma=1.0, video=False, fast=False):
    """Couple CP/OB initial states, rare events and replacements. Draw independent noise."""
    rare = rng.random((pairs, length)) < hazard
    rare[:, 0] = False
    draw = rng.integers(-6, 7, size=(pairs, length))
    cp, ob = draw.copy(), draw.copy()
    step = (rng.random(draw.shape) < drift) * (2 * rng.integers(2, size=draw.shape) - 1)
    for t in range(1, length):
        cp[:, t] = np.where(rare[:, t], draw[:, t], cp[:, t - 1])
        ob[:, t] = np.clip(ob[:, t - 1] + step[:, t], -6, 6)
    z = np.vstack([cp, ob]).astype(float)
    shown = np.vstack([cp, np.where(rare, draw, ob)])
    # Exact Gaussian marginal of the five-frame linear measurement.
    x = (
        shown + rng.normal(size=z.shape) * sigma
        if fast
        else slides(rng, shown, sigma, video)
    )
    return Batch(x, z, np.repeat([1.0, -1.0], pairs), np.tile(rare, (2, 1)))


def threshold(speed, distance):
    """Elastic equal-mass transfer. Return z at which the target just stops on the line."""
    return (speed**2 / (2 * distance) - 18) / 2
