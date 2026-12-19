"""Five-frame sliding evidence and independent collision questions."""

import numpy as np

from ..video.scenes import WIDTH, render
from ..volatile.world import GRID, TIMES, WEIGHTS


def clips(start, distance, noise, z):
    t = TIMES
    x = (
        start[..., None]
        + distance[..., None] * t
        + (9 + z[..., None]) * t * (1 - t)
        + noise
    )
    return render(x.reshape(-1, 5), np.full(x.size // 5, 5))


def bank(seed, n):
    # Thirteen potential clips per launch. Share noise, start and final position.
    rng = np.random.default_rng(seed)
    start = rng.uniform(7, 17, (n, 1))
    distance = rng.uniform(33, 41, (n, 1))
    noise = rng.normal(size=(n, 1, 5)) / np.linalg.norm(WEIGHTS)
    blocks = []
    for ix in np.array_split(np.arange(n), int(np.ceil(n / 64))):
        video = clips(start[ix], distance[ix], noise[ix], GRID)
        intensity = video.sum(2, dtype=float)
        p = (intensity * np.arange(WIDTH)).sum(-1) / intensity.sum(-1)
        r = p[:, 1:-1] - (p[:, :1] * (1 - TIMES[1:-1]) + p[:, -1:] * TIMES[1:-1])
        blocks.append(r.reshape(len(ix), len(GRID), 3))
    return np.concatenate(blocks).astype("float32")


def observe(pool, index, shown):
    return pool[index, shown.astype(int) + 6]


def sensor(residual):
    # Only for scoring older, scalar forecasters on the same rendered clips.
    return residual @ WEIGHTS[1:-1] - 9


def queries(rng, shape):
    speed = rng.uniform(22, 32, shape)
    distance = rng.uniform(10, 36, shape)
    return np.stack([(speed - 27) / 5, (distance - 23) / 13], -1).astype("float32")


def answers(q, z):
    # Equal masses, elastic impact from a frictionless track. Label generator only.
    speed, distance = q[..., 0] * 5 + 27, q[..., 1] * 13 + 23
    return (speed**2 >= 2 * distance * (18 + 2 * z)).astype("float32")
