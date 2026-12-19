"""Three objects and three surfaces. Episode-local IDs have no physical meaning."""

import numpy as np

from ..surprise.data import observe, queries

EYE = np.eye(3, dtype="float32")


def ids(pairs):
    return EYE[pairs].reshape(*pairs.shape[:-1], 6)


def permute(rng, n):
    return rng.random((n, 2, 3)).argsort(-1)


def apply(names, roles):
    return names[np.arange(len(names))[:, None, None], np.arange(2), roles]


def questions(rng, shape, mass=None):
    q = queries(rng, shape)
    # Ratio of projectile mass to resting target mass. Held-out band at test.
    ratio = rng.uniform(0.75, 1.25, shape) if mass is None else np.full(shape, mass)
    return np.concatenate([q, (ratio - 1)[..., None]], -1).astype("float32")


def label(q, z):
    v, d, m = q[..., 0] * 5 + 27, q[..., 1] * 13 + 23, q[..., 2] + 1
    # Elastic impact, known approach velocity on a frictionless launch track.
    return ((2 * m * v / (1 + m)) ** 2 >= 2 * d * (18 + 2 * z)).astype("float32")


def natural(rng, n, length, count, pool, mixed=False, prior=None):
    # Axis 0 is surface, axis 1 is object. Which factor carries variation
    # is resampled every episode and never presented to the model.
    names = permute(rng, n)
    law = rng.integers(2, size=(n, 1))
    if prior is not None:
        # Rotate the roles of surfaces and objects instead of changing motion.
        law = (rng.random((n, 1)) >= prior).astype(int)
    values = rng.integers(-6, 7, size=(n, 3))
    roles = rng.integers(3, size=(n, length + count, 2))
    if prior is not None:
        roles = np.where(law[..., None] == 0, roles, roles[..., ::-1])
    p = apply(names, roles)
    if mixed:
        offsets = rng.integers(-3, 4, size=(n, 2, 3))
        z = offsets[np.arange(n)[:, None, None], np.arange(2), p].sum(-1)
    else:
        z = values[
            np.arange(n)[:, None],
            roles[np.arange(n)[:, None], np.arange(length + count), law],
        ]
    obs = observe(pool, rng.integers(len(pool), size=(n, length)), z[:, :length])
    x = np.concatenate([ids(p[:, :length]), obs - 2], -1)
    q = questions(rng, (n, count))
    y = label(q, z[:, length:])
    return x, np.concatenate([ids(p[:, length:]), q], -1), y


def crossed(
    rng, pool, n, count, *, unordered=False, mass=None, noise=0.0, delayed=False
):
    # Anchor (0,0) never appeared in the eight background observations.
    # Neither did any pair involving 0. Same exact motion multiset in each
    # context. Swap the roles of object and surface ONLY in the background.
    names = permute(rng, n)
    grid = np.array([[1, 1], [1, 2], [2, 1], [2, 2]] * 2)
    order = rng.random((n, 8)).argsort(-1)
    back = grid[order]
    if delayed:
        # First four show matched pairs only, so either explanation fits.
        off_diag = back[..., 0] != back[..., 1]
        back = back[np.arange(n)[:, None], np.argsort(off_diag, axis=1, kind="stable")]
    amplitude = rng.integers(2, 7, (n, 1)) * rng.choice([-1, 1], (n, 1))
    z = amplitude * (3 - 2 * back[..., 0])
    idx = rng.integers(len(pool), size=(n, 9))
    clips = observe(pool, idx[:, :8], z) - 2
    if noise:
        clips += rng.normal(0, noise, clips.shape)
    histories = []
    for b in [back, back[..., ::-1]]:
        histories.append(np.concatenate([ids(apply(names, b)), clips], -1))
    anchor = ids(apply(names, np.zeros((n, 1, 2), int)))
    pulses = []
    for value in [-5, 5]:
        r = observe(pool, idx[:, 8:], np.full((n, 1), value)) - 2
        pulses.append(np.concatenate([anchor, r], -1))
    # [context, pulse, template, observation, feature]
    x = np.stack(
        [np.stack([np.concatenate([b, a], 1) for a in pulses]) for b in histories]
    )
    if unordered:
        x = x[:, :, np.arange(n)[:, None], rng.random((n, 9)).argsort(-1)]
    if delayed:
        x = np.roll(x, 1, axis=3)
    # Query (0,1), (1,0) and (1,2) as well as the anchor. Balance both
    # background identities. Each has identical speed/distance/mass trials.
    targets = np.array([[0, 1], [0, 2], [1, 0], [2, 0], [1, 2], [2, 1], [0, 0], [0, 0]])
    links = ids(apply(names, targets)).reshape(n, 4, 2, 1, 6)
    q = questions(rng, (n, count), mass)
    question = np.concatenate(
        [
            np.broadcast_to(links, (n, 4, 2, count, 6)),
            np.broadcast_to(q[:, None, None], (n, 4, 2, count, 3)),
        ],
        -1,
    )
    y = []
    for factor in [0, 1]:
        other = targets[:, factor].reshape(1, 4, 2, 1)
        y.append(
            np.stack(
                [
                    label(
                        q[:, None, None],
                        np.where(
                            other == 0, v, amplitude[:, :, None, None] * (3 - 2 * other)
                        ),
                    )
                    for v in [-5, 5]
                ]
            )
        )
    return x, question, np.stack(y)
