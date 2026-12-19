"""Known and hidden-context filtering, plus fixed-rate and robust controls."""

import numpy as np

from .world import GRID


def matrices(hazard, drift):
    eye = np.eye(len(GRID))
    cp = (1 - hazard) * eye + hazard / len(GRID)
    ob = (1 - drift) * eye
    for direction in [-1, 1]:
        ob += (
            drift / 2 * eye[np.clip(np.arange(len(GRID)) + direction, 0, len(GRID) - 1)]
        )
    return np.stack([cp, ob])


def bayes(x, hazard, drift, sigma=1.0):
    """Filter both hypotheses online. Marginalize regime with a 50:50 prior."""
    trans = matrices(hazard, drift)
    p = np.full((2, len(x), len(GRID)), 1 / len(GRID))
    log_odds = np.zeros(len(x))
    output = []
    for i, y in enumerate(x.T):
        logp = -0.5 * ((y[:, None] - GRID) / sigma) ** 2
        lik = np.exp(logp - logp.max(-1, keepdims=True))
        if i:
            p = p @ trans
            p[1] *= (1 - hazard) * lik + hazard * lik.mean(-1, keepdims=True)
        else:
            p[1] *= lik
        p[0] *= lik
        norm = p.sum(-1)
        p /= norm[..., None]
        log_odds += np.log(norm[0]) - np.log(norm[1])
        w = 1 / (1 + np.exp(-np.clip(log_odds, -700, 700)))
        cp, ob = p @ GRID
        output.append([cp, ob, w * cp + (1 - w) * ob, w])
    return np.stack(output, axis=-1)


def fixed(x, rate, cap=np.inf):
    out = np.empty_like(x)
    u = 0.0
    for i, y in enumerate(x.T):
        u = u + rate * np.clip(y - u, -cap, cap)
        out[:, i] = u
    return out


def calibrate(batch):
    # Minimize state MSE, not collision accuracy, on separate simulated sequences.
    y = batch.z
    scores = []
    for cap in (np.inf, 1.0, 2.0, 3.0, 4.0, 6.0):
        for rate in np.arange(1, 21) / 20:
            pred = fixed(batch.x, rate, cap)
            cost = ((pred - y) ** 2).reshape(2, -1).mean(1)
            scores.append([rate, cap, *cost])
    table = np.array(scores)
    plain = table[np.isinf(table[:, 1])]
    return {
        "fixed": plain[plain[:, 2:].mean(1).argmin(), 0],
        "fixed_cued": plain[plain[:, 2:].argmin(0), 0],
        "clipped_cued": table[table[:, 2:].argmin(0), :2],
    }


def controls(x, c, params, cfg):
    cp, ob, mixed, _ = bayes(x, cfg["hazard"], cfg["drift"])
    idx = (c < 0).astype(int)
    rate, cap = params["clipped_cued"][idx].T
    return {
        "mean": x.cumsum(1) / np.arange(1, x.shape[1] + 1),
        "last": x,
        "fixed": fixed(x, params["fixed"]),
        "fixed_cued": fixed(x, params["fixed_cued"][idx]),
        "clipped_cued": fixed(x, rate, cap),
        "bayes": np.where(c[:, None] > 0, cp, ob),
        "blind_bayes": mixed,
    }
