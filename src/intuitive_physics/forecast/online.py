"""Combine slow and fast predictors using past losses or a generative filter.

On each 384-prediction trajectory the switching rate changes once, after 192
predictions, in either direction. Only 'informed' receives the true rate sequence.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..volatile.filters import matrices
from ..volatile.scoring import interval, save
from ..volatile.shift import mean_pairs
from ..volatile.world import GRID
from .evaluate import load
from .streams import stream


def weights(delta, discount, scale):
    # delta[..., t] uses x[t+1]. It first becomes available for prediction t+1.
    total = np.zeros_like(delta)
    for t in range(1, delta.shape[-1]):
        total[..., t] = total[..., t - 1] * discount + delta[..., t - 1]
    return 1 / (1 + np.exp(-np.clip(total * scale, -40, 40)))


def infer(x, cfg, fast):
    """Filter over (rate, law, surface), with a geometric prior on rate changes.

    Knows two possible rates and typical duration, but neither order nor time.
    Posterior probability of rapid switching for the *next* step is the weight.
    """
    h = cfg["hazard"]
    r = np.array([cfg["turn"], fast["turn"]])[:, None, None, None]
    p = np.full((2, 2, len(x), len(GRID)), 0.25 / len(GRID))
    trans = matrices(h, cfg["drift"])
    switch = 1 / 192
    out = []
    for t, obs in enumerate(x.T):
        if t:
            p = ((1 - r) * p + r * p[:, ::-1]) @ trans
        like = np.exp(-0.5 * (obs[:, None] - GRID) ** 2)
        p[:, 0] *= like
        p[:, 1] *= (1 - h) * like + h * like.mean(-1, keepdims=True) if t else like
        p /= p.sum((0, 1, 3), keepdims=True)
        p = (1 - switch) * p + switch * p[::-1]
        out.append(p[1].sum((0, 2)))
    return np.stack(out, 1)


@torch.no_grad()
def predict(cfg, fast, models, seed, n):
    t = np.arange(385)
    high = (t > 192) ^ ((np.arange(2 * n) % n)[:, None] >= n // 2)
    rates = np.where(high, fast["turn"], cfg["turn"])
    x = stream(np.random.default_rng(seed), n, len(t), {**cfg, "turn": rates}).x
    true = x[:, 1:].astype(np.float32)
    obs = torch.tensor(x[:, :-1], dtype=torch.float32)

    def residuals(group):
        return (1 - cfg["hazard"]) * np.stack([m(obs)[0].numpy() for m in group]) - true

    a, b = map(residuals, models)
    return a, b, high[:, 1:], x[:, :-1]


def tune(a, b):
    delta = a * a - b * b
    fixed = np.clip((a * (a - b)).mean() / ((a - b) ** 2).mean(), 0, 1)
    table = []
    for discount in (0.95, 0.975, 0.99, 0.995, 1.0):
        for scale in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
            w = weights(delta, discount, scale)
            loss = ((a + w * (b - a)) ** 2).mean()
            table.append((loss, discount, scale))
    _, disc, scale = min(table)
    return fixed, disc, scale


def main(root):
    torch.set_num_threads(1)
    cfg, fast = [
        json.loads((p / "config.json").read_text(encoding="utf8"))
        for p in (root, root / "fast")
    ]
    groups = load(root, cfg), load(root / "fast", fast)
    rows, tests = [], []
    for kind in ["node", "gru"]:
        models = [g[kind] for g in groups]
        a, b, _, _ = predict(cfg, fast, models, 678017, 256)
        fixed, disc, scale = tune(a, b)
        print(kind, fixed, disc, scale, flush=True)
        for sample in [678018, 678019, 678020, 678021]:
            a, b, high, x = predict(cfg, fast, models, sample, 512)
            online = weights(a * a - b * b, disc, scale)
            methods = {
                "slow": 0.0,
                "fast": 1.0,
                "equal": 0.5,
                "tuned": fixed,
                "online": online,
                "posterior": infer(x, cfg, fast),
                "informed": high,
            }
            costs = {}
            for k, w in methods.items():
                loss = (a + w * (b - a)) ** 2
                costs[k] = mean_pairs(loss.mean(-1))
                ww = np.broadcast_to(w, loss.shape)
                rows.append(
                    {
                        "model": kind,
                        "sample": sample,
                        "method": k,
                        "discount": disc,
                        "scale": scale,
                        "mse": loss.mean(),
                        "slow": loss[:, ~high].mean(),
                        "fast": loss[:, high].mean(),
                        "fast_weight_slow": ww[:, ~high].mean(),
                        "fast_weight_fast": ww[:, high].mean(),
                    }
                )
            for target in ("online", "posterior"):
                for name, v in costs.items():
                    if name == target:
                        continue
                    tests.append(
                        dict(
                            model=kind,
                            sample=sample,
                            first=name,
                            second=target,
                            **interval(v - costs[target], cfg),
                        )
                    )
            print(
                sample,
                {k: round(float(v.mean()), 5) for k, v in costs.items()},
                flush=True,
            )
    save(root / "history" / "online.csv", rows)
    save(root / "history" / "online_contrasts.csv", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
