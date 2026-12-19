"""Paired prefix replication. A prior chance of regime reversal erodes stale certainty."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .mixture import Evidence, router_output
from .scoring import interval, run, save, setup
from .shift import mean_pairs
from .world import sample


def revise(logits, c, unreliable, switch):
    """Learned score increments act as approximate log likelihood ratios."""
    odds = np.log((1 - unreliable) / unreliable) * c[None, :]
    out = np.empty(logits.shape, dtype=float)
    for i in range(logits.shape[-1]):
        if i:
            odds = np.logaddexp(
                np.log1p(-switch) + odds, np.log(switch)
            ) - np.logaddexp(np.log1p(-switch), np.log(switch) + odds)
        odds = odds + logits[..., i]
        out[..., i] = 1 / (1 + np.exp(-np.clip(odds, -60, 60)))
    return out


def continue_streams(cfg, seed):
    """Fork the same latent table at 36. Both branches share every noise draw."""
    rng = np.random.default_rng(seed)
    n = cfg["pairs"]
    b = sample(rng, n, 72, cfg["hazard"], cfg["drift"])
    shape = (2 * n, 36)
    hit = rng.random(shape) < cfg["hazard"]
    replacement = rng.integers(-6, 7, shape)
    step = (rng.random(shape) < cfg["drift"]) * (2 * rng.integers(2, size=shape) - 1)
    noise = rng.normal(size=shape)
    for case, sign in [("same", 1), ("reversal", -1)]:
        cp = sign * b.context > 0
        for i in range(36):
            old = b.z[:, 35 + i]
            z = np.where(
                cp,
                np.where(hit[:, i], replacement[:, i], old),
                np.clip(old + step[:, i], -6, 6),
            )
            shown = np.where(hit[:, i], replacement[:, i], z)
            b.x[:, 36 + i] = shown + noise[:, i]
            b.z[:, 36 + i] = z
            b.rare[:, 36 + i] = hit[:, i]
        yield case, b


def exchange_streams(cfg, noise, seed):
    n = cfg["pairs"]
    b = sample(
        np.random.default_rng(seed), n, 72, cfg["hazard"], cfg["drift"], sigma=noise
    )
    yield "same", b
    for arr in [b.x, b.z, b.rare]:
        arr[:, 36:] = np.roll(arr[:, 36:], n, axis=0)
    yield "reversal", b


def load_routers(cfg, dest):
    routers = []
    for s in cfg["seeds"]:
        net = Evidence()
        net.load_state_dict(
            torch.load(dest / f"router_{s}.pt", weights_only=True, map_location="cpu")
        )
        routers.append(net.eval())
    return routers


def main(root, continuous=False):
    cfg, models = setup(root)
    dest = root / "mixture"
    routers = load_routers(cfg, dest)
    n = cfg["pairs"]
    p = 0.15
    records = []
    rows = []
    settings = [(1.0, 321012)] if continuous else [(1.0, 321010), (2.0, 321011)]
    for noise, seed in settings:
        streams = (
            continue_streams(cfg, seed)
            if continuous
            else exchange_streams(cfg, noise, seed)
        )
        for case, b in streams:
            pos = run(models["gated_node"], b.x, np.ones(2 * n))
            neg = run(models["gated_node"], b.x, -np.ones(2 * n))
            increments = router_output(routers, b.x, 1)
            total = increments.cumsum(-1)
            last = router_output(routers, b.x, 12)
            losses = {}
            for sign, rate in [(1, 1 - p), (-1, p)]:
                c = sign * b.context
                prior = np.log((1 - p) / p) * c[None, :, None]
                for name, w in [
                    ("all", 1 / (1 + np.exp(-np.clip(prior + total, -60, 60)))),
                    ("latest12", 1 / (1 + np.exp(-np.clip(prior + last, -60, 60)))),
                    ("revisable", revise(increments, c, p, 0.03)),
                ]:
                    err = (w * pos + (1 - w) * neg - b.z) ** 2
                    for i, j in [(0, 36), (36, 48), (48, 72)]:
                        cost = mean_pairs(err[..., i:j].mean(-1))
                        losses.setdefault((name, i), 0)
                        losses[name, i] += rate * cost
            if case == "same":
                before = {k: v for k, v in losses.items() if k[1] == 0}
            else:
                for k, v in before.items():
                    np.testing.assert_array_equal(losses[k], v)
            for (name, i), cost in losses.items():
                records.append(
                    {
                        "sigma": noise,
                        "case": case,
                        "start": i + 1,
                        "model": name,
                        "mse": cost.mean(),
                    }
                )
            for i in [36, 48]:
                for a, k in [
                    ("all", "latest12"),
                    ("all", "revisable"),
                    ("latest12", "revisable"),
                ]:
                    rows.append(
                        dict(
                            sigma=noise,
                            case=case,
                            start=i + 1,
                            first=a,
                            second=k,
                            **interval(losses[a, i] - losses[k, i], cfg),
                        )
                    )
            print(
                noise,
                case,
                [
                    (name, round(v.mean(), 4))
                    for (name, i), v in losses.items()
                    if i == 48
                ],
                flush=True,
            )
    stem = "continuous" if continuous else "revision"
    save(dest / f"{stem}.csv", records)
    save(dest / f"{stem}_contrasts.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    main(args.root, args.continuous)
