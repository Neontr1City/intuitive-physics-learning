"""Blind prediction with tuned causal filters and a switching ideal observer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..volatile.evaluate import collision
from ..volatile.filters import fixed, matrices
from ..volatile.scoring import interval, save
from ..volatile.shift import mean_pairs
from ..volatile.world import GRID
from .streams import stream
from .train import Predictor


def observer(x, cfg):
    """Track the joint distribution over dynamics and surface without seeing either."""
    h = cfg["hazard"]
    switch = cfg["turn"]
    trans = matrices(h, cfg["drift"])
    posterior = np.full((2, len(x), len(GRID)), 0.5 / len(GRID))
    means = []
    next_x = []
    for i, obs in enumerate(x.T):
        like = np.exp(-0.5 * (obs[:, None] - GRID) ** 2)
        if i:
            posterior = ((1 - switch) * posterior + switch * posterior[::-1]) @ trans
        posterior[0] *= like
        posterior[1] *= (1 - h) * like + h * like.mean(-1, keepdims=True) if i else like
        posterior /= posterior.sum((0, 2), keepdims=True)
        now = posterior.sum(0) @ GRID
        drift = (1 - switch) * posterior[1] + switch * posterior[0]
        boundary = cfg["drift"] / 2 * (drift[:, 0] - drift[:, -1])
        means.append(now)
        next_x.append((1 - h) * (now + boundary))
    return np.stack(means, 1), np.stack(next_x, 1)


def choose(s, cfg):
    x = s.x[:, :-1]
    y = s.x[:, 1:]
    costs = []
    for cap in [np.inf, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
        for alpha in np.linspace(0.05, 1.0, 20):
            u = fixed(x, alpha, cap)
            # Calibrate output shrinkage on validation slides (one scalar).
            beta = np.clip((u * y).sum() / (u * u).sum(), 0, 1.5)
            err = ((beta * u - y) ** 2).mean()
            costs.append((err, alpha, cap, beta))
    return {"fixed": min(costs[:20]), "clipped": min(costs)}


def load(root, cfg):
    models = {}
    for kind in cfg["models"]:
        models[kind] = []
        for seed in cfg["seeds"]:
            obj = torch.load(
                root / "runs" / f"{kind}_{seed}.pt",
                weights_only=True,
                map_location="cpu",
            )
            if obj["name"] != kind or obj["seed"] != seed:
                raise ValueError("Wrong model")
            net = Predictor(kind)
            net.load_state_dict(obj["model"])
            models[kind].append(net.eval())
    return models


@torch.no_grad()
def score(s, cfg, models, params):
    x = s.x[:, :-1]
    next_obs = s.x[:, 1:]
    z = s.z[:, :-1]
    seq = torch.tensor(x, dtype=torch.float32)
    result = {}

    def collect(name, u, forecast):
        result[name] = {
            "future": mean_pairs(((forecast - next_obs) ** 2).mean(-1)),
            "surface": mean_pairs(((u - z) ** 2).mean(-1)),
            "collision": mean_pairs(collision(u, z).mean(-1)),
        }

    for name, (_, alpha, cap, beta) in params.items():
        u = fixed(x, alpha, cap)[None]
        collect(name, u, beta * u)
    for name, turn in [("static_bayes", 0), ("switch_bayes", cfg["turn"])]:
        u, f = observer(x, {**cfg, "turn": turn})
        collect(name, u[None], f[None])
    for name, nets in models.items():
        for reset in [False, True] if name in ["node", "gru"] else [False]:
            u = np.stack([m(seq, reset)[0].numpy() for m in nets])
            collect(name + ("_reset" if reset else ""), u, u * (1 - cfg["hazard"]))
    return result


def main(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text())
    models = load(root, cfg)
    dest = root / "prediction"
    dest.mkdir(exist_ok=False)

    def batch(seed, **kwargs):
        return stream(
            np.random.default_rng(seed),
            cfg["pairs"],
            73,
            {**cfg, "turn": kwargs.pop("turn", cfg["turn"])},
            **kwargs,
        )

    params = choose(batch(cfg["validation"]), cfg)
    save(
        dest / "validation.csv",
        [
            dict(
                zip(["model", "mse", "alpha", "clip", "scale"], [key, *v], strict=True)
            )
            for key, v in params.items()
        ],
    )
    rows, checks, seeds = [], [], []
    for name, data in [
        ("test", batch(cfg["test"])),
        ("replicate", batch(cfg["replicate"])),
        ("raster", batch(678004, video=True)),
        ("noise", batch(678005, sigma=2.0)),
        ("constant", batch(678006, turn=0.0)),
        ("rapid", batch(678007, turn=0.12)),
    ]:
        output = score(data, cfg, models, params)
        print(
            name,
            {k: round(float(v["future"].mean()), 4) for k, v in output.items()},
            flush=True,
        )
        for model, metrics in output.items():
            rows.append(
                dict(
                    split=name, model=model, **{k: v.mean() for k, v in metrics.items()}
                )
            )
            for i in range(len(metrics["future"])):
                seeds.append(
                    dict(
                        split=name,
                        model=model,
                        seed=cfg["seeds"][i] if len(metrics["future"]) > 1 else "rule",
                        **{k: v[i].mean() for k, v in metrics.items()},
                    )
                )
        np.savez_compressed(
            dest / (name + ".npz"),
            **{
                f"{model}_{k}": v
                for model, values in output.items()
                for k, v in values.items()
            },
        )
        for a, b in [
            ("fixed", "node"),
            ("clipped", "node"),
            ("instant", "node"),
            ("window", "node"),
            ("node_reset", "node"),
            ("gru", "node"),
            ("fixed", "gru"),
            ("window", "gru"),
            ("static_bayes", "node"),
            ("node", "switch_bayes"),
        ]:
            for metric in (
                ["future", "surface", "collision"]
                if name in ("test", "replicate")
                else ["future"]
            ):
                delta = output[a][metric] - output[b][metric]
                checks.append(
                    dict(
                        split=name,
                        first=a,
                        second=b,
                        metric=metric,
                        **interval(delta, cfg),
                    )
                )
    save(dest / "scores.csv", rows)
    save(dest / "contrasts.csv", checks)
    save(dest / "seeds.csv", seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
