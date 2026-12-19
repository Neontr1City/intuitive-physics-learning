"""Test truly new combinations without selecting contexts by model output."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from ..surprise.data import bank, observe, sensor
from ..volatile.scoring import interval, save
from .data import ids, label, questions
from .evaluate import load, predict, reference


def episodes(pool, seed, n, count, prior, mixed=False):
    rng = np.random.default_rng(seed)
    history = rng.integers(3, size=(n, 9, 2))
    pairs = np.indices((3, 3)).reshape(2, -1).T
    all_pairs = np.broadcast_to(pairs, (n, 9, 2))
    roles = np.concatenate([history, all_pairs], 1)
    cause = rng.random((n, 1)) < prior
    values = rng.integers(-6, 7, size=(n, 3))
    i = np.arange(n)[:, None]
    z = values[i, np.where(cause, roles[..., 0], roles[..., 1])]
    if mixed:
        offsets = rng.integers(-3, 4, size=(n, 2, 3))
        z = offsets[np.arange(n)[:, None, None], np.arange(2), roles].sum(-1)
    r = observe(pool, rng.integers(len(pool), size=(n, 9)), z[:, :9])
    x = np.concatenate([ids(history), r - 2], -1)
    kinematics = questions(rng, (n, 1, count))
    q = np.concatenate(
        [
            np.broadcast_to(ids(all_pairs)[:, :, None], (n, 9, count, 6)),
            np.broadcast_to(kinematics, (n, 9, count, 3)),
        ],
        -1,
    )
    y = label(kinematics, z[:, 9:, None])
    match = history[:, :, None] == pairs
    seen = match.all(-1).any(1)
    known = match.any(1).all(-1)
    groups = {"new": known & ~seen, "repeat": seen, "unknown": ~known}
    return x, q.reshape(n, -1, 9), y, groups


def consistency(x, prior):
    # Compare the within-ID sums of squared deviations in the two partitions.
    # Singleton groups receive no special penalty. Ties use the training prior.
    a = sensor(x[..., 6:] + 2)
    costs = []
    for s in [slice(0, 3), slice(3, 6)]:
        w = x[:, :, s]
        means = (a[:, :, None] * w).sum(1) / np.maximum(1, w.sum(1))
        costs.append(((a - (means[:, None] * w).sum(-1)) ** 2).sum(1))
    return np.where(np.isclose(*costs), float(prior > 0.5), costs[0] < costs[1])


@torch.no_grad()
def predictions(models, x, q, prior):
    u, v = map(torch.from_numpy, (x, q))
    result = {"node": predict(models["node"], x, q)}
    w = torch.tensor(consistency(x, prior), dtype=torch.float32)
    alt = {k: [] for k in ["entity_node", "equal", "consistency", "constant"]}
    for net in models["entity_node"]:
        h, odds = net.encode(u)
        for k, a in [
            ("entity_node", odds),
            ("equal", torch.zeros_like(odds)),
            ("consistency", 80 * w - 40),
            ("constant", net.bias.expand_as(odds)),
        ]:
            alt[k].append(net.predict((h, a), v).sigmoid().numpy())
    result.update({k: np.stack(v) for k, v in alt.items()})
    result["bayes"] = reference(x, q, prior)["adaptive"][None]
    return result


def main(root, control, protocol):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    cfg.update(tomllib.loads(protocol.read_text(encoding="utf8")))
    rows, tests = [], []
    for seed in cfg["test"]:
        pool = bank(seed + 100, cfg["bank_size"])
        for p in cfg["priors"]:
            models = load(root, cfg, p)
            models.update(load(control, {**cfg, "models": ["node"]}, p))
            for mixed in [False, True]:
                x, q, y, groups = episodes(
                    pool, seed, cfg["pairs"], cfg["queries"], p, mixed
                )
                pred = predictions(models, x, q, p)
                costs = {
                    k: ((v.reshape(-1, *y.shape) - y) ** 2).mean(-1)
                    for k, v in pred.items()
                }
                for key, mask in groups.items():
                    n = mask.sum(1)
                    use = n > 0
                    values = {
                        k: ((loss * mask).sum(-1)[:, use] / n[use])
                        for k, loss in costs.items()
                    }
                    meta = {
                        "sample": seed,
                        "prior": p,
                        "mixed": mixed,
                        "pair": key,
                        "templates": int(use.sum()),
                        "combinations": int(n.sum()),
                    }
                    for name, a in values.items():
                        rows.append(dict(**meta, model=name, **interval(a, cfg)))
                        if name != "entity_node":
                            diff = a - values["entity_node"]
                            tests.append(
                                dict(
                                    **meta,
                                    first=name,
                                    second="entity_node",
                                    positive=int((diff.mean(1) > 0).sum()),
                                    **interval(diff, cfg),
                                )
                            )
                    if key == "new":
                        print(
                            meta,
                            {k: round(float(v.mean()), 4) for k, v in values.items()},
                            flush=True,
                        )
    save(root / "novel.csv", rows)
    save(root / "novel_contrasts.csv", tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("--config", type=Path, default="configs/novel_pairs.toml")
    args = p.parse_args()
    main(args.root, args.control, args.config)
