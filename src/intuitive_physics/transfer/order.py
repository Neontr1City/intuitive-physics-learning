"""Change when the same diagnostic evidence arrives. No extra observations."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from ..surprise.data import bank
from ..volatile.scoring import interval, save
from .data import crossed
from .evaluate import load, predict, reference


def schedules(x):
    # Sort only IDs, never position or speed. Build two fully crossed sets,
    # each with two diagonal and two off-diagonal observations.
    n = x.shape[2]
    # The anchor is first. In x[0] the first background ID determines motion.
    row = x[0, 0, :, 1:, 0:3].argmax(-1)
    order = np.argsort(row[:, :4], axis=1, kind="stable") + 1
    cross = np.argsort(row[:, 4:], axis=1, kind="stable") + 5
    a, b, c, d = order.T
    e, f, g, h = cross.T
    zero = np.zeros(n, int)
    late = np.stack([a, c, b, d, zero, e, g, f, h], 1)
    balanced = np.stack([a, c, e, g, zero, b, d, f, h], 1)
    first = np.stack([zero, a, c, b, d, e, g, f, h], 1)
    last = np.stack([a, c, b, d, e, g, f, h, zero], 1)
    return {
        k: x[:, :, np.arange(n)[:, None], ix]
        for k, ix in [
            ("first", first),
            ("last", last),
            ("late", late),
            ("balanced", balanced),
        ]
    }


def readout(p, y, axis):
    # axis=0 the table is diagnostic, axis=1 the object.
    n = p.shape[2]
    by_pair = (p[:, 0] - p[:, 1]).reshape(len(p), n, 2, -1).mean(-1)
    return {
        "correct": by_pair[..., axis],
        "wrong": by_pair[..., 1 - axis],
        "margin": by_pair[..., axis] - by_pair[..., 1 - axis],
        "brier": ((p - y[None]) ** 2).mean((1, 3)),
    }


def main(root, protocol):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    cfg.update(tomllib.loads(protocol.read_text(encoding="utf8")))
    nets = {p: load(root, cfg, p)["node"] for p in cfg["priors"]}
    rows, tests = [], []
    for seed in cfg["test"]:
        n = cfg["pairs"]
        pool = bank(seed + 100, cfg["bank_size"])
        x, q, y = crossed(
            np.random.default_rng(seed), pool, n, cfg["queries"], delayed=True
        )
        order = schedules(x)
        q = q[:, :2].reshape(n, -1, 9)
        for axis, (prior, models) in enumerate(nets.items()):
            truth = y[axis, :, :, :2].reshape(2, n, -1)
            out = {}
            for name, v in order.items():
                p = np.stack([predict(models, r, q) for r in v[axis]], 1)
                out[name] = readout(p, truth, axis)
                if name == "first":
                    refs = [reference(r, q, prior) for r in v[axis]]
                    for key in ["adaptive", "fixed"]:
                        out[key] = readout(
                            np.stack([a[key] for a in refs])[None], truth, axis
                        )
            for name, metrics in out.items():
                rows.append(
                    dict(
                        sample=seed,
                        prior=prior,
                        order=name,
                        correct=metrics["correct"].mean(),
                        wrong=metrics["wrong"].mean(),
                        brier=metrics["brier"].mean(),
                        **interval(metrics["margin"], cfg),
                    )
                )
            for a, b in [("balanced", "late"), ("last", "first")]:
                for k in ["margin", "brier"]:
                    d = out[a][k] - out[b][k]
                    tests.append(
                        dict(
                            sample=seed,
                            prior=prior,
                            first=a,
                            second=b,
                            metric=k,
                            positive=int((d.mean(1) > 0).sum()),
                            **interval(d, cfg),
                        )
                    )
            print(
                seed,
                prior,
                {k: round(float(v["margin"].mean()), 4) for k, v in out.items()},
                flush=True,
            )
    save(root / "order.csv", rows)
    save(root / "order_contrasts.csv", tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--config", type=Path, default="configs/order.toml")
    args = p.parse_args()
    main(args.root, args.config)
