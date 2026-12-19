"""Paired assessment of learned grouping against fixed and shared-state controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..surprise.data import bank, observe
from ..volatile.scoring import interval, save
from .data import crossed, label, natural, questions
from .evaluate import load, predict, reference
from .order import readout
from .revision import sham


def expanded(rng, n, count, pool, prior):
    # Six independently named surfaces and objects. Make each appear three
    # times, then ask about new random pairings. Training used three of each.
    pairs = np.stack(
        [rng.random((n, 3, 6)).argsort(-1).reshape(n, 18) for _ in range(2)], -1
    )
    tests = rng.integers(6, size=(n, count, 2))
    roles = np.concatenate([pairs, tests], 1)
    links = np.eye(6, dtype="float32")[roles].reshape(n, 18 + count, 12)
    values = rng.integers(-6, 7, size=(n, 6))
    pick = (rng.random((n, 1)) >= prior).astype(int)
    z = values[
        np.arange(n)[:, None], roles[np.arange(n)[:, None], np.arange(18 + count), pick]
    ]
    clips = observe(pool, rng.integers(len(pool), size=(n, 18)), z[:, :18])
    q = questions(rng, (n, count))
    return (
        np.concatenate([links[:, :18], clips - 2], -1),
        np.concatenate([links[:, 18:], q], -1),
        label(q, z[:, 18:]),
    )


@torch.no_grad()
def neutral(nets, x, q):
    # Same weights and summaries, intervening on the final mixing weight only.
    x, q = map(torch.from_numpy, (x, q))
    preds = []
    for net in nets:
        h, odds = net.encode(x)
        preds.append(net.predict((h, torch.zeros_like(odds)), q).sigmoid().numpy())
    return np.stack(preds)


def compare(rows, tests, values, meta, cfg):
    target = cfg["models"][0]
    for model, v in values.items():
        rows.append(dict(**meta, model=model, **interval(v, cfg)))
        if model != target:
            gap = v - values[target]
            tests.append(
                dict(
                    **meta,
                    baseline=model,
                    positive=int((gap.mean(1) > 0).sum()),
                    **interval(gap, cfg),
                )
            )


def main(root, control, pooled):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    target = cfg["models"][0]
    models = {}
    for p in cfg["priors"]:
        nets = load(root, cfg, p)
        nets.update(load(control, {**cfg, "models": ["node"]}, p))
        if pooled is not None:
            nets.update(load(pooled, {**cfg, "models": ["grouped", "static"]}, p))
        models[p] = nets
    rows, tests, detail = [], [], []
    n = cfg["pairs"]
    for seed in cfg["test"]:
        pool = bank(seed + 100, cfg["bank_size"])
        x, q, y = crossed(
            np.random.default_rng(seed), pool, n, cfg["queries"], delayed=True
        )
        # One template has two opposite anchor observations, two contexts,
        # and the same collision questions in every arm.
        question = q[:, :3].reshape(n, -1, 9)
        limit = cfg["queries"] * 4
        for axis in range(2):
            truth = y[axis, :, :, :2].reshape(2, n, -1)
            for p, nets in models.items():
                condition = "minority" if (p < 0.5) == (axis == 0) else "majority"
                for stage, r in [("sham", sham(x)[axis]), ("cross", x[axis])]:
                    cost = {}
                    out = {
                        k: np.stack([predict(g, v, question) for v in r], 1)
                        for k, g in nets.items()
                    }
                    out["equal"] = np.stack(
                        [neutral(nets[target], v, question) for v in r], 1
                    )
                    out["bayes"] = np.stack(
                        [reference(v, question, p)["adaptive"] for v in r]
                    )[None]
                    meta = {
                        "sample": seed,
                        "prior": p,
                        "condition": condition,
                        "stage": stage,
                    }
                    for k, val in out.items():
                        scores = readout(val[..., :limit], truth, axis)
                        cost[k] = scores["brier"]
                        leak = val[:, 0, :, limit:] - val[:, 1, :, limit:]
                        detail.append(
                            dict(
                                **meta,
                                model=k,
                                correct=scores["correct"].mean(),
                                wrong=scores["wrong"].mean(),
                                unrelated=leak.mean(),
                                absolute=np.abs(leak).mean(),
                                brier=cost[k].mean(),
                                **interval(scores["margin"], cfg),
                            )
                        )
                    compare(rows, tests, cost, meta, cfg)
                    if condition == "minority" and stage == "cross":
                        print(
                            seed,
                            p,
                            {k: round(float(v.mean()), 4) for k, v in cost.items()},
                            flush=True,
                        )
        save(root / "preferences.csv", detail)
    for seed in cfg["natural"]:
        pool = bank(seed + 100, cfg["bank_size"])
        for p, nets in models.items():
            for stage in ["natural", "mixed", "six"]:
                rng = np.random.default_rng(seed)
                if stage == "six":
                    a, b, y = expanded(rng, 2 * n, cfg["queries"], pool, p)
                else:
                    a, b, y = natural(
                        rng,
                        2 * n,
                        9,
                        cfg["queries"],
                        pool,
                        mixed=stage == "mixed",
                        prior=p,
                    )
                pred = {
                    k: predict(g, a, b)
                    for k, g in nets.items()
                    if k != "node" or stage != "six"
                }
                pred["equal"] = neutral(nets[target], a, b)
                if stage != "six":
                    pred["bayes"] = reference(a, b, p)["adaptive"][None]
                costs = {k: ((v - y) ** 2).mean(-1) for k, v in pred.items()}
                compare(
                    rows,
                    tests,
                    costs,
                    {"sample": seed, "prior": p, "condition": "random", "stage": stage},
                    cfg,
                )
    save(root / "brier.csv", rows)
    save(root / "contrasts.csv", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--pooled", type=Path)
    args = parser.parse_args()
    main(args.root, args.control, args.pooled)
