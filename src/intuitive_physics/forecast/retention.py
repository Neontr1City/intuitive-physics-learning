"""Attenuate recurrent state only. Tune on separate rapid sequences, then freeze."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..volatile.memory import sequences
from ..volatile.scoring import interval, save
from ..volatile.shift import mean_pairs
from .evaluate import load
from .probe import effect
from .streams import stream


@torch.no_grad()
def score(x, nets, weight, hazard):
    seq = torch.tensor(x[:, :-1], dtype=torch.float32)
    u = np.stack([m(seq, retention=weight)[0].numpy() for m in nets])
    return mean_pairs((((1 - hazard) * u - x[:, 1:]) ** 2).mean(-1))


def main(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    rapid = json.loads((root / "fast" / "config.json").read_text(encoding="utf8"))
    nets = load(root, cfg)
    ref = load(root / "fast", rapid)
    grid, tests, probes = [], [], []
    cases, tail = sequences({**cfg, "probe": 678022})
    dest = root / "history"
    validation = stream(np.random.default_rng(678014), 512, 73, rapid).x
    for name in ["node", "gru"]:
        curve = {}
        for w in [0.0, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 1.0]:
            cost = score(validation, nets[name], w, cfg["hazard"]).mean()
            curve[w] = cost
            grid.append({"model": name, "weight": w, "mse": cost})
        best = min(curve, key=curve.get)
        for delay in (3, 6, 12):
            for pulse in (1.0, 5.0):
                before, after = [
                    np.subtract(
                        *effect(
                            nets[name], cases["paired"], tail, delay, pulse, retention=w
                        )
                    )
                    for w in (1.0, best)
                ]
                probes.append(
                    dict(
                        model=name,
                        delay=delay,
                        pulse=pulse,
                        weight=best,
                        original=before.mean(),
                        attenuated=after.mean(),
                        **interval(before - after, cfg),
                    )
                )
        print(name, curve, "selected", best, flush=True)
        for sample in [678015, 678016]:
            for test in [cfg, rapid]:
                data = stream(np.random.default_rng(sample), 1024, 73, test)
                values = {
                    k: score(data.x, m, r, cfg["hazard"])
                    for k, m, r in [
                        ("original", nets[name], 1.0),
                        ("attenuated", nets[name], best),
                        ("retrained", ref[name], 1.0),
                        ("window", nets["window"], 1.0),
                    ]
                }
                for baseline in ["original", "retrained", "window"]:
                    a, b = values[baseline], values["attenuated"]
                    tests.append(
                        dict(
                            model=name,
                            weight=best,
                            sample=sample,
                            turn=test["turn"],
                            baseline=baseline,
                            mse_base=a.mean(),
                            mse_attenuated=b.mean(),
                            **interval(a - b, cfg),
                        )
                    )
                print(tests[-3], flush=True)
    save(dest / "retention_grid.csv", grid)
    save(dest / "retention.csv", tests)
    save(dest / "retention_probe.csv", probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
