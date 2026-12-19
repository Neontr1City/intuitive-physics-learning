"""Clamp current surface estimates, preserve or erase recurrent history, vary the delay."""

import argparse
from pathlib import Path

import numpy as np

from .scoring import interval, run, save, setup
from .world import sample


def sequences(cfg):
    n = cfg["pairs"]
    rng = np.random.default_rng(cfg["probe"] + 1)
    # Balance the position of the final excursion and the number of zero observations.
    a = np.array([-4] * 4 + [0] * 8 + [4] * 4)
    order = [4, 0, 5, 12, 6, 1, 7, 13, 8, 2, 9, 14, 10, 3, 11, 15]
    v = (a + rng.normal(size=(n, 16))) * rng.choice([-1, 1], size=(n, 1))
    perm = v[:, order]
    np.testing.assert_array_equal(np.sort(v, 1), np.sort(perm, 1))
    natural = sample(rng, n, 16, cfg["hazard"], cfg["drift"])
    tail = rng.normal(0, 0.55, size=(n, 48))
    return {"paired": np.stack([v, perm]), "natural": natural.x.reshape(2, n, 16)}, tail


def probe(nets, prefix, tail, delay, pulse):
    # Replay from identical public belief 0 throughout the shared tail and pulse.
    n = len(tail)
    x = np.c_[
        prefix.reshape(2 * n, -1),
        np.tile(tail[:, :delay], (2, 1)),
        np.full(2 * n, pulse),
    ]
    out = run(nets, x, np.zeros(len(x)), clamp_from=prefix.shape[-1])
    return out[:, :, -1].reshape(len(nets), 2, n) / pulse


def main(root):
    cfg, models = setup(root)
    cases, tail = sequences(cfg)
    rows = []
    for case, prefix in cases.items():
        for name, nets in models.items():
            if not name.startswith("blind_"):
                continue
            for delay in [0, 3, 6, 12, 24, 48]:
                for pulse in [1.0, 5.0]:
                    g = probe(nets, prefix, tail, delay, pulse)
                    d = g[:, 0] - g[:, 1]
                    rows.append(
                        dict(
                            case=case,
                            model=name,
                            delay=delay,
                            pulse=pulse,
                            first=g[:, 0].mean(),
                            second=g[:, 1].mean(),
                            min_seed=d.mean(1).min(),
                            max_seed=d.mean(1).max(),
                            **interval(d, cfg),
                        )
                    )
                    if case == "paired" and delay == 6:
                        reset = probe(nets, prefix[:, :, :0], tail, delay, pulse)
                        np.testing.assert_allclose(reset[:, 0], reset[:, 1], atol=1e-6)
    save(root / "evaluation" / "clamp.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
