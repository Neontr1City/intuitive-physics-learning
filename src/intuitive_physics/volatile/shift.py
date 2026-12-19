"""Stress-test trust in a possibly false cue on fresh, longer sequences."""

import argparse
from pathlib import Path

import numpy as np

from .evaluate import collision
from .filters import bayes
from .human import DEG, read, wrap
from .scoring import interval, run, save, setup
from .world import sample


def noisy_bayes(cp, ob, w, c, p):
    prior = np.where(c[:, None] > 0, 1 - p, p)
    prob = w * prior / (w * prior + (1 - w) * (1 - prior))
    return prob * cp + (1 - prob) * ob


def mean_pairs(x):
    return x.reshape(len(x), 2, -1).mean(1)


def main(root, path):
    _, clean = setup(root)
    cfg, uncertain = setup(root / "unreliable")
    n = cfg["pairs"]
    b = sample(np.random.default_rng(cfg["shift"]), n, 72, cfg["hazard"], cfg["drift"])
    cp, ob, mix, w = bayes(b.x, cfg["hazard"], cfg["drift"])
    dest = root / "unreliable"
    rows, checks = [], []
    stats = {}
    for truth in (1, -1):
        c = truth * b.context
        outputs = {
            "bayes": np.where(c[:, None] > 0, cp, ob)[None],
            "uncertain_bayes": noisy_bayes(cp, ob, w, c, cfg["mislabel"])[None],
            "blind_bayes": mix[None],
        }
        for name, nets in uncertain.items():
            outputs[name] = run(clean[name], b.x, c)
            outputs["uncertain_" + name] = run(nets, b.x, c)
            outputs["blind_" + name] = run(clean["blind_" + name], b.x, c)
        for name, p in outputs.items():
            err = (p - b.z) ** 2
            acc = collision(p, b.z)
            for start, stop in [(0, 6), (6, 12), (18, 24), (0, 24), (24, 48), (48, 72)]:
                mse = mean_pairs(err[..., start:stop].mean(-1))
                stats[name, truth, start, stop] = mse
                rows.append(
                    {
                        "model": name,
                        "cue": truth,
                        "start": start + 1,
                        "end": stop,
                        "mse": mse.mean(),
                        "collision": acc[..., start:stop].mean(),
                    }
                )
    save(dest / "recovery.csv", rows)
    for name in [*uncertain, "bayes"]:
        for i, j in [(0, 24), (48, 72)]:
            for first, second in [
                (name, "uncertain_" + name),
                ("blind_" + name, "uncertain_" + name),
            ]:
                for rate in [0, 0.05, 0.15, 0.30, 0.50, 1.0]:
                    gap = sum(
                        prob * (stats[first, key, i, j] - stats[second, key, i, j])
                        for key, prob in [(1, 1 - rate), (-1, rate)]
                    )
                    checks.append(
                        dict(
                            first=first,
                            second=second,
                            wrong=rate,
                            start=i + 1,
                            end=j,
                            **interval(gap, cfg),
                        )
                    )
    save(dest / "reliability.csv", checks)
    e, u = read(path)
    labels = np.broadcast_to(
        np.array([1.0, -1.0])[None, :, None], e.shape[:-1]
    ).reshape(-1)
    rows = []
    for name, nets in uncertain.items():
        scores = []
        for model in [clean[name], nets]:
            pred = run(model, e.reshape(-1, 59) / DEG, labels, errors=True)
            mae = abs(wrap(pred.reshape(len(model), *e.shape) * DEG - u))[
                :, :, :, 2:
            ].mean((3, 4))
            scores.append(mae)
        clean_loss, trained = scores
        delta = (clean_loss - trained).mean(-1)
        rows.append(
            dict(
                model=name,
                clean=clean_loss.mean(),
                unreliable=trained.mean(),
                cp=trained[..., 0].mean(),
                ob=trained[..., 1].mean(),
                wins=int((delta.mean(0) > 0).sum()),
                **interval(delta, cfg),
            )
        )
    save(dest / "transfer.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default="data/volatile/cannon.zip")
    args = parser.parse_args()
    main(args.root, args.data)
