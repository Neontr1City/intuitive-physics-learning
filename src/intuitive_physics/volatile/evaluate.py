"""Interventions on cue availability, hazard, sensory noise, and event order."""

import argparse
from pathlib import Path

import numpy as np

from .filters import calibrate, controls
from .scoring import interval, run, save, setup
from .world import GRID, sample, threshold


def predict(x, c, cfg, models, params):
    rules = controls(x, c, params, cfg)
    result = {name: v[None] for name, v in rules.items()}
    for name, nets in models.items():
        result[name] = run(nets, x, c)
        if not name.startswith("blind_"):
            result["wrong_" + name] = run(nets, x, -c)
    return result


def collision(pred, z):
    # Every scene receives all twelve queries. Vary both speed and target distance.
    speeds = np.linspace(23, 34, 12)
    distances = speeds**2 / (2 * (18 + 2 * (GRID[:-1] + 0.5)))
    bounds = threshold(speeds, distances)
    # Number of incorrect answers equals number of crossed decision boundaries.
    return 1 - np.abs(np.searchsorted(bounds, pred) - np.searchsorted(bounds, z)) / len(
        bounds
    )


def scenarios(cfg):
    for tag, seed, hazard, sigma, video in [
        ("test", cfg["test"], cfg["hazard"], 1.0, False),
        ("replicate", cfg["replicate"], cfg["hazard"], 1.0, False),
        ("raster", cfg["test"], cfg["hazard"], 1.0, True),
        ("noisy", cfg["test"], cfg["hazard"], 2.0, False),
        ("rare", cfg["test"], 0.04, 1.0, False),
        ("frequent", cfg["test"], 0.35, 1.0, False),
    ]:
        yield (
            tag,
            sample(
                np.random.default_rng(seed),
                cfg["pairs"],
                cfg["length"],
                hazard,
                cfg["drift"],
                sigma=sigma,
                video=video,
            ),
        )


def paired_scores(batch, pred):
    z = batch.z
    n = len(z) // 2
    out = {}
    for name, p in pred.items():
        err = (p - z) ** 2
        cp, ob = np.split(err, 2, axis=1)
        acc = collision(p, z)
        score = {
            "mse": err.mean(-1).reshape(len(p), 2, n).mean(1),
            "cp": cp.mean(-1),
            "ob": ob.mean(-1),
            "collision": acc.mean(-1).reshape(len(p), 2, n).mean(1),
            "early": err[..., :6].mean(-1).reshape(len(p), 2, n).mean(1),
            "late": err[..., -6:].mean(-1).reshape(len(p), 2, n).mean(1),
        }
        out[name] = score
    return out


def contrasts(scores, cfg):
    for a, b in [
        ("fixed_cued", "gated_node"),
        ("clipped_cued", "gated_node"),
        ("mlp", "gated_node"),
        ("gru", "gated_node"),
        ("wrong_gated_node", "gated_node"),
        ("fixed", "blind_gated_node"),
        ("blind_mlp", "blind_gated_node"),
        ("blind_gru", "blind_gated_node"),
        ("blind_gated_node", "blind_bayes"),
        ("blind_gated_node", "gated_node"),
        ("gated_node", "bayes"),
        ("fixed", "blind_gru"),
        ("blind_mlp", "blind_gru"),
    ]:
        for metric in ["mse", "collision"]:
            yield dict(
                first=a,
                second=b,
                metric=metric,
                **interval(scores[a][metric] - scores[b][metric], cfg),
            )


def order_probe(cfg, models, params, dest):
    # Same multiset, same last six observations, same test impulse.
    # Persistent runs vs scattered extremes. Sign reflection cancels directional bias.
    rng = np.random.default_rng(cfg["probe"])
    n = cfg["pairs"]
    a = np.array([-4] * 4 + [4] * 4 + [0] * 8)
    order = [0, 8, 4, 9, 1, 10, 5, 11, 2, 12, 6, 13, 3, 14, 7, 15]
    v = (a + rng.normal(size=(n, 16))) * rng.choice([-1, 1], size=(n, 1))
    tail = rng.normal(0, 0.55, size=(n, 6))
    first = np.c_[v, tail]
    second = np.c_[v[:, order], tail]
    np.testing.assert_array_equal(np.sort(first, axis=1), np.sort(second, axis=1))
    x = np.vstack([first, second])
    probes = np.vstack([np.c_[x, np.full(len(x), j)] for j in [1, -1, 5, -5]])
    # Both histories get each cue. Blind networks and filters receive no cue.
    rows = []
    results = {}
    for cue in [1, -1]:
        pred = predict(probes, np.full(len(probes), cue), cfg, models, params)
        for name, p in pred.items():
            if name.startswith("wrong_"):
                continue
            vals = p[:, :, -1].reshape(len(p), 4, 2, n)
            small = (vals[:, 0] - vals[:, 1]) / 2
            large = (vals[:, 2] - vals[:, 3]) / 10
            for size, gain in [("small", small), ("large", large)]:
                results[name, cue, size] = gain
                d = gain[:, 0] - gain[:, 1]
                rows.append(
                    dict(
                        model=name,
                        cue=cue,
                        pulse=size,
                        runs=gain[:, 0].mean(),
                        isolated=gain[:, 1].mean(),
                        **interval(d, cfg),
                    )
                )
    save(dest / "order.csv", rows)
    pairs = []
    for name in pred:
        if name.startswith("wrong_"):
            continue
        effect = [
            (results[name, c, "large"] - results[name, c, "small"]).mean(1)
            for c in [1, -1]
        ]
        pairs.append(
            dict(
                model=name,
                cp=effect[0].mean(),
                ob=effect[1].mean(),
                **interval(effect[0] - effect[1], cfg),
            )
        )
    save(dest / "interaction.csv", pairs)


def main(root):
    cfg, models = setup(root)
    dest = root / "evaluation"
    dest.mkdir(exist_ok=False)
    val = sample(
        np.random.default_rng(cfg["validation"]),
        cfg["pairs"],
        cfg["length"],
        cfg["hazard"],
        cfg["drift"],
    )
    params = calibrate(val)
    np.savez(dest / "control_fit.npz", **params)
    print(params, flush=True)
    rows, checks, per_seed = [], [], []
    for tag, batch in scenarios(cfg):
        p = predict(batch.x, batch.context, cfg, models, params)
        scores = paired_scores(batch, p)
        for name, values in scores.items():
            rows.append(
                dict(split=tag, model=name, **{m: x.mean() for m, x in values.items()})
            )
            for i in range(len(p[name])):
                per_seed.append(
                    dict(
                        split=tag,
                        model=name,
                        seed=cfg["seeds"][i] if len(p[name]) > 1 else "rule",
                        **{m: x[i].mean() for m, x in values.items()},
                    )
                )
        np.savez_compressed(
            dest / (tag + ".npz"),
            x=batch.x,
            z=batch.z,
            rare=batch.rare,
            context=batch.context,
            **{k: v.astype("float32") for k, v in p.items()},
        )
        if tag in ("test", "replicate"):
            checks.extend(dict(split=tag, **row) for row in contrasts(scores, cfg))
        print(
            tag, {k: round(v["mse"].mean(), 4) for k, v in scores.items()}, flush=True
        )
    save(dest / "scores.csv", rows)
    save(dest / "seeds.csv", per_seed)
    save(dest / "contrasts.csv", checks)
    order_probe(cfg, models, params, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
