"""Aggregate paired surfaces and permutations within each launch template."""

import csv
from pathlib import Path

import numpy as np
from history import HISTORY_MODES, TRAIN_ARMS
from train import DEST, MODES

OUTPUT = Path("docs/video")
SEEDS = range(1, 6)


def scores(d):
    out = {}
    mask = d["diagnostic"]
    for name in ("stable", "switch", "fake", "jitter", "speed", "twice"):
        idx = d["cuts"][:, None, None] + np.arange(4)
        if name == "twice":
            idx = np.broadcast_to(np.arange(5, 8), (len(mask), 1, 3))

        def align(x, idx=idx):
            return np.take_along_axis(x, idx, axis=2)

        p = align(d[name])
        assert np.isfinite(p).all()
        y = align(d[name + "_label"])
        out[name + "_brier"] = ((p - y) ** 2).mean((1, 2))
        acc = ((p >= 0.5) == y)[mask].mean(1)
        out[name + "_acc"] = acc.mean(1)
        for i, x in enumerate(acc.T, 1):
            out[f"{name}_acc{i}"] = x
        if name + "_gate" in d:
            out[name + "_gate1"] = align(d[name + "_gate"])[:, :, 0].mean(1)
    if "switch_gate1" in out:
        np.testing.assert_allclose(out["switch_gate1"], out["fake_gate1"])
        out["gate_delta"] = out["switch_gate1"] - out["stable_gate1"]
    return out


def history_scores(d):
    # PERMS lists (A,B,C) lexicographically. Swap B and C within each pair.
    b = d["label"][:, :, 0]
    mask = b != b[:, [1, 0, 3, 2, 5, 4]]
    assert set(mask.sum(1)) == {0, 4}
    out = {}
    for name in ("back", "new"):
        p = d[name]
        assert np.isfinite(p).all()
        out[name + "_brier"] = ((p - d["label"]) ** 2).mean((1, 2))
        acc = ((p >= 0.5) == d["label"])[mask].reshape(-1, 4, 3).mean(1)
        out[name + "_acc"] = acc.mean(1)
        for i, x in enumerate(acc.T, 1):
            out[f"{name}_acc{i}"] = x
    out["gap"] = out["back_acc"] - out["new_acc"]
    return out


def load(key, fn):
    rows = []
    for seed in SEEDS:
        with np.load(DEST / f"{key}_{seed}.npz") as d:
            rows.append(fn(d))
    return {m: np.stack([r[m] for r in rows]) for m in rows[0]}


def compare(a, b):
    delta = a - b
    rng = np.random.default_rng(71021)
    seeds, scenes = delta.shape
    samples = []
    for _ in range(40):
        x = delta[rng.integers(seeds, size=(50, seeds))].mean(1)
        samples.extend(
            np.take_along_axis(x, rng.integers(scenes, size=x.shape), 1).mean(1)
        )
    return {
        "delta": delta.mean(),
        "lo": np.quantile(samples, 0.025),
        "hi": np.quantile(samples, 0.975),
        "positive_seeds": int((delta.mean(1) > 0).sum()),
    }


def save(name, rows):
    with (OUTPUT / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def report(name, models, ref, fn):
    data = {k: load(k, fn) for k in models}
    rows = []
    contrasts = []
    for k, metrics in data.items():
        for seed in SEEDS:
            rows.append(
                dict(
                    model=k,
                    seed=seed,
                    **{m: v[seed - 1].mean() for m, v in metrics.items()},
                )
            )
        rows.append(
            dict(model=k, seed="mean", **{m: v.mean() for m, v in metrics.items()})
        )
        for m, v in metrics.items():
            if k != ref and m in data[ref] and not m.endswith("_gate1"):
                contrasts.append(
                    dict(model=ref, control=k, metric=m, **compare(data[ref][m], v))
                )
            if m in ("gap", "gate_delta"):
                contrasts.append(
                    dict(model=k, control="zero", metric=m, **compare(v, 0))
                )
    save(name, rows)
    save(name + "_contrasts", contrasts)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report("video", MODES, "gated_node", scores)
    for arm in TRAIN_ARMS:
        report(
            arm,
            [f"{m}_{arm}" for m in HISTORY_MODES],
            f"gated_node_{arm}",
            history_scores,
        )
