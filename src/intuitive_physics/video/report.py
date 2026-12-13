"""Aggregate paired surfaces and permutations within each launch template."""

import csv

import numpy as np

from .history import TRAIN_ARMS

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
    out["switch_cost"] = out["switch_brier"] - out["stable_brier"]
    if "switch_gate1" in out:
        np.testing.assert_allclose(out["switch_gate1"], out["fake_gate1"])
        out["gate_delta"] = out["switch_gate1"] - out["stable_gate1"]
    return out


def history_scores(d):
    # PERMS lists (A,B,C) lexicographically. Swap B and C within each pair.
    b = d["label"][:, :, 0]
    mask = b != b[:, [1, 0, 3, 2, 5, 4]]
    assert np.isin(mask.sum(1), [0, 4]).all() and mask.any()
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
    out["history_brier_gain"] = out["new_brier"] - out["back_brier"]
    return out


def load(folder, key, fn, reference):
    rows = []
    for seed in SEEDS:
        with np.load(folder / f"{key}_{seed}.npz") as d:
            # Pair the same test templates across models, seeds and training arms.
            for name in d.files:
                if name in ("cuts", "diagnostic", "label") or name.endswith("_label"):
                    value = d[name]
                    if name not in reference:
                        reference[name] = value
                    elif not np.array_equal(reference[name], value):
                        raise ValueError(f"Unpaired {name} in {key}, seed {seed}")
            rows.append(fn(d))
    return {m: np.stack([r[m] for r in rows]) for m in rows[0]}


def compare(a, b, *, batches=40):
    delta = a - b
    rng = np.random.default_rng(71021)
    seeds, scenes = delta.shape
    samples = []
    for _ in range(batches):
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


def save(output, name, rows):
    with (output / f"{name}.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def report(output, name, data, ref):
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
            if m in ("gap", "gate_delta", "history_brier_gain"):
                contrasts.append(
                    dict(model=k, control="zero", metric=m, **compare(v, 0))
                )
    save(output, name, rows)
    if contrasts:
        save(output, name + "_contrasts", contrasts)


def summarize(folder, output, study, modes):
    reference = {}
    output.mkdir(parents=True, exist_ok=False)
    if study == "switch":
        data = {m: load(folder, m, scores, reference) for m in modes}
        report(output, "video", data, "gated_node")
        return
    by_arm = {}
    for arm in TRAIN_ARMS:
        data = {
            f"{m}_{arm}": load(folder, f"{m}_{arm}", history_scores, reference)
            for m in modes
        }
        report(output, arm, data, f"gated_node_{arm}")
        by_arm[arm] = data
    # Contrast the two training schedules on identical test histories.
    rows = []
    for mode in modes:
        for metric in ("gap", "history_brier_gain"):
            a = by_arm["return"][f"{mode}_return"][metric]
            b = by_arm["novel"][f"{mode}_novel"][metric]
            rows.append(dict(model=mode, metric=metric, **compare(a, b)))
    save(output, "return_minus_novel", rows)
