"""Paired evidence for motion cues, with direction pairs kept in each template."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..runs import write_json
from .motion import COUPLINGS, MODELS, SEEDS, TEMPLATES
from .report import compare


def align(x, cuts, role):
    pairs = x.reshape(len(cuts), 2, 8)
    if role == "stable":
        return pairs
    return np.take_along_axis(pairs, cuts[:, None, None] + np.arange(4), axis=2)


def score(p, y, mask):
    error = (p - y) ** 2
    correct = ((p >= 0.5) == y)[mask]
    return error.mean(1), correct.mean(1)


def describe(values, *, batches=40):
    stats = compare(values, 0, batches=batches)
    return {
        "mean": float(stats["delta"]),
        "lo": float(stats["lo"]),
        "hi": float(stats["hi"]),
        "seeds": values.mean(1).tolist(),
    }


def summarize(root):
    raw = {}
    keys = ("cuts", "stable_label", "switch_label")
    for name in MODELS:
        for seed in SEEDS:
            with np.load(root / "runs" / f"{name}_{seed}.npz") as file:
                row = dict(file)
            if not raw:
                ref = {k: row[k] for k in keys}
            for k in keys:
                np.testing.assert_array_equal(ref[k], row[k])
            raw[name, seed] = row
    cuts = ref["cuts"]
    mask = ref["stable_label"][::2, 0] != ref["stable_label"][1::2, 0]
    if len(cuts) != TEMPLATES or not mask.any():
        raise ValueError("Missing paired templates")
    results = {"n": len(cuts), "diagnostic": int(mask.sum())}
    rows = []
    for condition in COUPLINGS:
        for role in ("stable", "switch"):
            key = f"{condition}_{role}"
            y = align(ref[role + "_label"], cuts, role)
            metrics = {}
            section = {}
            for name in MODELS:
                for suffix in ("", "_reset"):
                    tag = name + suffix
                    pairs = []
                    for seed in SEEDS:
                        p = align(raw[name, seed][key + suffix], cuts, role)
                        if not np.all((0 <= p) & (p <= 1)):
                            raise ValueError("Invalid probability")
                        if name == "ends" and condition == "matched":
                            np.testing.assert_array_equal(p[:, 0], p[:, 1])
                        pairs.append(score(p, y, mask))
                    brier, acc = (np.stack(x) for x in zip(*pairs, strict=True))
                    if name == "ends" and condition == "matched":
                        np.testing.assert_array_equal(acc, 0.5)
                    metrics[tag] = {}
                    section[tag] = {}
                    for metric, arr in (("brier", brier), ("accuracy", acc)):
                        values = arr[..., -1] if role == "stable" else arr.mean(-1)
                        metrics[tag][metric] = values
                        section[tag][metric] = float(values.mean())
                        section[tag][metric + "_curve"] = arr.mean((0, 1)).tolist()
                        rows.append([condition, role, tag, metric, *values.mean(1)])
            section["effects"] = {
                "full_minus_residual": describe(
                    metrics["full"]["brier"] - metrics["residual"]["brier"]
                ),
                "gru_full_minus_residual": describe(
                    metrics["gru_full"]["brier"] - metrics["gru_residual"]["brier"]
                ),
                "reset_minus_memory": describe(
                    metrics["residual_reset"]["brier"] - metrics["residual"]["brier"]
                ),
                "gru_minus_node_residual": describe(
                    metrics["gru_residual"]["brier"] - metrics["residual"]["brier"]
                ),
                "residual_accuracy": describe(metrics["residual"]["accuracy"]),
                "full_accuracy": describe(metrics["full"]["accuracy"]),
            }
            if key == "matched_stable":
                # Post-hoc sensitivity to Monte Carlo error at the lower bound.
                section["sensitivity_20000"] = describe(
                    metrics["full"]["brier"] - metrics["residual"]["brier"],
                    batches=400,
                )
            results[key] = section
    dest = root / "summary"
    dest.mkdir(exist_ok=False)
    write_json(dest / "results.json", results)
    with (dest / "seeds.csv").open("x", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["condition", "role", "model", "metric", *SEEDS])
        table.writerows(rows)
    print(results["matched_stable"]["effects"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
