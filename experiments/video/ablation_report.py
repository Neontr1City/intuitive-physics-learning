"""Intervention minus intact, with paired bootstrap at seed and template levels."""

import argparse

import numpy as np
from checkpoints import ARMS, GATED, ROOT
from history import TRAIN_ARMS
from intervene import METHODS
from report import OUTPUT, SEEDS, compare, history_scores, load, report, save
from train import MODES


def paired(mode, arm):
    data = []
    for seed in SEEDS:
        with np.load(ROOT / f"{mode}_{arm}_{seed}.npz") as d:
            row = dict(d)
        with np.load(ROOT / f"mixed_{mode}_{arm}_{seed}.npz") as extra:
            for key in extra.files:
                if key.startswith("intact__"):
                    np.testing.assert_allclose(row[key], extra[key], atol=1e-6)
                else:
                    row[key.replace("shuffle__", "mixed_shuffle__")] = extra[key]
        data.append(row)
    full = {k: np.stack([r[k] for r in data]) for k in data[0]}
    metrics = [k.split("__")[1] for k in full if k.startswith("intact__")]
    rows = []
    changes = []
    for method in (*METHODS, "mixed_shuffle"):
        meta = {"model": mode, "arm": arm, "method": method}
        values = {m: full[method + "__" + m] for m in metrics}
        for seed in SEEDS:
            rows.append(
                {
                    **meta,
                    "seed": seed,
                    **{m: v[seed - 1].mean() for m, v in values.items()},
                }
            )
        rows.append(
            {**meta, "seed": "mean", **{m: v.mean() for m, v in values.items()}}
        )
        if method == "intact":
            continue
        for metric, v in values.items():
            if metric.endswith(("brier", "acc", "gap")):
                changes.append(
                    {**meta, "metric": metric, **compare(v, full["intact__" + metric])}
                )
    for m in ("switch_brier", "stable_brier", "gap", "back_brier", "new_brier"):
        if m in metrics:
            changes.append(
                {
                    "model": mode,
                    "arm": arm,
                    "method": "no_clip_minus_no_state",
                    "metric": m,
                    **compare(full["no_clip__" + m], full["no_state__" + m]),
                }
            )
    return rows, changes


def summarize(arm):
    values, contrasts = [], []
    for mode in GATED:
        rows, delta = paired(mode, arm)
        values.extend(rows)
        contrasts.extend(delta)
    save("gate_" + arm, values)
    save("gate_" + arm + "_contrasts", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    arms = parser.parse_args().arms
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        summarize(arm)
        if arm in TRAIN_ARMS:
            report(
                "full_" + arm,
                [f"{m}_{arm}" for m in MODES],
                f"gated_node_{arm}",
                history_scores,
            )
    if set(TRAIN_ARMS) <= set(arms):
        rows = []
        for mode in MODES:
            a, b = (load(mode + "_" + arm, history_scores) for arm in TRAIN_ARMS)
            rows.append(
                {
                    "model": mode,
                    "return_gap": a["gap"].mean(),
                    "novel_gap": b["gap"].mean(),
                    **compare(a["gap"], b["gap"]),
                }
            )
        save("training_effect", rows)
