"""Export paired effects for the stage report from three experiment directories."""

import argparse
import csv
from pathlib import Path

from intuitive_physics.summarize import (
    load_runs,
    paired_brier_differences,
    paired_seeds,
    uncertainty,
)
from intuitive_physics.video.report import SEEDS, compare, history_scores, load, scores


def effects(analytic, switch, history):
    _, raw = load_runs(analytic)
    for control in ("additive_node", "gru"):
        seeds = paired_seeds(raw, "gated_node", control)
        if seeds != list(range(5)):
            raise ValueError("Expected analytic seeds 0–4")
        high = paired_brier_differences(raw, "gated_node", control, seeds, "high")
        for i, task in enumerate(("slide", "collision_slide", "rebound")):
            values = high[:, :, -1, i]
            stats = uncertainty(values)
            yield [
                "analytic",
                task,
                control,
                stats["mean"],
                *stats["ci95"],
                *stats["seed_means"],
            ]

    reference = {}
    gated = load(switch, "gated_node", scores, reference)
    for control in ("additive_node", "gru", "node"):
        baseline = load(switch, control, scores, reference)
        for metric in ("stable_brier", "switch_brier", "switch_cost", "fake_brier"):
            diff = baseline[metric] - gated[metric]
            stats = compare(diff, 0)
            yield [
                "video",
                metric,
                control,
                stats["delta"],
                stats["lo"],
                stats["hi"],
                *diff.mean(1),
            ]

    reference = {}
    back = load(history, "gated_node_return", history_scores, reference)
    novel = load(history, "gated_node_novel", history_scores, reference)
    for metric in ("gap", "history_brier_gain"):
        diff = back[metric] - novel[metric]
        stats = compare(diff, 0)
        yield [
            "history",
            metric,
            "return_minus_novel",
            stats["delta"],
            stats["lo"],
            stats["hi"],
            *diff.mean(1),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analytic", type=Path, nargs="+", required=True)
    parser.add_argument("--switch", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(effects(args.analytic, args.switch, args.history))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "study",
                "metric",
                "contrast",
                "mean",
                "lo95",
                "hi95",
                *[f"pair_{i}" for i in SEEDS],
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
