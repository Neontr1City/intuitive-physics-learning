"""Post-hoc paired history cost at fixed observation, question and answer."""

import argparse
from pathlib import Path

import numpy as np
import torch

from intuitive_physics.runs import write_json
from intuitive_physics.video.motion import MODELS, SEEDS, TEMPLATES, TEST_SEED, cases
from intuitive_physics.video.motion_report import align, describe


def history_cost(root):
    torch.set_num_threads(1)
    scenes, cuts = cases(TEMPLATES, TEST_SEED)
    stable, switched = scenes["matched"]
    # Swap the two directions so both histories end on the same surface.
    other = np.arange(2 * len(cuts)) ^ 1
    after = np.arange(8) >= np.repeat(cuts, 2)[:, None]
    for i in (0, 2):
        np.testing.assert_array_equal(
            stable[i][other].numpy()[after], switched[i].numpy()[after]
        )
    np.testing.assert_array_equal(stable[1][other], switched[1])
    results = {}
    for name in MODELS:
        costs, gaps = [], []
        for seed in SEEDS:
            with np.load(root / f"{name}_{seed}.npz") as d:
                np.testing.assert_array_equal(cuts, d["cuts"])
                np.testing.assert_array_equal(switched[2], d["switch_label"])

                def windows(suffix):
                    same = align(d["matched_stable" + suffix][other], cuts, "switch")
                    changed = align(d["matched_switch" + suffix], cuts, "switch")
                    return same, changed

                np.testing.assert_allclose(*windows("_reset"), atol=1e-6, rtol=0)
                same, changed = windows("")
                y = align(d["switch_label"], cuts, "switch")
                mask = y[:, 0, 0] != y[:, 1, 0]
                costs.append(((changed - y) ** 2 - (same - y) ** 2).mean(1))
                a, b = ((p >= 0.5) == y for p in (same, changed))
                gaps.append((a[mask].astype(float) - b[mask]).mean(1))
        results[name] = {
            metric: [describe(x) for x in np.stack(arrays).transpose(2, 0, 1)]
            for metric, arrays in (("brier_cost", costs), ("accuracy_loss", gaps))
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    write_json(
        args.root / "summary/history_cost.json", history_cost(args.root / "runs")
    )
