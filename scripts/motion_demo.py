"""Refresh the bundled classroom demo using only recorded runs and paired stimuli."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from intuitive_physics.video.motion import SEEDS, TEMPLATES, TEST_SEED, cases


def examples(root):
    torch.set_num_threads(1)
    data, _ = cases(TEMPLATES, TEST_SEED)
    h, q, y = data["matched"][0]
    # Select by task labels alone, independent of the model predictions.
    ids = np.flatnonzero((y[::2, 0] != y[1::2, 0]).numpy())[:12]
    order = np.random.default_rng(367).integers(0, 2, len(ids))
    indices = 2 * ids[:, None] + np.stack([order, 1 - order], 1)
    np.testing.assert_array_equal(y[indices, 0].numpy().argmax(1), order)
    intensity = h[indices].reshape(len(ids), 2, 8, 5, 32)
    centers = (intensity * (torch.arange(32) * 3 + 1)).sum(-1) / intensity.sum(-1)
    query = q[indices[:, 0]].reshape(-1, 5, 32)
    records = {}
    for name in ("ends", "full", "residual"):
        predictions = []
        for seed in SEEDS:
            with np.load(root / "runs" / f"{name}_{seed}.npz") as d:
                np.testing.assert_array_equal(d["stable_label"], y.numpy())
                predictions.append(d["matched_stable"][indices])
        records[name] = np.stack(predictions).mean(0)
    return [
        {
            "id": int(i),
            "answer": int(order[j]),
            "x": centers[j].double().numpy().round(3).tolist(),
            "query": query[j].double().numpy().round(4).tolist(),
            "pred": {
                k: v[j].astype(float).round(5).tolist() for k, v in records.items()
            },
        }
        for j, i in enumerate(ids)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--demo", type=Path, default=Path("docs/motion.html"))
    args = parser.parse_args()
    stats = json.loads((args.root / "summary/results.json").read_text(encoding="utf8"))
    cost = json.loads(
        (args.root / "summary/history_cost.json").read_text(encoding="utf8")
    )
    payload = {"cost": cost, "examples": examples(args.root), "stats": stats}
    text = args.demo.read_text(encoding="utf8")
    start, end = "/* DATA */", "/* END DATA */"
    before, remainder = text.split(start)
    _, after = remainder.split(end)
    args.demo.write_text(
        before + start + json.dumps(payload, separators=(",", ":")) + end + after,
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
