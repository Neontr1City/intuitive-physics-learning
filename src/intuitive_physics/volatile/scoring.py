"""Aggregate at independent units, keeping paired conditions together."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..video.report import compare
from .learn import load


def setup(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    models = {
        name: [load(root, name, seed) for seed in cfg["seeds"]]
        for name in cfg["models"]
    }
    return cfg, models


def run(models, x, c, errors=False, clamp_from=None):
    with torch.no_grad():
        obs = torch.as_tensor(x, dtype=torch.float32)
        cue = torch.as_tensor(c, dtype=torch.float32)
        return np.stack(
            [
                m(obs, cue, errors=errors, clamp_from=clamp_from)[0].numpy()
                for m in models
            ]
        )


def interval(a, cfg):
    # a is training seeds x paired scenes (or participants).
    stats = compare(a, 0, batches=cfg["bootstrap"] // 50)
    return {k: float(stats[k]) for k in ["delta", "lo", "hi"]}


def save(path: Path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
