"""Vary switching in training and testing, coupling all other draws across rates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..volatile.scoring import interval, save
from ..volatile.shift import mean_pairs
from .evaluate import load, observer
from .streams import stream


@torch.no_grad()
def errors(x, models, cfg):
    seq = torch.tensor(x[:, :-1], dtype=torch.float32)

    def mse(pred):
        return mean_pairs(((pred - x[:, 1:]) ** 2).mean(-1))

    _, forecast = observer(x[:, :-1], cfg)
    result = {"matched_bayes": mse(forecast[None])}
    for label, group in models.items():
        for kind, nets in group.items():
            u = np.stack([m(seq)[0].numpy() for m in nets])
            result[label + "_" + kind] = mse(u * (1 - cfg["hazard"]))
    return result


def main(root):
    torch.set_num_threads(1)
    slow, fast = [
        json.loads((p / "config.json").read_text(encoding="utf8"))
        for p in (root, root / "fast")
    ]
    for k in ("seeds", "models", "steps", "batch", "length", "lr", "hazard", "drift"):
        if slow[k] != fast[k]:
            raise ValueError(f"Unpaired training: {k}")
    models = {"slow": load(root, slow), "fast": load(root / "fast", fast)}
    dest = root / "history"
    dest.mkdir(exist_ok=False)
    scores, contrasts, interactions = [], [], []
    for seed in fast["sweep_seeds"]:
        gaps = {}
        for rate in fast["rates"]:
            cfg = {**fast, "turn": rate}
            s = stream(np.random.default_rng(seed), cfg["sweep_pairs"], 73, cfg)
            result = errors(s.x, models, cfg)
            np.savez_compressed(dest / f"{seed}_{rate}.npz", **result)
            print(
                seed,
                rate,
                {k: round(v.mean().item(), 4) for k, v in result.items()},
                flush=True,
            )
            for name, values in result.items():
                scores.append(
                    {"sample": seed, "turn": rate, "model": name, "mse": values.mean()}
                )
            pairs = [(f"slow_{m}", f"fast_{m}") for m in cfg["models"]]
            pairs += [
                (f"{p}_window", f"{p}_{m}") for m in ("node", "gru") for p in models
            ]
            for a, b in pairs:
                d = result[a] - result[b]
                contrasts.append(
                    dict(sample=seed, turn=rate, first=a, second=b, **interval(d, cfg))
                )
            gaps[rate] = {
                k: result["slow_" + k] - result["fast_" + k] for k in cfg["models"]
            }
        for kind in fast["models"]:
            # A positive interaction means fast training helps relatively more
            # at the rapid test rate than at the slow one. Same draws in all cells.
            d = gaps[fast["turn"]][kind] - gaps[slow["turn"]][kind]
            interactions.append(
                dict(
                    sample=seed,
                    model=kind,
                    positive_seeds=int((d.mean(1) > 0).sum()),
                    **interval(d, fast),
                )
            )
    save(dest / "scores.csv", scores)
    save(dest / "contrasts.csv", contrasts)
    save(dest / "interactions.csv", interactions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
