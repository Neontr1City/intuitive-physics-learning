"""Can later evidence about other objects redirect the effect of the first slide?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..surprise.data import bank
from ..volatile.scoring import interval, save
from .data import crossed
from .evaluate import load, predict


def sham(x):
    # Repeat diagonal identities for the same motions. Their two possible
    # causes are perfectly confounded. Match identity counts on both axes.
    y = x.copy()
    y[0, :, :, 5:, 3:6] = x[1, :, :, 5:, 3:6]
    y[1, :, :, 5:, :6] = y[0, :, :, 5:, :6]
    return y


@torch.no_grad()
def main(root, balanced):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    nets = {str(p): load(root, cfg, p)["node"] for p in cfg["priors"]}
    nets["0.5"] = load(balanced, cfg)["node"]
    n = cfg["pairs"]
    rows, tests = [], []
    for seed in cfg["test"]:
        pool = bank(seed + 100, cfg["bank_size"])
        x, q, y = crossed(
            np.random.default_rng(seed), pool, n, cfg["queries"], delayed=True
        )
        # Use all same-table and same-object queries, including easy ones.
        question = q[:, :2].reshape(n, -1, 9)
        truth = y[:, :, :, :2].reshape(2, 2, n, -1)
        trajectories = {}
        for stage, data in [
            ("before", x[:, :, :, :5]),
            ("one", x[:, :, :, :6]),
            ("two", x[:, :, :, :7]),
            ("four", x),
            ("sham", sham(x)),
        ]:
            for prior, models in nets.items():
                all_p = []
                for ctx in data:
                    pred = [predict(models, v, question) for v in ctx]
                    all_p.append(np.stack(pred, 1))
                p = np.stack(all_p, 1)
                shift = (
                    (p[:, :, 0] - p[:, :, 1]).reshape(len(models), 2, n, 2, -1).mean(-1)
                )
                margin = shift[..., 0] - shift[..., 1]
                brier = ((p - truth[None]) ** 2).mean((2, 4))
                trajectories[stage, prior] = (margin, brier)
                for i, context in enumerate(["table", "object"]):
                    rows.append(
                        dict(
                            sample=seed,
                            prior=prior,
                            stage=stage,
                            context=context,
                            table=shift[:, i, :, 0].mean(),
                            object=shift[:, i, :, 1].mean(),
                            brier=brier[:, i].mean(),
                            **interval(margin[:, i], cfg),
                        )
                    )
        a, b = cfg["priors"]
        for p in nets:
            m, cost = trajectories["four", p]
            old, control = trajectories["sham", p]
            pre = trajectories["before", p][0]
            for metric, d in [
                ("table_preference", m[:, 0]),
                ("object_preference", -m[:, 1]),
                ("redirect_table", m[:, 0] - pre[:, 0]),
                ("redirect_object", pre[:, 1] - m[:, 1]),
                ("initial", pre[:, 0]),
                ("sham", old[:, 0]),
                ("brier_gain_over_sham", (control - cost).mean(1)),
            ]:
                tests.append(
                    dict(
                        sample=seed,
                        prior=p,
                        metric=metric,
                        positive=int((d.mean(1) > 0).sum()),
                        **interval(d, cfg),
                    )
                )
        for stage in ["before", "four", "sham"]:
            d = (trajectories[stage, str(b)][0] - trajectories[stage, str(a)][0]).mean(
                1
            )
            tests.append(
                dict(
                    sample=seed,
                    prior="difference",
                    metric=stage,
                    positive=int((d.mean(1) > 0).sum()),
                    **interval(d, cfg),
                )
            )
        print(
            seed,
            *[
                r
                for r in rows
                if r["sample"] == seed and r["stage"] in ("before", "four")
            ],
            sep="\n",
            flush=True,
        )
    save(root / "revision.csv", rows)
    save(root / "contrasts.csv", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("balanced", type=Path)
    args = parser.parse_args()
    main(args.root, args.balanced)
