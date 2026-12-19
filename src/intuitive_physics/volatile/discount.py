"""Compare uncertainty about rule changes with exponential forgetting. Fresh paired forks."""

import argparse
from pathlib import Path

import numpy as np

from .mixture import router_output
from .revision import continue_streams, load_routers, revise
from .scoring import interval, run, save, setup
from .shift import mean_pairs


def decay(increments, c, p, factor):
    logit = np.log((1 - p) / p) * c[None, :]
    out = np.empty_like(increments, dtype=float)
    for i in range(increments.shape[-1]):
        logit = (factor if i else 1.0) * logit + increments[..., i]
        out[..., i] = 1 / (1 + np.exp(-np.clip(logit, -60, 60)))
    return out


def sweep(cfg, routers, models, seed, factors):
    scores = {}
    curves = {}
    n = cfg["pairs"]
    for case, b in continue_streams(cfg, seed):
        pos = run(models["gated_node"], b.x, np.ones(2 * n))
        neg = run(models["gated_node"], b.x, -np.ones(2 * n))
        inc = router_output(routers, b.x, 1)
        for factor in factors:
            cost = 0.0
            for sign, rate in [(1, 0.85), (-1, 0.15)]:
                c = sign * b.context
                w = (
                    revise(inc, c, 0.15, float(factor[1:]))
                    if isinstance(factor, str)
                    else decay(inc, c, 0.15, factor)
                )
                cost = cost + rate * (w * pos + (1 - w) * neg - b.z) ** 2
            scores[case, factor] = mean_pairs(cost[..., 48:].mean(-1))
            curves[case, factor] = cost.mean((0, 1))
    return scores, curves


def main(root):
    cfg, models = setup(root)
    dest = root / "mixture"
    routers = load_routers(cfg, dest)
    grid = [0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.94, 0.97, 0.99, 1.0]
    rates = [
        "s" + str(r)
        for r in [0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2]
    ]
    valid, _ = sweep({**cfg, "pairs": 768}, routers, models, 321013, grid + rates)
    best = min(
        grid, key=lambda f: valid["same", f].mean() + valid["reversal", f].mean()
    )
    hazard = min(
        rates, key=lambda f: valid["same", f].mean() + valid["reversal", f].mean()
    )
    print("validation factor and switch probability", best, hazard, flush=True)
    scores, curves = sweep(cfg, routers, models, 321015, grid + rates)
    rows = []
    delta = {}
    for case in ["same", "reversal"]:
        for f in grid + rates:
            rows.append(
                {
                    "case": case,
                    "factor": f,
                    "selected": int(f in (best, hazard)),
                    "validation": valid[case, f].mean(),
                    "test": scores[case, f].mean(),
                    "switch": scores[case, hazard].mean(),
                    **interval(scores[case, f] - scores[case, hazard], cfg),
                }
            )
        delta[case] = scores[case, best] - scores[case, hazard]
    gap = interval((delta["same"] + delta["reversal"]) / 2, cfg)
    print("Balanced late MSE gap", gap)
    save(dest / "balanced.csv", [dict(factor=best, rate=float(hazard[1:]), **gap)])
    save(dest / "grid.csv", rows)
    save(
        dest / "matched_curves.csv",
        [
            {"case": case, "factor": f, "step": i + 1, "mse": v}
            for (case, f), a in curves.items()
            if f in (best, hazard, 1.0)
            for i, v in enumerate(a)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
