"""Exploratory transfer: personalize a frozen policy or replace its memory with a donor's."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .human import DEG, fitted_rules, read, wrap
from .scoring import interval, save, setup


@torch.no_grad()
def replay(net, e, offsets=(0, 1, 7, 13, 19, 25, 31, 37)):
    # Recompute the response to the recipient's error from a donor's pre-event state.
    # Donor identity varies across control replays but condition, block and time match.
    people, _, _, steps = e.shape
    blocks = len(e[0].reshape(-1, steps))
    ctx = torch.tensor([1.0, -1.0]).repeat_interleave(e.shape[2]).repeat(people)
    ids = torch.stack([torch.arange(people).roll(int(k)) for k in offsets])
    x = torch.tensor(e.reshape(-1, steps) / DEG, dtype=torch.float32)
    state = torch.zeros(len(x), net.readout.in_features)
    result = []
    for obs in x.unbind(1):
        feat = net.encoder(torch.stack([obs.abs() / 3, ctx], 1))
        if net.cell is None:
            updated = feat[None]
        else:
            old = state.reshape(people, blocks, -1)[ids].reshape(-1, state.shape[-1])
            updated = net.cell(old, feat.repeat(len(ids), 1)).reshape(
                len(ids), len(x), -1
            )
            state = updated[0]
        gain = net.readout(updated).squeeze(-1).sigmoid()
        result.append(gain * obs[None])
    return torch.stack(result, -1).numpy().reshape(-1, *e.shape) * DEG


def blend(e, u, p):
    # For each person and regime choose a convex mixture of stay, copy and policy.
    best = np.full(e.shape[:2], np.inf)
    out = np.zeros_like(e)
    weight = np.zeros_like(best)
    for i in range(11):
        for j in range(11 - i):
            pred = (i * p + j * e) / 10
            loss = abs(wrap((pred - u)[:, :, :2])).mean((2, 3))
            choose = loss < best
            out[choose] = pred[choose]
            best[choose] = loss[choose]
            weight[choose] = i / 10
    return out, weight


def scores(pred, u):
    return abs(wrap((pred - u)[..., 2:, :])).mean((-2, -1))


def main(root, path):
    cfg, models = setup(root)
    dest = root / "human"
    e, u = read(path)
    results = {k: scores(p, u)[None] for k, p in fitted_rules(e, u).items()}
    rows = []
    for name in ["mlp", "gru", "gated_node"]:
        actual, donor, cal, donor_cal, weights = [], [], [], [], []
        for net in models[name]:
            pp = replay(net, e)
            actual.append(scores(pp[0], u))
            out, w = blend(e, u, pp[0])
            cal.append(scores(out, u))
            weights.append(w)
            if len(pp) > 1:
                donor.append(scores(pp[1:], u).mean(0))
                donor_cal.append(
                    scores(
                        out[None] + w[None, :, :, None, None] * (pp[1:] - pp[0]), u
                    ).mean(0)
                )
        results[name] = np.stack(actual)
        results[name + "_fit"] = np.stack(cal)
        if donor:
            results[name + "_donor"] = np.stack(donor)
            results[name + "_fit_donor"] = np.stack(donor_cal)
        rows.append(
            {
                "model": name,
                "cp": np.mean(weights, axis=(0, 1))[0],
                "ob": np.mean(weights, axis=(0, 1))[1],
            }
        )
    save(dest / "policy_weight.csv", rows)
    old = np.load(dest / "individual_mae.npz")
    for name in old.files:
        if name in results:
            np.testing.assert_allclose(results[name].mean(-1), old[name], atol=0.0001)
    save(
        dest / "calibrated.csv",
        [
            {
                "model": k,
                "mae": v.mean(),
                "cp": v[..., 0].mean(),
                "ob": v[..., 1].mean(),
            }
            for k, v in results.items()
        ],
    )
    rows = []
    for a, b in [
        ("fixed_cued", "mlp_fit"),
        ("fixed_cued", "gru_fit"),
        ("fixed_cued", "gated_node_fit"),
        ("bins_cued", "gated_node_fit"),
        ("bins_cued", "gru_fit"),
        ("bins_cued", "mlp_fit"),
        ("gated_node", "gated_node_fit"),
        ("mlp_fit", "gated_node_fit"),
        ("gru_fit", "gated_node_fit"),
        ("gated_node_donor", "gated_node"),
        ("gru_donor", "gru"),
        ("gated_node_fit_donor", "gated_node_fit"),
        ("gru_fit_donor", "gru_fit"),
    ]:
        gap = results[a] - results[b]
        rows.append(
            dict(
                first=a,
                second=b,
                cp=gap[..., 0].mean(),
                ob=gap[..., 1].mean(),
                wins=int((gap.mean((0, 2)) > 0).sum()),
                **interval(gap.mean(-1), cfg),
            )
        )
    save(dest / "calibration_contrasts.csv", rows)
    np.savez_compressed(dest / "calibrated_mae.npz", **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default="data/volatile/cannon.zip")
    args = parser.parse_args()
    main(args.root, args.data)
