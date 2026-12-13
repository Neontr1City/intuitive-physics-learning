"""Paired interventions on the gate projection only. Run after checkpoints.py."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from checkpoints import ARMS, GATED, ROOT, data_for
from history import matched
from report import history_scores, scores
from scenes import tests
from train import DEST, VideoMemory

METHODS = ("intact", "frozen", "shuffle", "no_state", "no_clip")
DRAWS = 5


def donors(groups, width, seed):
    """Random cycles move entire trajectories across templates with equal cut time."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(groups))
    for group in np.unique(groups):
        subset = rng.permutation(np.flatnonzero(groups == group))
        assert len(subset) > 1
        idx[subset] = np.roll(subset, 1)
    return torch.from_numpy((idx[:, None] * width + np.arange(width)).ravel())


@torch.no_grad()
def calibrate(model, data):
    gates, means = [], []

    def collect(layer, args, output):
        gates.append(output.sigmoid().mean(0))
        means.append(args[0].mean(0, keepdim=True))

    handle = model.cell.gate.register_forward_hook(collect)
    try:
        model(*data[:2])
    finally:
        handle.remove()
    return torch.logit(torch.stack(gates).mean(0)), means


@torch.no_grad()
def predict(model, data, method, cal, trace, idx=None):
    fixed, means = cal
    step = 0

    def hook(layer, args, output):
        nonlocal step
        j = step
        step += 1
        if method == "intact":
            trace.append(output)
            return output
        if method == "shuffle":
            return trace[j][idx]
        if method == "frozen":
            return fixed.expand_as(output)
        # Only the gate sees the training mean. The vector field keeps both inputs.
        x = args[0].clone()
        half = x.shape[1] // 2
        section = slice(0, half) if method == "no_state" else slice(half, None)
        x[:, section] = means[j][:, section]
        return torch.nn.functional.linear(x, layer.weight, layer.bias)

    assert method in METHODS
    handle = model.cell.gate.register_forward_hook(hook)
    try:
        y = model(*data[:2])[0].sigmoid()
        assert step == len(means)
        return y.numpy()
    finally:
        handle.remove()


def mixed_donors(groups, width, seed):
    # Also randomize the physical surface assignment within each donor template.
    base = donors(groups, width, seed).reshape(-1, width)
    order = np.random.default_rng(seed + 90000).permuted(
        np.broadcast_to(np.arange(width), base.shape), axis=1
    )
    return base.gather(1, torch.from_numpy(order)).flatten()


def evaluate(model, arm, cases, cal, prior, cuts=None, diagnostic=None, mixed=False):
    two = arm == "two"
    groups = cuts if two else np.zeros(len(cases["back"][0]) // 6)
    pick = mixed_donors if mixed else donors
    permutations = [pick(groups, 2 if two else 6, 81200 + j) for j in range(DRAWS)]
    runs = {
        (m, k): {}
        for m in (("intact", "shuffle") if mixed else METHODS)
        for k in range(DRAWS if m == "shuffle" else 1)
    }
    for name, data in cases.items():
        trace = []
        for (method, k), out in runs.items():
            p = predict(model, data, method, cal, trace, permutations[k])
            if two:
                out[name] = p.reshape(-1, 2, 8)
                out[name + "_label"] = data[2].numpy().reshape(-1, 2, 8).astype(bool)
            else:
                out[name] = p[:, 5:].reshape(-1, 6, 3)
                out["label"] = data[2][:, 5:].numpy().reshape(-1, 6, 3)
            if method == "intact":
                np.testing.assert_allclose(out[name], prior[name], rtol=0, atol=1e-6)
    result = {}
    for (method, k), out in runs.items():
        if two:
            prefix = np.arange(8) <= cuts[:, None]
            np.testing.assert_allclose(
                out["switch"].transpose(0, 2, 1)[prefix],
                out["fake"].transpose(0, 2, 1)[prefix],
                atol=1e-6,
            )
            out.update(cuts=cuts, diagnostic=diagnostic)
            metrics = scores(out)
        else:
            metrics = history_scores(out)
        for key, value in metrics.items():
            result.setdefault(method + "__" + key, []).append(value)
    return {k: np.mean(v, axis=0) for k, v in result.items()}


def worker(task):
    arm, seed, mixed = task
    torch.set_num_threads(1)
    data = data_for(arm, seed)
    if arm == "two":
        cases, cuts, diagnostic = tests(2400, 16001)
    else:
        cases = dict(zip(("back", "new"), matched(1400, 45101)))
        cuts = diagnostic = None
    for mode in GATED:
        model = VideoMemory(mode)
        model.load_state_dict(
            torch.load(ROOT / f"{mode}_{arm}_{seed}.pt", weights_only=True)
        )
        model.eval().requires_grad_(False)
        cal = calibrate(model, data)
        base = mode if arm == "two" else f"{mode}_{arm}"
        with np.load(DEST / f"{base}_{seed}.npz") as prior:
            result = evaluate(model, arm, cases, cal, prior, cuts, diagnostic, mixed)
        prefix = "mixed_" if mixed else ""
        np.savez_compressed(ROOT / f"{prefix}{mode}_{arm}_{seed}.npz", **result)
        print("evaluated", mode, arm, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--mixed-only", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(
            pool.map(
                worker,
                [
                    (a, s, mixed)
                    for mixed in ((True,) if args.mixed_only else (False, True))
                    for a in args.arms
                    for s in range(1, 6)
                ],
            )
        )
