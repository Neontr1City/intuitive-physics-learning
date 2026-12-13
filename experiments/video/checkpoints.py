"""Recreate the original gated models and fill the three-table control matrix."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from history import HISTORY_MODES, TRAIN_ARMS, bank, matched, schedule, sequence
from scenes import tests, training
from train import DEST, MODES, VideoMemory, fit

ROOT = DEST / "ablation"
GATED = ("gated_node", "gated_euler")
ARMS = ("two", *TRAIN_ARMS)


def data_for(arm, seed):
    if arm == "two":
        return training(seed)
    return sequence(bank(1050, 22000 + seed), schedule(1050, 21000 + seed, arm))


def run(task):
    arm, seed = task
    torch.set_num_threads(1)
    data = data_for(arm, seed)
    cases = (
        tests(2400, 16001)[0]
        if arm == "two"
        else dict(zip(("back", "new"), matched(1400, 45101)))
    )
    for mode in (
        GATED
        if arm == "two"
        else [m for m in MODES if m not in HISTORY_MODES or m in GATED]
    ):
        torch.manual_seed(seed)
        model = fit(seed, data, VideoMemory(mode))
        out = {}
        for name, (h, q, y) in cases.items():
            with torch.no_grad():
                p = model(h, q)[0].sigmoid().numpy()
            if arm == "two":
                out[name] = p.reshape(-1, 2, 8)
            else:
                out[name] = p[:, 5:].reshape(-1, 6, 3)
                out["label"] = y[:, 5:].numpy().reshape(-1, 6, 3)
        prior = DEST / (
            f"{mode}_{seed}.npz" if arm == "two" else f"{mode}_{arm}_{seed}.npz"
        )
        if arm == "two" or mode in HISTORY_MODES:
            with np.load(prior) as orig:
                for name, value in out.items():
                    np.testing.assert_allclose(value, orig[name], atol=1e-6, rtol=0)
        else:
            np.savez_compressed(prior, **out)
        torch.save(model.state_dict(), ROOT / f"{mode}_{arm}_{seed}.pt")
        print(mode, arm, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, [(arm, s) for s in range(1, 6) for arm in ARMS]))
