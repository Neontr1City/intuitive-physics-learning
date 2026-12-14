"""New scenes. Transfer a decoder trained before the delay to later states."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from memory_trace import (
    ARMS,
    GAPS,
    OUT,
    ROOT,
    I,
    J,
    Slots,
    VideoMemory,
    advance,
    initial,
    make_bank,
    recall,
    ridge,
)


@torch.no_grad()
def transfer(model, data, n):
    x, q, y, _, _ = data
    codes = model.encoder(x)
    h = initial(model, len(x) * 9)
    for t in range(2):
        h = advance(model, h, codes[:, t, I].reshape(-1, 24))
    k = 9 * n
    start = h[:k].clone()
    truth = np.tile(I, len(x) - n)
    target = np.eye(3)[np.tile(I, n)]
    # Twenty label permutations preserving class counts within each scene.
    rng = np.random.default_rng(63320)
    null = np.concatenate(
        [
            np.eye(3)[rng.permuted(np.tile(I, (n, 1)), axis=1).ravel()]
            for _ in range(20)
        ],
        axis=1,
    )

    def accuracy(p):
        return (p.argmax(1) == truth).reshape(-1, 9).mean(1)

    out = {}
    for gap in range(max(GAPS) + 1):
        if gap:
            h = advance(model, h, codes[:, gap + 1, J].reshape(-1, 24))
        if gap not in (0, *GAPS):
            continue
        scores = ridge(h[:k], h[k:], np.column_stack((target, null)))
        out[f"{gap}__refit"] = accuracy(scores[:, :3])
        out[f"{gap}__permuted"] = np.mean(
            [accuracy(s) for s in np.split(scores[:, 3:], 20, axis=1)], 0
        )
        out[f"{gap}__fixed"] = accuracy(ridge(start, h[k:], target))
        if gap:
            for name, v in recall(model, h[k:], codes[n:], q[n:], y[n:]).items():
                out[f"{gap}__{name}"] = v
    return out


def worker(task):
    arm, seed = task
    torch.set_num_threads(1)
    data = make_bank(2400, 62400)
    for mode in ("gated_node", "gated_euler", "node", "gru", "slots"):
        folder = OUT if mode in ("gru", "slots") else ROOT
        model = Slots() if mode == "slots" else VideoMemory(mode)
        model.load_state_dict(
            torch.load(folder / f"{mode}_{arm}_{seed}.pt", weights_only=True)
        )
        model.eval()
        np.savez_compressed(
            OUT / f"{mode}_{arm}_{seed}_cross.npz", **transfer(model, data, 1000)
        )
    print("replication", arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    with ProcessPoolExecutor(p.parse_args().jobs) as pool:
        list(pool.map(worker, [(a, s) for s in range(1, 6) for a in ARMS]))
