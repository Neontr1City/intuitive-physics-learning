"""Matched three-surface histories. No identity or switch cue is provided."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import numpy as np
import torch
from scenes import STEPS, collision_query, features, render
from train import DEST, VideoMemory, fit

PERMS = np.array(list(permutations(range(3))))
ARMS = ("one", "novel", "half", "return", "independent")


def bank(n, seed, speed="normal", noise=0.55, independent=False):
    rng = np.random.default_rng(seed)
    centers = np.array([10, 18, 26])
    if independent:
        # Preserve the one-table marginal, remove the "only one category left"
        # inference. Each of the three identities gets its own independent draw.
        centers = np.random.default_rng(seed + 50000).choice(centers, (n, 3))
    a = rng.uniform(-2, 2, (n, 3)) + centers
    q, y = collision_query(a, rng.integers(3, 9, n), rng)
    t = np.linspace(0, 0.5, 5)
    observations = []
    for _ in range(STEPS):
        x0 = rng.integers(5, 17, (n, 1, 1))
        v = rng.uniform(32, 46, (n, 1, 1))
        if speed == "equal":
            v = 38 + (v - 32) / 7 + 0.25 * (a[..., None] - 18)
        if speed == "reverse":
            v = 38 + (v - 32) / 7 + 0.50 * (a[..., None] - 18)
        errors = rng.normal(0, noise, (n, 1, 5))
        x = x0 + v * t - 0.5 * a[..., None] * t * t + errors
        lane = np.repeat(rng.integers(3, 9, n), 3)
        video = render(x.reshape(n * 3, 5), lane)
        if speed == "equal":
            ends = video.reshape(n, 3, 5, 12, 96)[:, :, [0, 4]]
            assert (ends == ends[:, :1]).all()
        observations.append(features(video).reshape(n, 3, -1))
    return np.stack(observations, 2), features(q).reshape(n, -1), y


def schedule(n, seed, arm):
    rng = np.random.default_rng(seed)
    assert n % 105 == 0
    # 40% switch twice, with all 21 pairs of change locations equally likely.
    # 80% switch once in arm 'one'. Both designs give exactly 0.8 changes
    # per sequence and identical empirical transition counts at every step.
    loc = np.full((n, 2), STEPS, dtype=int)
    if arm == "one":
        loc[: 4 * n // 5, 0] = np.tile(np.arange(1, 8), 4 * n // 35)
    else:
        loc[: 2 * n // 5] = np.tile(
            list(combinations(range(1, 8), 2)), (2 * n // 105, 1)
        )
    rng.shuffle(loc)
    t = np.arange(STEPS)
    path = (t >= loc[:, 0, None]).astype(int)
    if arm == "independent":
        for i in range(1, STEPS):
            change = rng.random(n) < 0.8 / 7
            path[:, i] = (path[:, i - 1] + change * rng.integers(1, 3, n)) % 3
    else:
        to_old = (
            rng.random((n, 1)) < {"novel": 0, "return": 1, "half": 0.5, "one": 0}[arm]
        )
        path = np.where(t >= loc[:, 1, None], np.where(to_old, 0, 2), path)
        assert (np.count_nonzero(np.diff(path, axis=1), axis=0) == 4 * n // 35).all()
    return path


def sequence(data, path, cue=False):
    h, q, y = data
    n = len(y)
    index = np.arange(n)[:, None, None]
    roles = np.broadcast_to(path, (n, STEPS))
    surface = PERMS[:, roles].transpose(1, 0, 2)
    clips = h[index, surface, np.arange(STEPS)].reshape(n * 6, STEPS, -1)
    if cue:
        # A pulse indicates the table changed. Its identity remains hidden.
        marker = np.diff(roles, axis=1, prepend=roles[:, :1]) != 0
        clips = np.concatenate([clips, np.repeat(marker, 6, axis=0)[..., None]], axis=2)
    answers = y[index, surface].reshape(n * 6, STEPS).astype("float32")
    return tuple(torch.from_numpy(x) for x in (clips, np.repeat(q, 6, 0), answers))


HISTORY_MODES = ("gru", "gated_node", "additive_node")
TRAIN_ARMS = ("return", "novel")


def matched(n, seed):
    data = bank(n, seed)
    back = sequence(data, np.array([1, 1, 0, 0, 0, 1, 1, 1]))
    new = sequence(data, np.array([2, 2, 0, 0, 0, 1, 1, 1]))
    assert torch.equal(back[0][:, 2:], new[0][:, 2:])
    assert torch.equal(back[1], new[1])
    assert torch.equal(back[2][:, 2:], new[2][:, 2:])
    return back, new


def worker(seed):
    torch.set_num_threads(1)
    back, new = matched(1400, 45101)
    base = bank(1050, 22000 + seed)
    for arm in TRAIN_ARMS:
        data = sequence(base, schedule(1050, 21000 + seed, arm))
        for mode in HISTORY_MODES:
            torch.manual_seed(seed)
            model = fit(seed, data, VideoMemory(mode))
            out = {"label": back[2][:, 5:].numpy().reshape(-1, 6, 3)}
            with torch.no_grad():
                for name, (h, q, _) in zip(("back", "new"), (back, new)):
                    out[name] = (
                        model(h, q)[0][:, 5:].sigmoid().numpy().reshape(-1, 6, 3)
                    )
            np.savez_compressed(DEST / f"{mode}_{arm}_{seed}.npz", **out)
            print(mode, arm, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(worker, range(1, 6)))
