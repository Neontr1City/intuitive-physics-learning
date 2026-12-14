"""Trace what is linearly available, what affects behavior, and when gates matter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import product

import numpy as np
import torch
from checkpoints import ROOT, data_for
from history import PERMS
from intervene import calibrate
from memory_slots import ARMS, OUT, Slots
from scenes import collision_query, features, render
from train import VideoMemory

GAPS = (1, 3, 5, 8, 12)
PHASES = ("intact", "write", "delay", "read", "all")
MATCH = np.array(list(product(range(3), repeat=2)))
I, J = MATCH.T


def make_bank(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-2, 2, (n, 3)) + np.array([10, 18, 26])
    q, y = collision_query(a, rng.integers(3, 9, n), rng)
    clips = []
    speeds = []
    t = np.linspace(0, 0.5, 5)
    for _ in range(2 + max(GAPS) + 3):
        start = rng.integers(5, 17, (n, 1, 1))
        v = rng.uniform(32, 46, (n, 1, 1))
        speeds.append(v[:, 0, 0])
        x = start + v * t - 0.5 * a[..., None] * t * t + rng.normal(0, 0.55, (n, 1, 5))
        lane = np.repeat(rng.integers(3, 9, n), 3)
        clips.append(features(render(x.reshape(-1, 5), lane)).reshape(n, 3, 160))
    return (
        torch.tensor(np.stack(clips, 1)),
        torch.tensor(features(q).reshape(n, 160)),
        y,
        a,
        speeds[0],
    )


def ridge(x, z, y):
    """Fit on independent templates only. Standardize using training states."""
    x = x.double()
    z = z.double()
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-6)
    x = (x - mean) / scale
    z = (z - mean) / scale
    y = torch.as_tensor(y, dtype=torch.float64)
    beta = torch.linalg.solve(
        x.T @ x + torch.eye(x.shape[1]) * 1.0, x.T @ (y - y.mean(0))
    )
    return (z @ beta + y.mean(0)).numpy()


def probe(state, n, a, speed, middle):
    # Prefix and delay categories are fully crossed within every template.
    labels = np.stack([np.tile(I, len(a)), np.tile(J, len(a))], axis=1)
    decel = a[:, I].ravel()
    target = np.column_stack(
        (np.eye(3)[labels[:, 0]], np.eye(3)[labels[:, 1]], decel, np.repeat(speed, 9))
    )
    h = state.flatten(1)
    split = n * 9
    pred = ridge(h[:split], h[split:], target[:split])

    def acc(col):
        return (
            (pred[:, 3 * col : 3 * col + 3].argmax(1) == labels[split:, col])
            .reshape(-1, 9)
            .mean(1)
        )

    result = {"old": acc(0)}
    if middle:
        result["current"] = acc(1)
    for col, key in [(6, "decel_r2"), (7, "speed_r2")]:
        true = target[split:, col]
        result[key] = 1 - ((pred[:, col] - true) ** 2 / true.var()).reshape(-1, 9).mean(
            1
        )
    # Chance control: independently rotate old labels within each training template.
    shifts = np.random.default_rng(62341).integers(0, 3, n)
    shuffled = (labels[:split, 0] + np.repeat(shifts, 9)) % 3
    null = ridge(h[:split], h[split:], np.eye(3)[shuffled])
    result["null"] = (null.argmax(1) == labels[split:, 0]).reshape(-1, 9).mean(1)
    return result


def advance(model, state, code):
    if isinstance(model, Slots):
        slots, read = model.advance(
            state[:, :72].reshape(-1, 3, 24), code, state[:, 72:]
        )
        return torch.cat((slots.flatten(1), read), 1)
    return model.cell(state, code)


def initial(model, n):
    return torch.zeros(n, 96 if isinstance(model, Slots) else 24)


@contextmanager
def clamp(model, fixed, active):
    if not active:
        yield
        return
    hook = model.cell.gate.register_forward_hook(
        lambda layer, args, out: fixed.expand_as(out)
    )
    try:
        yield
    finally:
        hook.remove()


def count_probe(model, codes, n):
    # 0, 1 or 2 changes. Counterbalance physical roles and the one-change location.
    groups = np.array(
        [
            [0] * 8,
            [0] * 8,
            [0] * 2 + [1] * 6,
            [0] * 5 + [1] * 3,
            [0] * 2 + [1] * 3 + [2] * 3,
            [0] * 2 + [1] * 3 + [0] * 3,
        ]
    )
    # Choose one variant per template to avoid duplicating identical histories.
    paths = groups.reshape(3, 2, 8)[:, np.arange(len(codes)) % 2].transpose(1, 0, 2)
    roles = PERMS[:, paths].transpose(1, 2, 0, 3).reshape(len(codes), 18, 8)
    h = initial(model, len(codes) * 18)
    for t in range(8):
        c = codes[np.arange(len(codes))[:, None], t, roles[:, :, t]]
        h = advance(model, h, c.reshape(-1, 24))
    labels = np.tile(np.repeat(np.arange(3), 6), len(codes))
    k = n * 18
    pred = ridge(h[:k], h[k:], np.eye(3)[labels[:k]])
    return (pred.argmax(1) == labels[k:]).reshape(-1, 18).mean(1)


@torch.no_grad()
def recall(model, state, codes, q, y):
    # Match B B A...A vs C C A...A. Same middle, same continuation, same query.
    a, b, c = PERMS.T
    valid = y[:, b] != y[:, c]
    assert np.all(valid.sum(1)[valid.any(1)] == 4)
    pair = state.reshape(len(y), 9, -1)
    both = torch.stack((pair[:, 3 * b + a], pair[:, 3 * c + a]), 1)
    h = both.flatten(0, 2)
    query = q[:, None, None, :].expand(-1, 2, 6, -1).reshape(-1, 160)
    logits = []
    for t in range(-3, 0):
        x = codes[:, t, b][:, None].expand(-1, 2, -1, -1).reshape(-1, 24)
        h = advance(model, h, x)
        logits.append(model.readout(torch.cat((query, h[:, -24:]), 1)).view(-1, 2, 6))
    p = torch.stack(logits, -1).sigmoid().numpy()
    truth = y[:, b, None]

    def avg(v):
        return v[valid].reshape(-1, 4, v.shape[-1]).mean((1, 2))

    acc = (p >= 0.5) == truth[:, None]
    result = {}
    for i, key in enumerate(("back", "new")):
        result[key] = avg(acc[:, i])
        result[key + "1"] = avg(acc[:, i, :, :1])
        result[key + "_brier"] = ((p[:, i] - truth) ** 2).mean((1, 2))
    result["gap"] = result["back"] - result["new"]
    result["gap1"] = result["back1"] - result["new1"]
    result["shift"] = avg((p[:, 0] - p[:, 1]) * (2 * truth.astype(float) - 1))
    return result


@torch.no_grad()
def run(model, bank, n, phase="intact", fixed=None):
    x, q, y, a, speed = bank
    codes = model.encoder(x)
    h = initial(model, len(x) * 9)
    out = {}

    def measure(key, values):
        for metric, v in values.items():
            out[f"{key}__{metric}"] = v

    if phase == "intact":
        measure("count", {"change": count_probe(model, codes, n)})
    with clamp(model, fixed, phase in ("write", "all")):
        for t in range(2):
            h = advance(model, h, codes[:, t, I].reshape(-1, 24))
            if t == 1 or phase == "intact":
                measure(t - 1, probe(h, n, a, speed, False))
    for gap in range(1, max(GAPS) + 1):
        with clamp(model, fixed, phase in ("delay", "all")):
            h = advance(model, h, codes[:, gap + 1, J].reshape(-1, 24))
        if gap not in GAPS:
            continue
        measure(gap, probe(h, n, a, speed, True))
        if isinstance(model, Slots):
            measure(gap, {"read_old": probe(h[:, -24:], n, a, speed, True)["old"]})
        with clamp(model, fixed, phase in ("read", "all")):
            measure(gap, recall(model, h[n * 9 :], codes[n:], q[n:], y[n:]))
    return out


MODES = ("gated_node", "gated_euler", "node", "gru", "slots")


def worker(task):
    arm, seed, modes = task
    torch.set_num_threads(1)
    n = 1000
    bank = make_bank(n + 1400, 62300)
    for mode in modes:
        model = Slots() if mode == "slots" else VideoMemory(mode)
        folder = OUT if mode in ("gru", "slots") else ROOT
        model.load_state_dict(
            torch.load(folder / f"{mode}_{arm}_{seed}.pt", weights_only=True)
        )
        model.eval().requires_grad_(False)
        fixed = calibrate(model, data_for(arm, seed))[0] if model.gated else None
        for phase in PHASES if model.gated else ("intact",):
            result = run(model, bank, n, phase, fixed)
            assert all(np.isfinite(v).all() for v in result.values())
            np.savez_compressed(OUT / f"{mode}_{arm}_{seed}_{phase}.npz", **result)
        print(mode, arm, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--models", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(worker, [(a, s, args.models) for s in range(1, 6) for a in ARMS]))
