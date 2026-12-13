"""Disentangle endpoint displacement from within-clip slowing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

from ..runs import snapshot_runtime, write_json
from .fit import fit
from .report import SEEDS
from .scenes import STEPS, trace, training, worlds
from .train import VideoMemory

TEST_SEED = 73461
TEMPLATES = 2400
COUPLINGS = {"original": None, "aligned": 0.0, "matched": 0.25, "reversed": 0.5}
MODELS = {
    "full": ("gated_node", "full"),
    "ends": ("gated_node", "ends"),
    "residual": ("gated_node", "residual"),
    "gru_full": ("gru", "full"),
    "gru_residual": ("gru", "residual"),
}


def representation(history, view):
    if view == "full":
        return history
    frames = history.unflatten(-1, (5, 32))
    if view == "ends":
        masked = frames.clone()
        masked[..., 1:4, :] = 0
        return masked.flatten(-2)
    if view != "residual":
        raise ValueError(view)
    # Recover centroids only from the pooled sensor. Remove the straight
    # line joining the observed endpoints, without accessing latent dynamics.
    centers = torch.arange(32, dtype=history.dtype, device=history.device) * 3 + 1
    x = (frames * centers).sum(-1) / frames.sum(-1)
    t = history.new_tensor([0.25, 0.5, 0.75])
    residual = x[..., 1:4] - torch.lerp(x[..., :1], x[..., -1:], t)
    return pad(residual, (0, 157))


def cases(n, seed):
    cuts = np.random.default_rng(seed + 1).integers(2, 5, n)
    swap = np.arange(STEPS) >= cuts[:, None]
    result = {}
    for name, c in COUPLINGS.items():
        data = worlds(n, seed, speed_coupling=c)
        if name == "matched":
            ends = representation(data[0], "ends")
            if not torch.equal(ends[:, 0], ends[:, 1]):
                raise ValueError("Endpoint pixels differ")
        result[name] = (trace(data, np.zeros_like(swap)), trace(data, swap))
    return result, cuts


@torch.no_grad()
def predict(model, view, data):
    h, q, _ = data
    clips = representation(h, view)
    logits = model(clips, q)[0]
    # Apply the trained cell to each clip from zero with the same readout.
    code = model.encoder(clips).flatten(0, 1)
    states = model.cell(torch.zeros_like(code), code).reshape(len(q), STEPS, -1)
    reset = model.readout(torch.cat([q[:, None].expand(-1, STEPS, -1), states], -1))
    return logits.sigmoid().numpy(), reset.squeeze(-1).sigmoid().numpy()


def worker(seed, root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, cuts = cases(TEMPLATES, TEST_SEED)
    h, q, y = training(seed)
    for name, (kind, view) in MODELS.items():
        torch.manual_seed(seed)
        model = fit(seed, (representation(h, view), q, y), VideoMemory(kind))
        torch.save(model.state_dict(), root / f"{name}_{seed}.pt")
        arrays = {"cuts": cuts}
        for condition, pair in data.items():
            for role, scene in zip(("stable", "switch"), pair, strict=True):
                key = f"{condition}_{role}"
                arrays[key], arrays[key + "_reset"] = predict(model, view, scene)
                arrays[role + "_label"] = scene[2].numpy()
        np.savez_compressed(root / f"{name}_{seed}.npz", **arrays)
        print(name, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    dest = root / "runs"
    dest.mkdir()
    write_json(
        root / "config.json",
        {
            **snapshot_runtime(root),
            "models": MODELS,
            "seeds": list(SEEDS),
            "test_seed": TEST_SEED,
            "templates": TEMPLATES,
            "couplings": COUPLINGS,
            "epochs": 32,
            "train_pairs": 2500,
            "switch_rate": 0.30,
        },
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(worker, root=dest), SEEDS))


if __name__ == "__main__":
    main()
