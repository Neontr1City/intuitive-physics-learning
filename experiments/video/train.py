"""Run from the repository root with src on PYTHONPATH or after installation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fit import fit
from scenes import STEPS, tests, training
from torch import nn

from intuitive_physics.models.learner import Learner

DEST = Path("runs/video")
MODES = (
    "gru",
    "half_node",
    "gated_node",
    "constant_node",
    "additive_node",
    "node",
    "euler",
    "gated_euler",
)


class VideoMemory(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(160, 64), nn.ReLU(), nn.Linear(64, 24), nn.Tanh()
        )
        self.readout = nn.Sequential(nn.Linear(184, 64), nn.ReLU(), nn.Linear(64, 1))
        self.cell = Learner(mode, state_dim=24).update
        self.gated = mode.startswith("gated_")

    def forward(self, history, query, record=False):
        codes = self.encoder(history)
        state = torch.zeros_like(codes[:, 0])
        states, gates = [], []
        for code in codes.unbind(1):
            if record and self.gated:
                gates.append(self.cell.gate_values(torch.cat((state, code), -1)))
            state = self.cell(state, code)
            states.append(state)
        x = torch.cat(
            (query[:, None, :].expand(-1, STEPS, -1), torch.stack(states, 1)), -1
        )
        return self.readout(x).squeeze(-1), torch.stack(gates, 1) if gates else None


@torch.no_grad()
def evaluate(model, cases, cuts, diagnostic):
    out = {"cuts": cuts, "diagnostic": diagnostic}
    for name, (h, q, y) in cases.items():
        logits, g = model(h, q, True)
        out[name] = logits.sigmoid().numpy().reshape(-1, 2, STEPS)
        out[name + "_label"] = y.numpy().reshape(-1, 2, STEPS).astype(bool)
        if g is not None:
            out[name + "_gate"] = g.mean(-1).numpy().reshape(-1, 2, STEPS)
    prefix = np.arange(STEPS) <= cuts[:, None]
    assert np.allclose(
        out["switch"].transpose(0, 2, 1)[prefix], out["fake"].transpose(0, 2, 1)[prefix]
    )
    return out


def worker(seed):
    torch.set_num_threads(1)
    cases = tests(2400, 16001)
    train = training(seed)
    for mode in MODES:
        torch.manual_seed(seed)
        model = fit(seed, train, VideoMemory(mode))
        result = evaluate(model, *cases)
        np.savez_compressed(DEST / f"{mode}_{seed}.npz", **result)
        print(mode, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(worker, range(1, 6)))
